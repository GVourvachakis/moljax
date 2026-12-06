"""One PC-M2 trajectory, oracle replay shard, or predictor shard."""

import argparse
import gzip
import shutil
import signal
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

from benchmarks import pc_m2_observer as obs
from benchmarks import pc_m2_plan as plan
from benchmarks import pc_m2_probes as checks
from benchmarks import pc_m2_replay as exact
from benchmarks import pc_mean_field_runner as archive
from benchmarks import pc_mean_field_study as mf
from moljax.core import stepping as st


def setup(row):
    p = mf.Problem(row["system"], row["N"], row["basis"])
    method = getattr(st.IntegratorType, row["method"].upper())
    cap = row["D"] * (5.0 if row["system"] == "gray_scott" else 1.0)
    pid = st.PIDParams(rtol=row["rtol"], atol=0.01 * row["rtol"], dt_max=cap)
    return p, method, pid


def selected(samples):
    candidates = [
        k
        for k in samples
        if k["accepted"]
        and k["primary"]["newton_iters"] > 0
        and isinstance(k["h_rho"], (int, float))
        and np.isfinite(k["h_rho"])
    ]
    if not candidates:
        return []
    maximum = min(candidates, key=lambda a: (-a["h_rho"], a["id"]))
    rest = sorted((a for a in candidates if a != maximum), key=lambda a: (a["h_rho"], a["id"]))
    return [maximum["id"]] + ([rest[(len(rest) - 1) // 2]["id"]] if rest else [])


def pack(output, observer):
    index, arrays = [], {}
    for i, sample in sorted(observer.samples.items()):
        row = {k: v for k, v in sample.items() if k not in ("start", "previous")}
        for name in ("start", "previous"):
            state = sample[name]
            row[name] = (
                {field: f"{i}_{name}_{field}" for field in state} if state is not None else None
            )
            if state is not None:
                arrays.update({row[name][k]: v for k, v in state.items()})
        index.append(row)
    np.savez(output / "samples.npz", **arrays)
    archive.dump(output / "samples.json", index)


def unpack(folder, keys=None):
    rows = archive.load(folder / "samples.json")
    with np.load(folder / "samples.npz", allow_pickle=False) as arrays:
        for index in rows:
            if keys is not None and index["record"]["id"] not in keys:
                continue
            yield index | {
                name: (
                    {field: arrays[k] for field, k in index[name].items()} if index[name] else None
                )
                for name in ("start", "previous")
            }


def trajectory(row, output, *, short=False):
    p, method, pid = setup(row)
    args = (p.y0, 0.0, 0.06 if short else p.final, 0.01)
    limit = 64 if short else plan.MAX_STEPS
    raw = output / "attempts.jsonl"
    t0 = perf_counter()
    with raw.open("w", buffering=1) as stream:

        def sink(record):
            stream.write(archive.canonical(record) + "\n")

        observer = obs.Observer(sink, seed=plan.SEED)
        driver = obs.build_driver(
            p.model,
            method,
            limit,
            limit,
            pid,
            p.preconditioner,
            st.NKParams(),
            observer,
            rho=lambda y: obs.reaction_radius(p, y),
        )
        result = jax.block_until_ready(driver(*args))
        jax.effects_barrier()
        observer.finish(result.status)
    elapsed = perf_counter() - t0
    complete = int(result.status) == st.StatusCode.SUCCESS and float(result.t_final) == args[2]
    packed = output / "attempts.jsonl.gz"
    with raw.open("rb") as stream, gzip.GzipFile(packed, "wb", mtime=0) as zipped:
        shutil.copyfileobj(stream, zipped)
    raw.unlink()
    pack(output, observer)
    meta = row | {
        "complete": complete,
        "core_status": int(result.status),
        "accepted": int(result.n_accepted),
        "rejected": int(result.n_rejected),
        "final_time": float(result.t_final),
        "planned_time": args[2],
        "endpoint_sha256": obs.digest(result.y_final),
        "seconds": elapsed,
        "residual_entries": sum(int(x.size) for x in result.y_final.values()),
        "reservoirs": observer.reservoirs,
        "seeds": observer.seeds,
        "selected_probes": selected([a["record"] for a in observer.samples.values()]),
        "source": plan.code(),
        "environment": mf.environment(),
        "short": short,
    }
    archive.dump(output / "trajectory.json", meta)
    return meta


def replay_one(p, pid, system, sample):
    row = sample["record"]
    gmres = exact.replay(p, system, sample, st.NKParams())
    identity = exact.replay_check(sample, gmres)
    try:
        # Force each sparse-LU callback to complete before emitting its artifact.
        primary, auxiliary = exact.replay(p, system, sample, st.NKParams(), oracle=True)
    except RuntimeError as err:
        if "PC-M2 LU failure" not in str(err):
            raise
        return {"id": row["id"], "failure": "LU", "rescued": False, "replay_identity": identity}
    a, sa, _ = primary
    b, sb, _ = auxiliary
    err = st.scaled_error_norm(st.tree_sub(a, b), a, p.grid, pid.atol, pid.rtol)
    finites = bool(st.is_finite(a)), bool(st.is_finite(b))
    ok = bool(sa.converged and sb.converged and all(finites) and err <= 1)
    return {
        "id": row["id"],
        "rescued": ok,
        "error_ratio": obs.number(err),
        "converged": [bool(sa.converged), bool(sb.converged)],
        "finite": list(finites),
        "gmres_newton": [row[name]["newton_iters"] for name in ("primary", "auxiliary")],
        "lu_newton": [int(sa.newton_iters), int(sb.newton_iters)],
        "replay_identity": identity,
    }


def follow(kind, row, folder, output, estimator_path=None, *, short=False):
    archive.verify_sums(folder)
    meta = archive.load(folder / "trajectory.json")
    if (
        not meta["complete"]
        or meta["short"] != short
        or meta["source"] != plan.code()
        or meta["id"] != row["id"]
    ):
        raise ValueError("invalid trajectory input")
    p, _, pid = setup(row)
    cohorts = {i: k for k, cohort in meta["reservoirs"].items() for i in cohort}
    keys = sorted(cohorts) if kind == "replay" else meta["selected_probes"]
    estimator = checks.load_pr18(estimator_path) if kind == "probe" else None
    with (output / f"{kind}.jsonl").open("w", buffering=1) as out:
        for sample in unpack(folder, keys):
            i = sample["record"]["id"]
            start = perf_counter()
            result = (
                replay_one(p, pid, row["system"], sample)
                if kind == "replay"
                else checks.probes(p, row["system"], sample, estimator)
            )
            out.write(
                archive.canonical(
                    result | {"id": i, "reservoir": cohorts[i], "seconds": perf_counter() - start}
                )
                + "\n"
            )
    archive.dump(
        output / "follow.json",
        {
            "id": row["id"],
            "kind": kind,
            "input": archive.analysis.sha(folder / "SHA256SUMS"),
            "source": plan.code(),
            "expected": keys,
            "short": short,
            "environment": mf.environment(),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("trajectory", "replay", "probe"))
    parser.add_argument("id", choices=plan.configs())
    parser.add_argument("output", type=Path)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--estimator", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    row = plan.configs()[args.id]
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.alarm(330 * 60)
    if args.kind == "trajectory":
        print(trajectory(row, args.output)["complete"], flush=True)
    else:
        follow(args.kind, row, args.input, args.output, args.estimator)


if __name__ == "__main__":
    main()
