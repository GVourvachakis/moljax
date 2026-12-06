"""Smoke-only runner for the PC-M2 instruments. Never schedules a registered case."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import jax
import numpy as np

from benchmarks import pc_m2_observer as obs
from benchmarks import pc_m2_probes as checks
from benchmarks import pc_m2_replay as exact
from benchmarks import pc_mean_field_runner as archive
from benchmarks import pc_mean_field_study as mf
from moljax.core import stepping as st

FIXTURES = (("cn", "periodic"), ("bdf2", "dct"))


def fixture(method, basis, params=None, *, sample_size=100):
    p = mf.Problem("turing", 8, basis)
    method_id = getattr(st.IntegratorType, method.upper())
    pid = st.PIDParams(rtol=1e-5, atol=1e-7)
    params = params or st.NKParams()
    args = (p.y0, 0.0, 0.06, 0.035)

    def plain():
        return jax.block_until_ready(
            st.adaptive_integrate(
                p.model,
                *args,
                method=method_id,
                max_steps=64,
                save_every=1,
                pid_params=pid,
                preconditioner=p.preconditioner,
                nk_params=params,
            )
        )

    rows = []
    observer = obs.Observer(rows.append, sample_size=sample_size)
    traced = obs.build_driver(
        p.model,
        method_id,
        64,
        1,
        pid,
        p.preconditioner,
        params,
        observer,
        rho=lambda y: obs.reaction_radius(p, y),
    )

    def observed():
        result = jax.block_until_ready(traced(*args))
        jax.effects_barrier()
        observer.finish(result.status)
        return result

    return p, params, plain, observed, observer, rows


def bitwise(a, b):
    leaves, structure = jax.tree_util.tree_flatten(a)
    other, other_structure = jax.tree_util.tree_flatten(b)
    return structure == other_structure and all(
        np.asarray(x).tobytes() == np.asarray(y).tobytes()
        for x, y in zip(leaves, other, strict=True)
    )


def compare_replays(problem, sample, params):
    krylov = exact.replay(problem, "turing", sample, params)
    res = exact.replay_check(sample, krylov)
    oracle = exact.replay(problem, "turing", sample, params, oracle=True)
    for name, lhs, rhs in zip(("primary", "auxiliary"), krylov, oracle, strict=True):
        y, stats, _ = lhs
        z, final, _ = rhs
        y = np.concatenate([np.asarray(y[k]).ravel() for k in sorted(y)])
        z = np.concatenate([np.asarray(z[k]).ravel() for k in sorted(z)])
        res[name].update(
            converged=bool(stats.converged and final.converged),
            gmres_newton=int(stats.newton_iters),
            oracle_newton=int(final.newton_iters),
            relative_difference=float(np.linalg.norm(y - z) / max(np.linalg.norm(y), 1e-300)),
        )
    (y, main, _), (be, aux, _) = oracle
    atol, rtol = 1e-7, 1e-5
    error = st.scaled_error_norm(st.tree_sub(y, be), y, problem.grid, atol, rtol)
    res["decision"] = {
        "error_ratio": obs.number(error),
        "would_accept": bool(st._error_estimate_converged((main, y), (aux, be)) and error <= 1),
    }
    return res


def measure_fixture(method, basis, estimator):
    p, params, base, run, observer, rows = fixture(method, basis)
    want, got = base(), run()
    if not bitwise(want, got):
        raise AssertionError(f"{method}/{basis} observer changed returned bits")
    if int(got.status) != 0:
        raise AssertionError(f"{method}/{basis} fixture did not reach its endpoint")
    header = {
        "method": method,
        "basis": basis,
        "N": 8,
        "success": int(got.status) == 0,
        "accepted": int(got.n_accepted),
        "rejected": int(got.n_rejected),
        "attempts": observer.attempts,
        "bitwise": True,
    }
    candidates = [s for s in observer.samples.values() if s["record"]["accepted"]]
    if not candidates:
        raise AssertionError("smoke requires at least one accepted sample")
    saved = max(
        candidates,
        key=lambda x: (
            x["record"]["stage"] == "bdf2",
            x["record"]["primary"]["newton_iters"],
            x["record"]["id"],
        ),
    )
    result = compare_replays(p, saved, params)
    for replay_result in (result[k] for k in ("primary", "auxiliary")):
        if not replay_result["bitwise_result"] or not replay_result["bitwise_stats"]:
            raise AssertionError(f"{method}/{basis} saved-attempt replay differs: {result}")
        if not replay_result["converged"] or replay_result["relative_difference"] > 1e-10:
            raise AssertionError(f"{method}/{basis} oracle differs: {result}")
    # Report rather than reject an oracle that needs more Newton steps.
    oracle_more = [
        k
        for k in ("primary", "auxiliary")
        if result[k]["oracle_newton"] > result[k]["gmres_newton"]
    ]
    samples = observer.samples
    timing = {"plain": [], "observed": []}
    attempts = observer.attempts
    for _ in range(3):
        at = perf_counter()
        base()
        timing["plain"].append(perf_counter() - at)
        observer.__init__(lambda _: None)
        at = perf_counter()
        run()
        timing["observed"].append(perf_counter() - at)
        assert attempts == observer.attempts
    timings = {k: median(v) for k, v in timing.items()}
    return header | {
        "work": rows,
        "replay": result,
        "oracle_more_iterations": oracle_more,
        "probe_attempt": saved["record"]["id"],
        "probe_stage": saved["record"]["stage"],
        "reservoirs": observer.reservoirs,
        "warm_elapsed_seconds": timing,
        "median_warm_seconds": timings,
        "observer_overhead_seconds_per_attempt": (timings["observed"] - timings["plain"])
        / attempts,
        "predictors": checks.probes(p, "turing", saved, estimator),
    }, samples


def identity():
    files = ("pc_m2_smoke.py", "pc_m2_observer.py", "pc_m2_replay.py", "pc_m2_probes.py")
    parent = Path(__file__).parent
    return {f: hashlib.sha256((parent / f).read_bytes()).hexdigest() for f in files}


def run(args):
    request = json.loads(args.request.read_text())
    if request != {"stage": "smoke", "N": 8, "seed": 42}:
        raise ValueError("unregistered N=8 smoke is the only implemented runner request")
    env = mf.environment()
    sources = identity() | {"estimator.py": checks.PR18_SHA}
    if hashlib.sha256(args.estimator.read_bytes()).hexdigest() != sources["estimator.py"]:
        raise ValueError("estimator differs from the pinned PR #18 blob")
    args.output.mkdir(parents=True, exist_ok=True)
    fixtures = {}
    ready = []
    for method, basis in FIXTURES:
        tag = f"{method}-{basis}"
        folder = args.output / tag
        filename = folder / "fixture.json"
        if folder.exists():
            archive.verify_sums(folder)
            d = archive.load(filename)
            if d["files"] != sources or d["request"] != request or d["commit"] != env["commit"]:
                raise ValueError(f"{tag}: checkpoint code or request differs")
            ready.append(tag)
            fixtures[tag] = d["result"]

    estimator = None
    completed = []
    if not args.summary:
        for method, basis in FIXTURES:
            tag = f"{method}-{basis}"
            if tag in fixtures or (args.limit is not None and len(completed) >= args.limit):
                continue
            if estimator is None:
                estimator = checks.load_pr18(args.estimator)
            result, samples = measure_fixture(method, basis, estimator)
            pending = args.output / (tag + ".partial")
            pending.mkdir(exist_ok=True)
            index, arrays = [], {}
            for i, sample in sorted(samples.items()):
                row = {k: v for k, v in sample.items() if k not in ("start", "previous")}
                for name in ("start", "previous"):
                    state = sample[name]
                    row[name] = (
                        {field: f"{i}_{name}_{field}" for field in state}
                        if state is not None
                        else None
                    )
                    if state is not None:
                        arrays.update({row[name][k]: v for k, v in state.items()})
                index.append(row)
            np.savez(pending / "samples.npz", **arrays)
            archive.dump(pending / "samples.json", index)
            archive.dump(
                pending / "fixture.json",
                {
                    "commit": env["commit"],
                    "files": sources,
                    "request": request,
                    "result": result,
                },
            )
            archive.write_sums(pending, ("fixture.json", "samples.json", "samples.npz"))
            pending.rename(args.output / tag)
            completed.append(tag)
            fixtures[tag] = result

    if args.summary and len(fixtures) != len(FIXTURES):
        raise ValueError("cannot summarise an incomplete smoke")
    print(
        json.dumps({"reused": ready, "completed": completed, "summary": args.summary}), flush=True
    )
    if args.summary:
        archive.dump(
            args.output / "summary.json",
            {
                "environment": env,
                "fixtures": fixtures,
                "resume_reused": ready,
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("estimator", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if os.environ.get("GITHUB_ACTIONS") != "true":
        raise RuntimeError("The workflow entry point runs only on hosted runners")
    run(args)


if __name__ == "__main__":
    main()
