"""PC-M2 laptop stages. Run one stage in the externally watched hard-cap scope."""

import argparse
import os
from pathlib import Path
from time import perf_counter, time

import jax
import numpy as np

from benchmarks import pc_m2_observer as obs
from benchmarks import pc_m2_plan as plan
from benchmarks import pc_m2_probes as checks
from benchmarks import pc_m2_summary as summary
from benchmarks import pc_m2_worker as worker
from benchmarks import pc_mean_field_runner as archive
from benchmarks import pc_mean_field_study as mf
from moljax.core import stepping as st

CALIBRATION = ("turing_64_periodic_cn_0.0001_D1", "schnakenberg_64_periodic_cn_0.0001_D1")


def assert_scope():
    rel = next(
        r.split(":", 2)[2]
        for r in Path("/proc/self/cgroup").read_text().splitlines()
        if r.startswith("0::")
    )
    cgroup = Path("/sys/fs/cgroup") / rel.lstrip("/")
    if (
        (cgroup / "memory.max").read_text().strip() != "1610612736"
        or (cgroup / "memory.swap.max").read_text().strip() != "0"
        or os.environ.get("GITHUB_ACTIONS") == "true"
    ):
        raise RuntimeError("laptop stages require the verified 1536 MiB, zero-swap scope")


def warm_gate(row, costs, *, short=False):
    p, method, pid = worker.setup(row)
    cap = 64 if short else plan.MAX_STEPS
    args = (p.y0, 0.0, 0.06 if short else p.final, 0.01)
    nk = st.NKParams()
    baseline = obs.baseline_driver(p.model, method, cap, cap, pid, p.preconditioner, nk)
    jax.block_until_ready(baseline(p.y0, 0.0, 0.001, 0.01))
    tick = perf_counter()
    (reference, times, steps) = jax.block_until_ready(baseline(*args))
    seconds = perf_counter() - tick
    rows = []
    monitor = obs.Observer(rows.append, sample_size=0)
    driver = obs.build_driver(
        p.model,
        method,
        cap,
        cap,
        pid,
        p.preconditioner,
        nk,
        monitor,
        rho=lambda y: obs.reaction_radius(p, y),
    )
    result = jax.block_until_ready(driver(*args))
    jax.effects_barrier()
    monitor.finish(result.status)
    n = int(reference.n_accepted)
    accepted = [r for r in rows if r["accepted"]]
    accepted_times = np.asarray([r["t"] + r["h"] for r in accepted], dtype=times.dtype)
    accepted_steps = np.asarray([r["h"] for r in accepted], dtype=steps.dtype)
    equals = {
        "times": np.asarray(times[:n]).tobytes() == accepted_times.tobytes(),
        "steps": np.asarray(steps[:n]).tobytes() == accepted_steps.tobytes(),
        "final": obs.digest(reference.y_final) == obs.digest(result.y_final),
        "rejected": int(reference.n_rejected) == int(result.n_rejected),
        "horizon": int(reference.status) == int(result.status) == st.StatusCode.SUCCESS
        and float(reference.t_final) == float(result.t_final) == args[2],
    }
    out = checks.g_cost(rows, costs, seconds)
    out.update(id=row["id"], comparisons=equals, accepted=n, rejected=int(reference.n_rejected))
    out["pass"] = out["pass"] and all(equals.values())
    return out


def units(start, hosted, history, out):
    stamp = time()
    fixture_data = summary.load(hosted / "pc_m2.json")
    rows = fixture_data["trajectories"]
    if start == 2 and stamp - summary.load(out / "units-1.json")["started"] < 1800:
        raise ValueError("sessions must start at least 30 minutes apart")
    by_case, representatives = {}, {}
    seed = plan.SEED + start - 1
    for system, n, basis in plan.CASES:
        case = f"{system}_{n}_{basis}"
        tag = case + "_cn_0.0001_D1"
        row = rows[tag]
        if row["status"] != "complete" or not row["reservoirs"]["R_A"]:
            continue
        folder = history / str(row["artifact_run"]) / f"pc-m2-trajectory-{tag}"
        summary.verify(folder)
        attempt = min(row["reservoirs"]["R_A"])
        if (
            start == 2
            and summary.load(out / "units-1.json")["representatives"][case]["id"] != attempt
        ):
            raise ValueError("representative changed between sessions")
        (sample,) = worker.unpack(folder, [attempt])
        p, _, _ = worker.setup(row)
        by_case[case] = checks.unit_cost_session(p, sample, seed)
        representatives[case] = {
            "trajectory": tag,
            "id": attempt,
            "manifest_sha256": summary.sha(folder / "SHA256SUMS"),
        }
    archive.dump(
        out / f"units-{start}.json",
        {
            "session": start,
            "started": stamp,
            "cases": by_case,
            "representatives": representatives,
            "environment": mf.environment(),
        },
    )


def calibration(out):
    x, y = [summary.load(out / f"units-{i}.json") for i in (1, 2)]
    if y["started"] - x["started"] < 1800 or x["representatives"] != y["representatives"]:
        raise ValueError("laptop unit-cost session mismatch")
    unit = {k: checks.combined_costs(session, y["cases"][k]) for k, session in x["cases"].items()}
    report = {}
    for tag in CALIBRATION:
        row = plan.configs()[tag]
        weights = unit.get(plan.case_key(row))
        report[tag] = (
            warm_gate(row, weights) if weights else {"pass": False, "reason": "no calibration"}
        )
        archive.dump(out / f"g-cost-{tag}.json", report[tag])
        jax.clear_caches()
    archive.dump(
        out / "calibration.json",
        {
            "unit_costs": unit,
            "G_cost": {
                "status": "pass" if all(r["pass"] for r in report.values()) else "fail",
                "cases": report,
            },
            "environment": mf.environment(),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("unit1", "unit2", "gcost"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--hosted", type=Path)
    parser.add_argument("--history", type=Path)
    args = parser.parse_args()
    assert_scope()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage in ("unit1", "unit2"):
        units(int(args.stage[-1]), args.hosted, args.history, args.output)
    else:
        calibration(args.output)


if __name__ == "__main__":
    main()
