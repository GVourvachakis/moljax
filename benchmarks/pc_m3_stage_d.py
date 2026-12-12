"""Registered PC-M3 Stage D trajectories and quiet laptop timing."""

from __future__ import annotations

import argparse
from functools import lru_cache, partial
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

from benchmarks import pc_m2_observer as obs
from benchmarks import pc_m2_worker as worker
from benchmarks import pc_m3_stage_b as base
from benchmarks.pc_m3_complete_gmres import gmres_solve
from benchmarks.pc_m3_stage_a import with_globals
from benchmarks.pc_m3_stage_c import InteriorRhs
from moljax.core import newton_krylov as nk
from moljax.core import stepping as st

PROTOCOL = base.RESULTS / "PC_M3_STAGE_D_PROTOCOL.md"
PAIRED_ARMS = ("D1v", "D1vg")
CONTROL_ARMS = ("D0", "D0v", "D1", "D1v")
TIMED_ARMS = ("D1", *PAIRED_ARMS)
ARMS = (*CONTROL_ARMS, "D1vg")


def parameters(arm):
    if arm not in ARMS:
        raise ValueError(f"unknown Stage D arm {arm}")
    return nk.NKParams()._replace(restart=20 if arm in ("D0", "D0v") else 50)


def linear_solver(arm):
    return "stage_c_final_gmres_solve" if arm.endswith(("v", "vg")) else "core_gmres_solve"


def setup(config, arm, smoke=False):
    row = base.CASES[config] | ({"N": 8} if smoke else {})
    problem, method, pid = worker.setup(row)
    if arm == "D1vg":
        problem.model = InteriorRhs(problem.model)
    return problem, method, pid


@lru_cache(maxsize=1)
def variant_builders():
    plain_nk = with_globals(nk.newton_krylov_solve, _gmres_solve=gmres_solve)
    counted_nk = with_globals(
        obs.newton_with_work(), _gmres_solve=partial(gmres_solve, return_work=True)
    )
    steps = (st.be_step, st.cn_step, st.bdf2_step)
    observed = tuple(obs.step_with_work(step, counted_nk) for step in steps)
    be, cn, bdf2 = (with_globals(step, newton_krylov_solve=plain_nk) for step in steps)
    return (
        with_globals(obs.build_driver, observed_steps=lambda: observed),
        with_globals(st._build_adaptive_driver, be_step=be, cn_step=cn, bdf2_step=bdf2),
    )


def builders(arm):
    if linear_solver(arm) == "core_gmres_solve":
        return obs.build_driver, st._build_adaptive_driver
    return variant_builders()


def plain_driver(problem, method, pid, arm, cap, save):
    _, build = builders(arm)
    return build(
        problem.model,
        method,
        cap,
        save,
        st.CFLParams(),
        pid,
        problem.preconditioner,
        parameters(arm),
        st._DEFAULT_MAX_REJECTIONS_PER_STEP,
    )


def observed_driver(problem, method, pid, arm, cap, save, totals):
    build, _ = builders(arm)
    observer = obs.Observer(totals, sample_size=0)
    return (
        build(
            problem.model, method, cap, save, pid, problem.preconditioner, parameters(arm), observer
        ),
        observer,
    )


def environment():
    return base.mf.environment() | {"stage_d_protocol_sha256": base.sha(PROTOCOL)}


def trajectory(config, arm, *, smoke=False, totals_factory=base.Totals):
    problem, method, pid = setup(config, arm, smoke)
    cap = 64 if smoke else base.plan.MAX_STEPS
    final = 0.06 if smoke else problem.final
    totals = totals_factory()
    integrate, observer = observed_driver(problem, method, pid, arm, cap, cap, totals)
    start = perf_counter()
    result = jax.block_until_ready(integrate(problem.y0, 0.0, final, 0.01))
    jax.effects_barrier()
    seconds = perf_counter() - start
    observer.finish(result.status)
    accepted, rejected = int(result.n_accepted), int(result.n_rejected)
    if (accepted, rejected) != (len(totals.h), sum(totals.causes.values())):
        raise RuntimeError("Stage D count disagrees with returned trajectory")
    fields = {k: np.asarray(v) for k, v in result.y_final.items()}
    complete = int(result.status) == st.StatusCode.SUCCESS and float(result.t_final) == final
    return {
        "config": config,
        "arm": arm,
        "solver": linear_solver(arm),
        "status": "complete" if complete else "incomplete",
        "core_status": int(result.status),
        "planned_time": final,
        "final_time": float(result.t_final),
        "accepted": accepted,
        "rejected": rejected,
        "causes": totals.causes,
        "counts": totals.counts,
        "endpoint_sha256": obs.digest(fields),
        "runner_seconds": seconds,
        "environment": environment(),
    }, fields


def hosted(index, arm, output, failure, elapsed):
    config = base.PRIMARY[index]
    if failure:
        row = {
            "config": config,
            "arm": arm,
            "solver": linear_solver(arm),
            "status": "time limit" if failure == 124 else "worker failed",
            "exit_status": failure,
            "runner_seconds": elapsed,
            "environment": environment(),
        }
        fields = {}
    else:
        row, fields = trajectory(config, arm)
    base.save_result(output, row | {"index": index}, fields)


def executable(problem, method, pid, arm):
    cap = base.plan.MAX_STEPS
    integrate = plain_driver(problem, method, pid, arm, cap, cap)
    args = (problem.y0, 0.0, 0.06, 0.01)
    compiled = integrate.lower(*args).compile()
    warm = jax.block_until_ready(compiled(*args))
    if int(warm.status) != st.StatusCode.SUCCESS:
        raise RuntimeError(f"short-horizon warm-up failed for {arm}: {int(warm.status)}")
    return compiled


def laptop_timing(config, output, repeat, limit):
    problem, method, pid = worker.setup(base.CASES[config])
    order = list(CONTROL_ARMS if config in base.CONTROLS else TIMED_ARMS) * repeat
    provenance = environment()
    if not base.mf.is_laptop_environment(provenance):
        raise RuntimeError("Stage D wall time requires the laptop environment")
    if output.is_file():
        doc = base.read(output)
        if (doc["config"], doc["environment"]) != (config, provenance):
            raise ValueError("timing checkpoint identity changed")
    else:
        doc = {
            "config": config,
            "environment": provenance,
            "warmup_horizon": 0.06,
            "compilation": "Timed calls use the identical AOT executable as short-horizon warm-up",
            "records": [],
        }
    completed = [item["arm"] for item in doc["records"]]
    if order[: len(completed)] != completed:
        raise ValueError("timing checkpoint is not a prefix of the interleaving")
    remaining = order[len(completed) :]
    if limit is not None:
        remaining = remaining[:limit]
    drivers = {arm: executable(*setup(config, arm), arm) for arm in dict.fromkeys(remaining)}
    for arm in remaining:
        begin = perf_counter()
        result = jax.block_until_ready(drivers[arm](problem.y0, 0.0, problem.final, 0.01))
        elapsed = perf_counter() - begin
        doc["records"].append(
            {
                "arm": arm,
                "solver": linear_solver(arm),
                "seconds": elapsed,
                "accepted": int(result.n_accepted),
                "rejected": int(result.n_rejected),
                "core_status": int(result.status),
                "complete": int(result.status) == st.StatusCode.SUCCESS
                and float(result.t_final) == problem.final,
                "endpoint_sha256": obs.digest(result.y_final),
            }
        )
        base.dump(output, doc)
        print(config, arm, f"{elapsed:.3f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    job = sub.add_parser("job")
    job.add_argument("index", type=int, choices=range(len(base.PRIMARY)))
    job.add_argument("arm", choices=PAIRED_ARMS)
    job.add_argument("output", type=Path)
    job.add_argument("--failure", type=int, default=0)
    job.add_argument("--elapsed", type=int, default=0)
    time = sub.add_parser("time")
    time.add_argument("config", choices=base.CONTROLS + base.TIMED)
    time.add_argument("output", type=Path)
    time.add_argument("repeat", type=int)
    time.add_argument("--limit", type=int)
    args = parser.parse_args()
    obs.check_core()
    if args.command == "job":
        hosted(args.index, args.arm, args.output, args.failure, args.elapsed)
    else:
        laptop_timing(args.config, args.output, args.repeat, args.limit)


if __name__ == "__main__":
    main()
