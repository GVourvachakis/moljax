"""Repeat PC-M12 timings with one end-time type and a backend compile counter."""

import argparse
import json
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import jax
from jax import monitoring

from benchmarks import benchmark_mean_field as bench
from benchmarks import pc_m12
from benchmarks import pc_m12_problems as problems
from benchmarks.pc_c1_stage1_artifact import seal_artifact, sha

BACKEND_COMPILE = "/jax/core/compile/backend_compile_duration"


@contextmanager
def compile_events():
    events = []

    def listen(event, seconds, **_attributes):
        if event == BACKEND_COMPILE:
            events.append(seconds)

    monitoring.register_event_duration_secs_listener(listen)
    try:
        yield events
    finally:
        monitoring.unregister_event_duration_listener(listen)


def time_arm(problem, spec, inverse, horizon):
    if type(horizon) is not float:
        raise TypeError("PC-M12 A1 end time must be a Python float")
    spec = spec | {"horizon": horizon}
    with compile_events() as events:
        start = perf_counter()
        result = jax.block_until_ready(bench.integrate(problem, spec, inverse))
        seconds = perf_counter() - start
    return bench.stats(result, horizon) | {"seconds": seconds, "backend_compiles": len(events)}


def run_cell(plan_path, job_id, study, output):
    plan = json.loads(plan_path.read_text())
    cell, = (job for job in plan["jobs"] if job["id"] == job_id)
    horizon = float(cell["horizon"])
    problem = problems.problem_for(cell)
    preconditioners = {name: problem.preconditioner(name) for name in
                       {plan["arms"][arm]["preconditioner"] for arm in cell["arms"]}}
    original_params = bench.NKParams

    def execute(arm, end, *, counted=False):
        setting = plan["arms"][arm]
        spec = cell | {"restart": setting["restart"]}
        inverse = preconditioners[setting["preconditioner"]]
        params = partial(original_params, max_krylov_iters=setting["budget"],
                         grow_basis=setting["grow_basis"])
        with patch.object(bench, "NKParams", params):
            if counted:
                return bench.counted(problem, spec | {"horizon": end}, inverse)[0]
            return time_arm(problem, spec, inverse, end)

    arms = {arm: {"trials": []} for arm in cell["arms"]}
    if cell["part"] == "E":
        for arm in arms:
            arms[arm]["counted"] = execute(arm, horizon, counted=True)
    for arm in arms:
        arms[arm]["warm_up"] = execute(arm, min(horizon, max(cell["dt0"], 0.02)))
    for repeat in range(cell["repeats"]):
        order = cell["arms"] if repeat % 2 == 0 else reversed(cell["arms"])
        for arm in order:
            trial = execute(arm, horizon)
            arms[arm]["trials"].append(trial)
            print(cell["id"], arm, repeat + 1, trial, flush=True)
    for value in arms.values():
        seconds = [trial["seconds"] for trial in value["trials"]]
        value["median_seconds"] = median(seconds)
        value["range_seconds"] = [min(seconds), max(seconds)]
    row = {"cell": cell, "arms": arms, "processor": pc_m12.processor(),
           "plan_sha256": sha(plan_path), "study_commit": study}
    output.mkdir()
    (output / "cell.json").write_text(json.dumps(row, indent=2, sort_keys=True, allow_nan=False) + "\n")
    seal_artifact(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("study")
    parser.add_argument("output", type=Path)
    parser.add_argument("--cell", required=True)
    args = parser.parse_args()
    run_cell(args.plan, args.cell, args.study, args.output)


if __name__ == "__main__":
    main()
