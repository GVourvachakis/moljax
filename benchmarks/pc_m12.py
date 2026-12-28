"""Measure solver work, callback-free time and matched end states in PC-M12."""

import argparse
import json
from functools import partial
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import jax

from benchmarks import benchmark_mean_field as bench
from benchmarks import pc_m12_problems as problems
from benchmarks.pc_c1_stage1_artifact import seal_artifact, sha


def processor():
    names = {line.partition(":")[2].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
             if line.startswith("model name")}
    if not names:
        raise ValueError("the runner did not report its processor")
    return " / ".join(sorted(names))


def run_cell(plan_path, job_id, study, output):
    plan = json.loads(plan_path.read_text())
    cell, = (job for job in plan["jobs"] if job["id"] == job_id)
    problem = problems.problem_for(cell)
    preconditioners = {name: problem.preconditioner(name) for name in
                       {plan["arms"][arm]["preconditioner"] for arm in cell["arms"]}}
    states = {}
    results = {}
    original_params = bench.NKParams

    def execute(arm, *, counts=False, horizon=cell["horizon"]):
        setting = plan["arms"][arm]
        spec = cell | {"restart": setting["restart"], "horizon": horizon}
        inverse = preconditioners[setting["preconditioner"]]
        params = partial(original_params, max_krylov_iters=setting["budget"],
                         grow_basis=setting["grow_basis"])
        with patch.object(bench, "NKParams", params):
            if counts:
                return bench.counted(problem, spec, inverse)
            start = perf_counter()
            result = jax.block_until_ready(bench.integrate(problem, spec, inverse))
            elapsed = perf_counter() - start
        return bench.stats(result, horizon) | {"seconds": elapsed}

    for arm in cell["arms"]:
        counted, state = execute(arm, counts=True)
        if counted["complete"]:
            states[arm] = bench.interior(state, problem.model.grid)
        results[arm] = {"counted": counted, "trials": [], "warm_up": None}
        print(cell["id"], arm, "counts", counted, flush=True)

    if cell["repeats"]:
        warm_up_horizon = min(cell["horizon"], max(cell["dt0"], 0.02))
        for arm in cell["arms"]:
            results[arm]["warm_up"] = execute(arm, horizon=warm_up_horizon)
        for repeat in range(cell["repeats"]):
            order = cell["arms"] if repeat % 2 == 0 else reversed(cell["arms"])
            for arm in order:
                trial = execute(arm)
                results[arm]["trials"].append(trial)
                print(cell["id"], arm, "trial", repeat + 1, trial, flush=True)
    for result in results.values():
        seconds = [trial["seconds"] for trial in result["trials"]]
        result["median_seconds"] = median(seconds) if seconds else None
        result["range_seconds"] = [min(seconds), max(seconds)] if seconds else None
        result["matches_counted_counts"] = all(
            all(trial[key] == result["counted"][key] for key in ("accepted", "rejected", "status"))
            for trial in result["trials"]
        ) if seconds else None

    reference = "D0" if cell["part"] == "D" else "M50"
    distance = problems.distance if cell["part"] == "C" else bench.distance
    distances = {arm: distance(states[reference], states[arm]) if {reference, arm} <= states.keys() else None
                 for arm in cell["arms"] if arm != reference}
    record = {
        "cell": cell, "arms": results, "end_state_reference": reference, "end_distances": distances,
        "processor": processor(), "study_commit": study, "plan_sha256": sha(plan_path),
        "versions": {p: version(p) for p in ("jax", "jaxlib", "numpy", "scipy")},
    }
    output.mkdir()
    (output / "cell.json").write_text(json.dumps(record, indent=2, allow_nan=False, sort_keys=True) + "\n")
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
