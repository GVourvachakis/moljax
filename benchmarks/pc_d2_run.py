"""Run one frozen PC-D2 cell and seal its forecast and measured times."""

import argparse
import json
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter

from benchmarks import pc_d2_replay as replay
from benchmarks.benchmark_mean_field import stats
from benchmarks.pc_c1_stage1_artifact import seal_artifact, sha
from benchmarks.pc_m12 import processor

ARMS = replay.ARMS


def to_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def forecast(records, indices, first, programs):
    common = [j for j in indices if all(first[a][j][2] for a in ARMS)]
    baseline_ok = [j for j in indices if first["M"][j][2]]
    failures = {name: sum(not first[name][j][2] for j in baseline_ok) for name in ARMS}
    passes = replay.replay_times(records, common, programs)
    seconds = {name: median(t["seconds"] for t in passes[name]) for name in passes}
    gain = {a: seconds["M"]/t for a,t in seconds.items()} if seconds else {}
    work = {name: sum(first[name][j][1] for j in common) for name in ARMS}
    work_gain = {a: work["M"]/k if k else None for a,k in work.items()}
    eligible = [a for a in ARMS if a in gain and baseline_ok and failures[a]*20 <= len(baseline_ok)]
    selected = max(eligible, key=gain.__getitem__, default=None)
    return {"selected": selected, "eligible": eligible, "gains": gain,
            "krylov_gains": work_gain, "krylov_iterations": work,
            "failures_among_M_converged": failures, "M_converged": len(baseline_ok),
            "total_solves": len(indices), "common_solves": len(common),
            "median_seconds": seconds, "passes": passes}


def truth(problem, initial, cell):
    arms = {name: replay.candidate(problem, cell, name) for name in ARMS}
    horizon = float(cell["horizon"])
    results = {name: {"trials": []} for name in ARMS}

    def run(problem, arm, end):
        value, measured = replay.timed_call(partial(replay.integrate, problem, cell, arm, end))
        return stats(value, end) | measured

    for name in ARMS:
        results[name]["warm_up"] = run(problem, arms[name], horizon / 1000)
    for i in range(max(cell["repeats"].values())):
        for name in replay.ordered(i, ARMS):
            if i < cell["repeats"][name]:
                trial = run(problem, arms[name], horizon)
                results[name]["trials"].append(trial)
                print(cell["id"], "seed 63", name, i+1, trial, flush=True)
    medians = {name: median(t["seconds"] for t in results[name]["trials"]) for name in ARMS}
    for name in ARMS:
        results[name]["median_seconds"] = medians[name]
        results[name]["gain"] = medians["M"] / medians[name]

    same = {}
    if cell["same_seed"]:
        # Seed changes only the initial state. Keep the model and arm objects
        # of the preceding full runs so the executable is reused.
        from dataclasses import replace
        prior = replace(problem, y0=initial)
        same = {a: run(prior, arms[a], horizon) for a in cell["same_seed"]}
        for name in same:
            same[name]["gain"] = same["M"]["seconds"] / same[name]["seconds"]
    return results, same


def qualifies(recording, replay_mismatches, result, same, main, subsets):
    trials = [trial for a in result.values() for trial in a["trials"]] + list(same.values())
    passes = [t for f in [main, *subsets.values()] for rows in f["passes"].values() for t in rows]
    return {
        "recorded_complete": recording["counts"]["complete"],
        "at_least_30_attempts": recording["sampled_attempts"] >= 30,
        "M_replay_matches": not replay_mismatches,
        "common_solves_available": bool(main["common_solves"] and main["selected"]),
        "all_runs_complete": all(r["complete"] for r in trials),
        "zero_timed_compiles": all(r["backend_compiles"] == 0 for r in trials + passes),
    }


def run(plan_path, job_id, study, output):
    plan = json.loads(plan_path.read_text())
    cell, = (job for job in plan["jobs"] if job["id"] == job_id)
    forecast_problem = replay.build(cell, 62)
    records, recording = replay.record(forecast_problem, cell)
    print(job_id, "recorded", recording, flush=True)
    replay_start = perf_counter()
    first, programs, replay_mismatches = replay.inspect_replays(forecast_problem, cell, records)
    main = forecast(records, list(range(len(records))), first, programs)
    main["replay_seconds"] = perf_counter() - replay_start
    begin = perf_counter()
    subsets = {}
    attempts = sorted({r["attempt"] for r in records})
    for n in (5,10,20):
        if len(attempts) >= n:
            selection = {attempts[(2*i+1)*len(attempts)//(2*n)] for i in range(n)}
            indices = [j for j, r in enumerate(records) if r["attempt"] in selection]
            subsets[str(n)] = forecast(records, indices, first, programs)
    output.mkdir()
    frozen = {"cell": cell["id"], "main": main, "subsets": subsets, "M_replay_mismatches": replay_mismatches,
              "subsets_seconds": perf_counter() - begin}
    path = output / "forecast.json"
    to_json(path, frozen)
    digest = sha(path)
    print(job_id, "frozen forecast SHA-256", digest, "forecast", main["gains"], "choice", main["selected"], flush=True)
    result, same = truth(replay.build(cell, 63), forecast_problem.y0, cell)
    gates = qualifies(recording, replay_mismatches, result, same, main, subsets)
    build_cost = replay.builds(forecast_problem, cell, records)
    data = {"cell": cell, "study_commit": study, "plan_sha256": sha(plan_path), "processor": processor(),
            "recording": recording, "first_pass": first,
            "recorded": [{"attempt": r["attempt"], "method": r["kind"], "stats": r["recorded"]} for r in records],
            "forecast": frozen, "forecast_sha256": digest, "gates": gates,
            "truth": result, "same_seed": same, "build_cost": build_cost}
    to_json(output / "cell.json", data)
    seal_artifact(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("study")
    parser.add_argument("output", type=Path)
    parser.add_argument("--cell", required=True)
    args = parser.parse_args()
    run(args.plan, args.cell, args.study, args.output)


if __name__ == "__main__":
    main()
