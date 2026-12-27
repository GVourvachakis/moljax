"""Run one PC-E1 job with exact-time ETDRK4 reference comparisons."""

import argparse
import math
from pathlib import Path
from unittest.mock import patch

import jax
import numpy as np

from benchmarks import pc_c1_run as stage0
from benchmarks.pc_c1_alignment import compare
from benchmarks.pc_c1_problem import FIELDS, Cell, Problem
from benchmarks.pc_c1_reference import initial, kernels, rhs_identity, split
from benchmarks.pc_c1_stage1_analysis import snapshot_state, snapshots
from benchmarks.pc_c1_stage1_artifact import seal_artifact, sha
from benchmarks.pc_c1_stage1_plan import CONTROL_DT0, read_json, write_json
from benchmarks.pc_c1_stage1_reference import STEPS, SWITCH, march
from benchmarks.pc_c1_stage1_run import TrajectoryPort, control_problem
from benchmarks.pc_m5 import StudyPort


def target_times(horizon):
    return tuple(horizon * i / 20 for i in range(1, 21))


def graded_reference(state, times, h, advance, partial):
    before = tuple(t for t in times if t <= SWITCH)
    after = tuple(t for t in times if t > SWITCH)
    if not after:
        return march(state, 0.0, before, h / 16, advance, partial)
    first = march(state, 0.0, (*before, SWITCH), h / 16, advance, partial)
    second = march(first[SWITCH], SWITCH, after, h, advance, partial)
    return {t: first[t] for t in before} | second


def reference_levels(problem, main, times, operators, reaction):
    advance, partial = kernels(operators, reaction)
    state = initial(problem)
    if main:
        return tuple(graded_reference(state, times, STEPS[level], advance, partial)
                     for level in ("L8", "L7"))
    return tuple(march(state, 0.0, times, STEPS[level], advance, partial) for level in ("L3", "L2"))


def point_error(target, candidate):
    if any(not np.all(np.isfinite(state[field])) for state in (target, candidate) for field in FIELDS):
        return None, "non-finite snapshot"
    try:
        values = compare(target=target, candidate=candidate)
    except RuntimeError as error:
        return None, str(error)
    if any(not math.isfinite(value) for key in ("aligned", "raw") for value in values[key].values()):
        return None, "non-finite relative error"
    return values, None


def error_summary(points, key):
    errors = [point[key] for point in points]
    if any(value is None for value in errors):
        return None, None
    average = math.exp(math.fsum(map(math.log, errors)) / len(errors)) if min(errors) > 0 else 0.0
    return average, max(errors)


def measure_errors(targets, available, reference, checks, complete):
    points = []
    for target in targets:
        item = available.get(target)
        if item is None:
            points.append(dict(target=target, time=None, error=None, raw=None,
                               reference_discrepancy=None, valid=False, reason="missing snapshot"))
            continue
        time = item["time"]
        if time < target:
            raise ValueError(f"Snapshot at {time} precedes its target {target}")
        values, reason = point_error(reference[time], snapshot_state(item["path"]))
        check, check_reason = checks[time]
        error = max(values["aligned"].values()) if values is not None else None
        raw = max(values["raw"].values()) if values is not None else None
        discrepancy = max(check["aligned"].values()) if check is not None else None
        valid = error is not None and discrepancy is not None and discrepancy <= 0.1 * error
        points.append({
            "target": target, "time": time, "errors": values, "reference_check": check,
            "error": error, "raw": raw, "reference_discrepancy": discrepancy, "valid": valid,
            "reason": reason or check_reason or (None if valid else "reference check exceeds one tenth"),
        })
    epsilon, maximum = error_summary(points, "error")
    raw_epsilon, raw_maximum = error_summary(points, "raw")
    return {
        "epsilon": epsilon, "maximum": maximum, "raw_epsilon": raw_epsilon,
        "raw_maximum": raw_maximum, "valid": complete and all(p["valid"] for p in points),
        "targets": points,
    }


def configure_trajectory(job, spec, directory, problem, targets):
    main = job["problem"] == "schnakenberg"
    cell = Cell(job["size"], spec["method"], float(spec["rtol"]), job["seed"], "K1" if main else "K0")
    if main:
        port = StudyPort(spec | {"newton_tol": 1e-8}, job | {"dt0": 0.01}, directory, problem,
                         spec["realization"], targets=targets)
    else:
        port = TrajectoryPort(spec["arm"], 0, job["horizon"], directory,
                              nominal=CONTROL_DT0[job["problem"]], targets=targets)
    return cell, port


def trajectory(job, spec, directory, problem, targets):
    cell, port = configure_trajectory(job, spec, directory, problem, targets)
    return record_trajectory(cell, port, directory, problem)


def record_trajectory(cell, port, directory, problem):
    with patch.object(stage0, "Problem", lambda *_: problem):
        row = port.record(cell, directory)
    counts = row["counts"]
    residual = counts.get("residual_evaluations", 0)
    jvps = counts.get("jvps", 0)
    result = {
        "complete": row["complete"], "status": row["core_status"], "final_time": row["final_time"],
        "attempts": counts.get("attempts", 0), "accepted": row["accepted"],
        "rejected": row["rejected"], "jvps": jvps, "residual_evaluations": residual,
        "function_evaluations": jvps + residual, "rhs_setup_outside_solves": row["extra_rhs_evaluations"],
        "rejections_by_cause": {key: n for key, n in row["causes"].items() if key != "A"},
        "lowered_sha256": row["lowered_sha256"], "stream_sha256": row["stream_sha256"],
        "requested_dt0": row["requested_dt0"], "attempted_dt0": row["attempted_dt0"],
    }
    return result, snapshots(directory)


def run_job(plan_path, job_id, work, output, study):
    plan = read_json(plan_path)
    job, = (job for job in plan["jobs"] if job["id"] == job_id)
    main = job["problem"] == "schnakenberg"
    problem = Problem(job["size"], job["seed"]) if main else control_problem(job["problem"], job["size"])
    operators, reaction = split(problem)
    gate = rhs_identity(problem, job["seed"] if main else 20260821, operators, reaction)
    if not gate["passed"]:
        raise ValueError(f"{job_id}: RHS identity check failed: {gate}")
    targets = target_times(job["horizon"])
    out = []
    for spec in job["runs"]:
        print(f"{job_id}: {spec['id']}", flush=True)
        record, available = trajectory(job, spec, work / spec["id"], problem, targets)
        out.append((spec | record, available))
        jax.clear_caches()
    times = sorted({item["time"] for _, available in out for item in available.values()})
    print(f"{job_id}: reference and check at {len(times)} distinct times", flush=True)
    reference, check = reference_levels(problem, main, times, operators, reaction)
    checks = {time: point_error(reference[time], check[time]) for time in times}
    runs = [
        row | measure_errors(targets, available, reference, checks, row["complete"])
        for row, available in out
    ]
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "cell.json", {
        "job": job, "study_commit": study, "plan_sha256": sha(plan_path),
        "rhs_identity": gate, "reference_spacings": [STEPS[x] for x in (("L8", "L7") if main else ("L3", "L2"))],
        "reference_queries": len(times), "runs": runs,
    })
    seal_artifact(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("job")
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("study")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    run_job(args.plan, args.job, args.work, args.output, args.study)


if __name__ == "__main__":
    main()
