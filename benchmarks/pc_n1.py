"""Run PC-N1 using the PC-E1 observer, reference and error calculation."""

import argparse
import math
import shutil
from collections import Counter
from dataclasses import replace
from functools import partial
from pathlib import Path

import jax

from benchmarks import pc_c1_run as stage0
from benchmarks.pc_c1_fidelity import lower_python_steps
from benchmarks.pc_c1_problem import Problem
from benchmarks.pc_c1_reference import rhs_identity, split
from benchmarks.pc_c1_stage1_analysis import snapshot_state
from benchmarks.pc_c1_stage1_artifact import seal_artifact, sha
from benchmarks.pc_c1_stage1_estimator import EstimatorObserver, build_driver, primary_steps
from benchmarks.pc_c1_stage1_plan import CONTROL_DT0, read_json, write_json
from benchmarks.pc_c1_stage1_run import control_problem
from benchmarks.pc_e1 import (
    configure_trajectory,
    measure_errors,
    point_error,
    record_trajectory,
    reference_levels,
    target_times,
)
from benchmarks.pc_m5 import StudyPort, failure_label
from benchmarks.pc_m5_a1 import time_controls
from benchmarks.pc_n1_newton import weighted_solver

SAVED_TARGETS = (2.0, 20.0, 100.0)
KAPPA = {"N": 1e-3, "N2": 1e-2, "W": 1e-3, "Y": 1e-3}


def scheduled_targets(job, spec):
    if spec["part"] in ("A", "B"):
        return target_times(job["horizon"])
    if spec["part"] == "C" and spec["arm"] in ("P", "N"):
        return SAVED_TARGETS
    return ()


def new_problem(job):
    return (Problem(job["size"], job["seed"]) if job["problem"] == "schnakenberg"
            else control_problem(job["problem"], job["size"]))


def settings(job, spec, directory, problem, targets):
    main = job["problem"] == "schnakenberg"
    e_spec = spec | {"arm": "X1" if main else "E"}
    cell, port = configure_trajectory(job, e_spec, directory, problem, targets)
    cell = replace(cell, nk=spec["nk"])
    full = spec["part"] == "C" and spec["arm"] in ("P", "N")
    if spec["arm"] == "P":
        if full:
            port.build_driver = partial(build_driver, primary_inverse=port.inverse, snapshot_full=True)
        return cell, port
    if not main:
        # StudyPort routes an estimator build through the shared observer. Use
        # the same FFT object as PC-E1 for both the solve and the logged filter.
        configured = job | {"dt0": CONTROL_DT0[job["problem"]]}
        port = StudyPort(spec | {"arm": "X0", "newton_tol": 1e-8}, configured, directory, problem,
                         targets=targets)
        port.inverse = problem.preconditioner
    pid = cell.pid()
    solver = weighted_solver(pid.atol, pid.rtol, KAPPA[spec["arm"]], ew=spec["arm"] == "W")
    steps = primary_steps(solver, cn_start_at_previous=spec["arm"] == "Y")
    port.build_driver = partial(
        build_driver, primary_inverse=port.inverse if main else None,
        steps=steps, snapshot_full=full,
    )
    return cell, port


def programs(job, *, arms=None):
    problem = new_problem(job)
    hashes = {}
    for spec in job["runs"]:
        if arms is not None and spec["arm"] not in arms:
            continue
        targets = scheduled_targets(job, spec)
        cell, port = settings(job, spec, Path("."), problem, targets)
        watch = EstimatorObserver(lambda row: None, seed=cell.seed)
        n = stage0.MAX_STEPS
        port.build(problem.model, cell.method_enum, n, n, cell.pid(),
                   problem.preconditioner, stage0.nk_params(cell), watch,
                   rho=lambda y: stage0.observer.reaction_radius(problem, y), instruments=True)
        _, digest = lower_python_steps(port.driver, problem.y0, 0.0, job["horizon"], (port.dt0,))
        hashes[spec["id"]] = digest[0]
        jax.clear_caches()
    return hashes


def callback_free(problem, cell, port, steps):
    builder = port.build_driver
    if isinstance(port, StudyPort):
        return builder(problem.model, cell.method_enum, steps, steps, cell.pid(), problem.preconditioner,
                       stage0.nk_params(cell), None, instruments=False)
    return build_driver(problem.model, cell.method_enum, steps, steps, cell.pid(), problem.preconditioner,
                        stage0.nk_params(cell), None, instruments=False)


def read_diagnostics(spec, directory):
    labels, newton, krylov = Counter(), Counter(), Counter()
    margin, saved = [], {}
    is_saved = spec["part"] == "C" and spec["arm"] in ("P", "N")
    cutoff = KAPPA.get(spec["arm"], 1e-8)
    for row in stage0.read_rows(directory / "attempts.jsonl.gz"):
        label = failure_label(row, cutoff)
        if label:
            labels[label] += 1
        primary = row["primary"]
        newton[primary["newton_iters"]] += 1
        krylov.update(correction["krylov_iterations"] for correction in primary["corrections"])
        if row["accepted"]:
            t, h = row["t"], row["h"]
            if t >= 20 and spec["method"] == "cn" and spec["part"] in ("C", "D"):
                margin.append((h, row["raw_error_ratio"], row["estimate"]["ratio_fh"], row["estimate"]["ratio_fm"]))
            if is_saved:
                for target in SAVED_TARGETS:
                    if target not in saved and t < target <= t+h:
                        saved[target] = {
                            "start": t, "h": h, "h_prev": row["h_prev"], "stage": row["stage"],
                            "attempt": row["id"],
                        }
    result = {
        "solver_failures": {name: labels[name] for name in ("Floor", "Budget", "Other")},
        "corrections_per_attempt": dict(newton), "iterations_per_correction": dict(krylov),
    }
    if spec["method"] == "cn" and spec["part"] in ("C", "D"):
        def finite_column(index):
            return [q[index] for q in margin if isinstance(q[index], (int, float)) and math.isfinite(q[index])]

        result["margin"] = {
            "accepted": len(margin), "min_h": min(finite_column(0), default=None),
            "max_unfiltered": max(finite_column(1), default=None),
            "max_backward_euler_filter": max(finite_column(2), default=None),
            "max_method_filter": max(finite_column(3), default=None),
            "nonfinite": [len(margin) - len(finite_column(i)) for i in (1, 2, 3)],
        }
    return result, saved


def record_states(directory, available, saved, problem):
    directory.mkdir(parents=True, exist_ok=False)
    index = {}
    for target, row in sorted(available.items()):
        if target not in saved:
            raise ValueError(f"No accepted-step metadata for snapshot {target}")
        arrays = snapshot_state(row["path"])
        if any(value.shape != problem.y0[key].shape for key, value in arrays.items()):
            raise ValueError(f"Snapshot {target} does not contain padded states")
        name = f"t{target:g}.npz"
        shutil.copyfile(row["path"], directory / name)
        index[str(target)] = saved[target] | {"file": name, "time": row["time"]}
    write_json(directory / "index.json", index)
    return index


def run_job(plan_path, job_id, work, output, study):
    plan = read_json(plan_path)
    job, = (job for job in plan["jobs"] if job["id"] == job_id)
    main = job["problem"] == "schnakenberg"
    problem = new_problem(job)
    use_reference = job["part"] in ("A", "B")
    if use_reference:
        operators, reaction = split(problem)
        gate = rhs_identity(problem, job["seed"] if main else 20260821, operators, reaction)
        if not gate["passed"]:
            raise ValueError(f"{job_id}: RHS identity check failed: {gate}")
    else:
        gate = None
    output.mkdir(parents=True, exist_ok=False)
    records, timing = [], {}
    for spec in job["runs"]:
        print(f"{job_id}: {spec['id']}", flush=True)
        directory = work / spec["id"]
        targets = scheduled_targets(job, spec)
        cell, port = settings(job, spec, directory, problem, targets)
        row, available = record_trajectory(cell, port, directory, problem)
        diagnostics, saved = read_diagnostics(spec, directory)
        row = spec | row | diagnostics
        if spec["part"] == "C" and spec["arm"] in ("P", "N"):
            state_path = Path("states") / job_id / spec["id"]
            index = record_states(output / state_path, available, saved, problem)
            row["states"] = {"path": state_path.as_posix(), "targets": index}
        if spec["part"] == "B" and spec["rtol"] == "1e-4" and spec["arm"] in ("P", "N"):
            timing.setdefault(spec["method"], []).append((spec, cell, port))
        records.append((row, available, targets))
        jax.clear_caches()

    if use_reference:
        times = sorted({item["time"] for _, available, _ in records for item in available.values()})
        reference, check = reference_levels(problem, main, times, operators, reaction)
        comparators = {t: point_error(reference[t], check[t]) for t in times}
        for row, available, targets in records:
            row.update(measure_errors(targets, available, reference, comparators, row["complete"]))

    timed = {}
    for method, configurations in timing.items():
        timed[method] = time_controls(
            problem, configurations, job | {"dt0": CONTROL_DT0[job["problem"]]},
            repeats=5, make_driver=callback_free,
        )
    write_json(output / "cell.json", {
        "job": job, "study_commit": study, "plan_sha256": sha(plan_path),
        "rhs_identity": gate, "runs": [row for row, _, _ in records], "timing": timed,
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
