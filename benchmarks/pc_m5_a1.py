"""Run sealed PC-M5 A1 cells and assess them against the registered reference ladders."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import jax

from benchmarks import pc_c1_run as stage0
from benchmarks.pc_c1_problem import FIELDS, Cell, Problem
from benchmarks.pc_c1_reference import kernels, split
from benchmarks.pc_c1_stage1_analysis import snapshot_state, snapshots, table
from benchmarks.pc_c1_stage1_artifact import seal_artifact, sha, verify_artifact
from benchmarks.pc_c1_stage1_plan import STAGE0, read_budget, read_json, write_json
from benchmarks.pc_c1_stage1_points import (
    aligned,
    field_increments,
    increments,
    load_levels,
    march_targets,
)
from benchmarks.pc_c1_stage1_reference import TARGETS
from benchmarks.pc_c1_stage1_run import control_problem
from benchmarks.pc_c1_stage1_verdict import point_test
from benchmarks.pc_m5 import StudyPort, apply_time, callback_free_driver, failure_label
from benchmarks.pc_m5_preconditioner import SOURCE_COMMIT

ARMS = {
    "M1": {"schnakenberg": "M1", "control": "M0"},
    "X0": {"schnakenberg": "X0", "control": "X0"},
}


def time_controls(problem, configurations, job, *, repeats=3, make_driver=callback_free_driver):
    binaries, output = {}, {}
    args = problem.y0, 0.0, job["horizon"], job["dt0"]
    for spec, cell, port in configurations:
        name = spec["id"]
        started = perf_counter()
        driver = make_driver(problem, cell, port, stage0.MAX_STEPS)
        lowering = driver.lower(*args)
        if "callback" in lowering.as_text():
            raise ValueError(f"{name} control timing still contains a host callback")
        binaries[name] = lowering.compile()
        warm = jax.block_until_ready(binaries[name](*args))
        output[name] = {
            "warmup_seconds": perf_counter() - started,
            "warmup_status": int(warm.status), "trials": [],
        }
    for _ in range(repeats):
        for name, run in binaries.items():
            started = perf_counter()
            result = jax.block_until_ready(run(*args))
            elapsed = perf_counter() - started
            output[name]["trials"].append({
                "seconds": elapsed, "status": int(result.status), "final_time": float(result.t_final),
                "accepted": int(result.n_accepted), "rejected": int(result.n_rejected),
            })
    for entry in output.values():
        entry["median_seconds"] = median(row["seconds"] for row in entry["trials"])
        entry["complete"] = all(
            row["status"] == 0 and row["final_time"] == job["horizon"] for row in entry["trials"]
        )
    return output


def record_trajectory(job, spec, directory, problem, realization, digest, *, port_type=StudyPort):
    cell = Cell(job["size"], job["method"], job["rtol"], job["seed"], spec["nk"])
    port = port_type(spec, job, directory, problem, realization, digest)
    with patch.object(stage0, "Problem", lambda *_: problem):
        run = port.record(cell, directory)
    return cell, port, run


def run_cell(job, output, study_commit, *, realization=0, expected=None):
    problem = (Problem(job["size"], job["seed"]) if job["problem"] == "schnakenberg"
               else control_problem(job["problem"], job["size"]))
    output.mkdir(parents=True, exist_ok=False)
    records, configurations = [], []
    for spec in job["runs"]:
        directory = output / spec["id"]
        digest = expected[spec["id"]] if expected is not None else None
        cell, port, run = record_trajectory(job, spec, directory, problem, realization, digest)
        labels, fallbacks = Counter(), Counter()
        for row in stage0.read_rows(directory / "attempts.jsonl.gz"):
            label = failure_label(row, spec["newton_tol"])
            if label is not None:
                labels[label] += 1
            for role in ("primary", "auxiliary"):
                if row[role] is not None:
                    fallbacks[role] += row[role].get("guard_fallbacks", 0)
        records.append(spec | {
            "complete": run["complete"], "final_time": run["final_time"], "seconds_instrumented": run["seconds"],
            "jvps": run["counts"].get("jvps", 0), "attempts": run["counts"].get("attempts", 0),
            "solver_failures": dict(labels), "fallbacks": dict(fallbacks),
            "apply": apply_time(problem, port.inverse, job["dt0"]),
            "program_sha256": port.hashes[0], "cpu_model": run["cpu_model"],
        })
        if realization:
            records[-1].update(requested_dt0=run["requested_dt0"], attempted_dt0=run["attempted_dt0"])
        if job["role"] == "control":
            configurations.append((spec, cell, port))
        else:
            jax.clear_caches()
    if configurations:
        timings = time_controls(problem, configurations, job)
        for row in records:
            row["timing"] = timings[row["id"]]
    report = {
        "job": job, "study_commit": study_commit, "runs": records, "preconditioner_source_commit": SOURCE_COMMIT,
    }
    if realization:
        report["realization"] = realization
    write_json(output / "cell.json", report)
    seal_artifact(output)


def verified_reference(directory, job, expected_commit):
    verify_artifact(directory)
    metadata = read_json(directory / "reference.json")
    planned = metadata["job"]
    finest = 10 if (job["size"], job["seed"]) == (64, 43) else 8
    if (metadata["code_commit"] != expected_commit or metadata["status"] != "complete"
            or not metadata["rhs_identity"]["passed"] or planned["id"] != job["reference"]
            or planned["size"] != job["size"] or planned["seed"] != job["seed"] or planned["horizon"] != 2
            or any(f"L{level}" not in metadata["levels"] for level in range(finest - 3, finest + 1))):
        raise ValueError(f"Unverified L{finest} reference for {job['id']}")
    return load_levels(directory), finest


def measured_accuracy(job, directory, levels, finest):
    tol = 1e-8 if job["size"] == 64 else 1e-7
    targets_by_arm = {
        spec["arm"]: snapshots(directory / spec["id"]) for spec in job["runs"] if spec["newton_tol"] == tol
    }
    return accuracy_from_snapshots(job, targets_by_arm, levels, finest)


def accuracy_from_snapshots(job, targets_by_arm, levels, finest):
    queries = defaultdict(set)
    for targets in targets_by_arm.values():
        for target in TARGETS:
            if target in targets:
                queries[target].add(targets[target]["time"])
    advance, partial = kernels(*split(Problem(job["size"], job["seed"])))
    states = march_targets(levels, advance, partial, queries)
    observations = {}
    for arm, targets in targets_by_arm.items():
        by_target = {}
        for target in TARGETS:
            if target in targets:
                item = targets[target]
                local = states[target][item["time"]]
                by_target[target] = {
                    "time": item["time"],
                    "errors": aligned(local[f"L{finest}"], snapshot_state(item["path"])),
                    "increments": increments(local, finest),
                }
        observations[arm] = by_target
    rows = {}
    baseline = observations["F1"]
    for arm, candidates in observations.items():
        if arm == "F1":
            continue
        rows[arm] = []
        for target in TARGETS:
            a, b = candidates.get(target, {}), baseline.get(target, {})
            for field in FIELDS:
                point = point_test(
                    target, a.get("errors", {}).get(field), b.get("errors", {}).get(field),
                    field_increments(a.get("increments", {}), field), field_increments(b.get("increments", {}), field),
                    None, finest=finest,
                )
                rows[arm].append(point | {"field": field, "time_A": a.get("time"), "time_B": b.get("time")})
    return rows


def cell_verdicts(job, report, accuracy):
    records = {(row["arm"], row["newton_tol"]): row for row in report["runs"]}
    results = {}
    control = job["role"] == "control"
    tol = 1e-8 if job["size"] == 64 else 1e-7
    baseline = records["F0" if control else "F1", tol]
    for name, roles in ARMS.items():
        arm = roles["control" if control else "schnakenberg"]
        row = records[arm, tol]
        complete = row["complete"] and baseline["complete"]
        evidence = {"arm": arm, "baseline": baseline["arm"], "complete": complete,
                    "jvps": row["jvps"], "baseline_jvps": baseline["jvps"]}
        if control:
            timing, before = row["timing"], baseline["timing"]
            passed = (complete and timing["complete"] and before["complete"]
                      and row["jvps"] <= 1.05 * baseline["jvps"]
                      and timing["median_seconds"] <= 1.15 * before["median_seconds"])
            evidence.update(controls=passed, timing=timing, baseline_timing=before)
        elif job["role"] == "confirmatory":
            budget = row["solver_failures"].get("Budget", 0)
            evidence.update(budget=budget, attempts=row["attempts"],
                            failures=complete and row["attempts"] > 0 and budget <= 0.01 * row["attempts"],
                            work=complete and row["jvps"] <= 0.5 * baseline["jvps"])
        if job["reference"] is not None:
            valid = [point for point in accuracy[arm] if point["test"] == "reference"]
            evidence.update(valid_points=len(valid), accuracy=(
                False if not complete else all(point["passed"] for point in valid) if valid else None
            ))
        results[name] = evidence
    return results


def decide(reports):
    output = {}
    for arm in ARMS:
        verdicts = {}
        for label in ("failures", "work", "accuracy", "controls"):
            cells = {key: value[arm][label] for key, value in reports.items() if label in value[arm]}
            if not cells:
                raise ValueError(f"No {arm} cells for {label}")
            if label == "accuracy" and any(value is None for value in cells.values()):
                result = "not assessed"
            else:
                result = "holds" if all(cells.values()) else "fails"
            verdicts[label] = {"result": result, "cells": cells}
        states = {name: row["result"] for name, row in verdicts.items()}
        if states["accuracy"] == "not assessed":
            recommendation = "not assessed"
        elif all(state == "holds" for state in states.values()):
            recommendation = "state-aware mean-field option" if arm == "M1" else "E and mean-field at the default setting"
        elif arm == "M1" and states["controls"] == "fails" and all(
            states[label] == "holds" for label in ("failures", "work", "accuracy")
        ):
            recommendation = "per-model option"
        else:
            recommendation = "negative result"
        output[arm] = {"verdicts": verdicts, "decision": recommendation}
    return output


def summarize(plan, artifacts, reference_sources, output, study_commit, plan_sha256):
    reports, verdicts = {}, {}
    budget = read_budget(STAGE0)
    for job in plan["jobs"]:
        directory = artifacts / job["id"]
        verify_artifact(directory)
        report = read_json(directory / "cell.json")
        if (report["job"] != job or report["study_commit"] != study_commit
                or [row["id"] for row in report["runs"]] != [spec["id"] for spec in job["runs"]]):
            raise ValueError(f"Cell inputs differ from the PC-M5 plan: {job['id']}")
        accuracy, digest = {}, None
        if job["reference"] is not None:
            reference, expected_commit = reference_sources[job["reference"]]
            levels, finest = verified_reference(reference, job, expected_commit)
            accuracy = measured_accuracy(job, directory, levels, finest)
            digest = sha(reference / "SHA256SUMS")
        verdicts[job["id"]] = cell_verdicts(job, report, accuracy)
        key = f'{job["size"]}-{job["seed"]}-{job["method"]}-{job["rtol"]:g}-K0'
        historical = budget.get(key) if job["problem"] == "schnakenberg" else None
        reports[job["id"]] = report | {
            "accuracy": accuracy, "reference_manifest_sha256": digest,
            "cell_manifest_sha256": sha(directory / "SHA256SUMS"),
            "archived_F0": {"key": key, "counts": historical["counts"]} if historical else None,
            "outcomes": verdicts[job["id"]],
        }
    decisions = decide(verdicts)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "pc_m5_a1.json", {
        "plan_sha256": plan_sha256, "study_commit": study_commit, "cells": reports, "decisions": decisions,
    })
    body = ["# PC-M5 A1 results", "", table(("Arm", "Budget failures", "Work", "Accuracy", "Controls", "Decision"), (
        (arm, *(row["verdicts"][key]["result"] for key in ("failures", "work", "accuracy", "controls")),
         row["decision"])
        for arm, row in decisions.items()
    )), "", "## Cell measurements", "", table(
        ("Cell", "Arm", "Newton tolerance", "Complete", "Attempts", "JVPs", "Budget failures",
         "Instrumented seconds", "Median callback-free seconds"),
        ((cell, row["arm"], row["newton_tol"], row["complete"], row["attempts"], row["jvps"],
          row["solver_failures"].get("Budget", 0), row["seconds_instrumented"],
          row.get("timing", {}).get("median_seconds")) for cell, report in reports.items() for row in report["runs"]),
    )]
    (output / "PC_M5_A1_RESULTS.md").write_text("\n".join(body) + "\n")
    seal_artifact(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "summarize"))
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("study_commit")
    parser.add_argument("--job")
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--references", type=Path)
    args = parser.parse_args(argv)
    plan = read_json(args.plan)
    if plan["schema"] != "pc-m5-plan-a1" or not plan["fits_ceiling"] or plan["runner_hours"] > 12:
        parser.error("The frozen PC-M5 A1 plan does not meet the launch requirements")
    jax.config.update("jax_enable_x64", True)
    if args.action == "run":
        job, = (job for job in plan["jobs"] if job["id"] == args.job)
        run_cell(job, args.output, args.study_commit)
    else:
        references = {
            name: (Path(row["directory"]), row["commit"]) for name, row in read_json(args.references).items()
        }
        summarize(plan, args.artifacts, references, args.output, args.study_commit, sha(args.plan))


if __name__ == "__main__":
    main()
