"""Assess sealed PC-E1 cells and publish a single self-contained summary."""

import argparse
import math
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
from statistics import median

from benchmarks.pc_c1_stage1_artifact import seal_artifact, sha, verify_artifact
from benchmarks.pc_c1_stage1_plan import METHODS, read_json, write_json
from benchmarks.pc_e1_plan import COMPARISONS


def usable_coordinate(run):
    error = run["epsilon"]
    return error is not None and math.isfinite(error) and error > 0 and run["jvps"] > 0


def unusable_reason(run):
    if not run["complete"]:
        return "incomplete"
    if not run["valid"]:
        return "invalid reference comparison"
    if not usable_coordinate(run):
        return "no log coordinate"
    return None


def estimator_curve(runs):
    if any(not usable_coordinate(run) for run in runs):
        return None
    knots = {}
    for run in sorted(runs, key=lambda row: (row["epsilon"], row["jvps"], float(row["rtol"]))):
        knots.setdefault(run["epsilon"], run)
    return list(knots.values())


def work_ratio(baseline, curve):
    reason = unusable_reason(baseline)
    if reason:
        return None, f"present estimate: {reason}", []
    if not curve:
        return None, "E interpolation brackets unverified", []
    error = baseline["epsilon"]
    if error < curve[0]["epsilon"] or error > curve[-1]["epsilon"]:
        return None, "error outside E's range", []
    index = bisect_left([run["epsilon"] for run in curve], error)
    upper = curve[index]
    points = [upper] if upper["epsilon"] == error else [curve[index - 1], upper]
    names = [run["id"] for run in points]
    for run in points:
        if reason := unusable_reason(run):
            return None, f"E {run['id']}: {reason}", names
    if len(points) == 1:
        return upper["jvps"] / baseline["jvps"], None, names
    lower = points[0]
    scale = lower["epsilon"]
    weight = math.log1p((error - scale) / scale) / math.log1p((upper["epsilon"] - scale) / scale)
    lower_ratio = lower["jvps"] / baseline["jvps"]
    upper_ratio = upper["jvps"] / baseline["jvps"]
    return lower_ratio * (upper_ratio / lower_ratio) ** weight, None, names


def compare_curves(job, runs):
    cases, equal_tolerance = [], []
    for method in METHODS:
        selected = [r for r in runs if r["method"] == method and r["realization"] == 0]
        baseline = {r["rtol"]: r for r in selected if r["arm"] == job["baseline_arm"]}
        estimator = {r["rtol"]: r for r in selected if r["arm"] == job["estimator_arm"]}
        curve = estimator_curve(estimator.values())
        for tol, run in baseline.items():
            ratio = None
            reason = None
            other = estimator.get(tol)
            if other is None:
                reason = "E was not run at this tolerance"
            elif not run["complete"] or not other["complete"]:
                reason = "incomplete run"
            elif run["epsilon"] is None or other["epsilon"] is None or run["epsilon"] == 0:
                reason = "no finite error ratio"
            else:
                ratio = other["epsilon"] / run["epsilon"]
            equal_tolerance.append({"method": method, "rtol": tol, "ratio": ratio, "reason": reason})
        for tol in COMPARISONS:
            rho, reason, points = work_ratio(baseline[tol], curve)
            cases.append({
                "job": job["id"], "problem": job["problem"], "seed": job["seed"],
                "method": method, "rtol": tol, "rho": rho, "reason": reason,
                "baseline": baseline[tol]["id"], "estimator_points": points,
            })
    return cases, equal_tolerance


def decide(cases, controls):
    main, control = [], defaultdict(list)
    failures = []
    for row in cases:
        rho = row["rho"]
        if rho is None:
            continue
        if row["problem"] == "schnakenberg":
            main.append(rho)
            limit = 1.0
        else:
            control[(row["problem"], row["method"])].append(rho)
            limit = 1.05
        if rho > limit:
            failures.append(row)
    control_assessed = {
        f"{problem}/{method}": len(control[(problem, method)])
        for problem in controls for method in METHODS
    }
    complete = len(main) >= 20 and all(control_assessed.values())
    outcome = "negative result" if failures else "holds" if complete else "not assessed"
    values = [row["rho"] for row in cases if row["rho"] is not None]
    return {
        "outcome": outcome, "main_assessed": len(main), "control_assessed": control_assessed,
        "failures": failures, "median_rho": median(values) if values else None,
        "range_rho": [min(values), max(values)] if values else None,
    }


def table(columns, rows):
    def render(value):
        if value is None:
            return "—"
        return f"{value:.8g}" if isinstance(value, float) else str(value)

    return [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
        *("| " + " | ".join(map(render, row)) + " |" for row in rows),
    ]


def markdown(report):
    result = report["verdict"]
    lines = [
        "# PC-E1 matched-accuracy results", "",
        f"**Outcome** {result['outcome']}. Main coverage was {result['main_assessed']} of 24.",
        "", "## Matched work", "",
        *table(("Job", "Method", "Tolerance", "ρ", "Reason when unassessed"), (
            (row["job"], row["method"], row["rtol"], row["rho"], row["reason"])
            for row in report["cases"]
        )), "", "## Error ratio at equal tolerance", "",
        *table(("Job", "Method", "Tolerance", "ε E / present", "Reason"), (
            (cell["job"]["id"], row["method"], row["rtol"], row["ratio"], row["reason"])
            for cell in report["cells"].values() for row in cell["equal_tolerance"]
        )), "", "## Trajectories", "",
        "ε is the geometric mean of the per-target errors. Each per-target error is the larger of the two fields.",
        "",
        *table(("Job", "Run", "ε", "Max ε", "Raw ε", "Raw max", "JVPs", "Residual evals",
                "Function evals", "Attempts", "Accepted", "Rejected by cause", "Status"), (
            (cell["job"]["id"], run["id"], run["epsilon"], run["maximum"],
             run["raw_epsilon"], run["raw_maximum"], run["jvps"], run["residual_evaluations"],
             run["function_evaluations"], run["attempts"], run["accepted"],
             ", ".join(f"{cause} {n}" for cause, n in run["rejections_by_cause"].items()) or "none",
             unusable_reason(run) or "complete and valid")
            for cell in report["cells"].values() for run in cell["runs"]
        )),
    ]
    return "\n".join(lines) + "\n"


def sealed_cell(artifacts, job, study, digest):
    matches = sorted(artifacts.glob(f"pc-e1-cell-{job['id']}-a*"))
    if not matches:
        raise ValueError(f"{job['id']}: no sealed cell")
    directory = max(matches, key=lambda path: int(path.name.rsplit("-a", 1)[1]))
    verify_artifact(directory)
    cell = read_json(directory / "cell.json")
    if (cell["job"] != job or cell["study_commit"] != study or cell["plan_sha256"] != digest
            or not cell["rhs_identity"]["passed"]):
        raise ValueError(f"{job['id']}: cell does not match the launch")
    if len(cell["runs"]) != len(job["runs"]):
        raise ValueError(f"{job['id']}: run count differs from the plan")
    for record, spec in zip(cell["runs"], job["runs"], strict=True):
        if any(record[key] != value for key, value in spec.items()):
            raise ValueError(f"{job['id']}: sealed run differs from planned {spec['id']}")
    return cell, sha(directory / "SHA256SUMS")


def summarize(plan_path, artifacts, output, study):
    plan = read_json(plan_path)
    digest = sha(plan_path)
    cells, seals, cases = {}, {}, []
    for job in plan["jobs"]:
        cell, seals[job["id"]] = sealed_cell(artifacts, job, study, digest)
        cell_cases, cell["equal_tolerance"] = compare_curves(job, cell["runs"])
        cases.extend(cell_cases)
        cells[job["id"]] = cell
    controls = [job["problem"] for job in plan["jobs"] if job["problem"] != "schnakenberg"]
    report = {
        "schema": "pc-e1-results-v1", "study_commit": study, "plan_sha256": digest,
        "projected_runner_seconds": plan["runner_seconds"], "cases": cases, "cells": cells,
        "seals": seals, "verdict": decide(cases, controls),
    }
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "pc_e1.json", report)
    (output / "PC_E1_RESULTS.md").write_text(markdown(report))
    seal_artifact(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("study")
    args = parser.parse_args()
    summarize(args.plan, args.artifacts, args.output, args.study)
