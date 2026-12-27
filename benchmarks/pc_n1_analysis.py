"""Apply the registered PC-N1 comparisons to sealed job outputs."""

import argparse
import shutil
from collections import defaultdict
from pathlib import Path
from statistics import median

from benchmarks.pc_c1_stage1_artifact import seal_artifact, sha, verify_artifact
from benchmarks.pc_c1_stage1_plan import read_json, write_json
from benchmarks.pc_e1_analysis import estimator_curve, table, work_ratio
from benchmarks.pc_e1_plan import COMPARISONS


def paired(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["part"], row["problem"], row["seed"], row["method"])].append(row)
    return groups


def analyze(rows):
    cases, equal, c20, c, d = [], [], [], [], []
    for (part, problem, seed, method), group in paired(rows).items():
        baseline = {r["rtol"]: r for r in group if r["arm"] == "P"}
        context = dict(part=part, problem=problem, seed=seed, method=method)
        if part in ("A", "B"):
            n = [r for r in group if r["arm"] == "N"]
            curve = estimator_curve(n)
            nfe_curve = estimator_curve([r | {"jvps": r["function_evaluations"]} for r in n])
            for tol in COMPARISONS:
                p = baseline[tol]
                rho, reason, points = work_ratio(p, curve)
                nfe, nfe_reason, _ = work_ratio(p | {"jvps": p["function_evaluations"]}, nfe_curve)
                threshold = (0.90 if tol != "1e-6" else 1.0) if part == "A" else 1.05
                cases.append(context | {
                    "rtol": tol, "rho": rho, "rho_nfe": nfe, "reason": reason, "nfe_reason": nfe_reason,
                    "points": points, "threshold": threshold, "passed": None if rho is None else rho <= threshold,
                })
        for row in group:
            other = baseline.get(row["rtol"])
            if row["arm"] == "P" or other is None:
                continue
            comparison = context | {"rtol": row["rtol"], "arm": row["arm"]}
            for key, name in (("epsilon", "epsilon"), ("jvps", "jvps"),
                              ("function_evaluations", "nfe"), ("attempts", "attempts")):
                denominator, numerator = other.get(key), row.get(key)
                comparison[name] = (
                    numerator / denominator if numerator is not None and denominator
                    and row["complete"] and other["complete"] else None
                )
            equal.append(comparison)
        if part == "C20":
            c20.extend(group)
        elif part in ("C", "D"):
            for row in group:
                if row["arm"] != "N":
                    continue
                failures = row["solver_failures"]
                data = context | {"rtol": row["rtol"], "complete": row["complete"], **failures}
                if part == "C":
                    p = baseline[row["rtol"]]
                    bound = 90 if row["rtol"] == "1e-4" else 100
                    passed = row["complete"] and failures["Budget"] == 0 and 100*row["jvps"] <= bound*p["jvps"]
                    c.append(data | {
                        "jvps": row["jvps"], "jvps_P": p["jvps"], "threshold": bound / 100,
                        "ratio": row["jvps"] / p["jvps"] if p["jvps"] else None, "passed": passed,
                    })
                else:
                    d.append(data | {"passed": row["complete"] and failures["Budget"] == failures["Floor"] == 0})
    a_n = sum(case["passed"] is not None for case in cases if case["part"] == "A")
    control_keys = {(r["problem"], r["method"]) for r in rows if r["part"]=="B"}
    b_n = {
        f"{problem}/{method}": sum(
            row["part"] == "B" and (row["problem"], row["method"]) == (problem, method)
            and row["passed"] is not None for row in cases
        )
        for problem, method in sorted(control_keys)
    }

    def condition(group, covered=True):
        return "fails" if any(r["passed"] is False for r in group) else "holds" if covered else "not assessed"

    conditions = {
        "A": condition([r for r in cases if r["part"] == "A"], a_n >= 10),
        "B": condition([r for r in cases if r["part"] == "B"], all(b_n.values())),
        "C": condition(c), "D": condition(d),
    }
    outcome = ("negative result" if "fails" in conditions.values()
               else "not assessed" if "not assessed" in conditions.values() else "N holds")
    return {
        "cases": cases, "equal_tolerance": equal, "c20": c20, "C": c, "D": d,
        "main_assessed": a_n, "control_assessed": b_n, "conditions": conditions, "outcome": outcome,
    }


def label(row):
    return f"{row['part']}/{row['problem']}/{row['seed']}/{row['method']}"


def markdown(report):
    result = report["verdict"]
    lines = ["# PC-N1 results", "", f"**Outcome** {result['outcome']}.", "",
             *table(("Condition", "Verdict"), result["conditions"].items()), "",
             "## Matched work", "",
             *table(("Cell", "rtol", "ρ", "Limit", "ρ (NFE)", "Reason"), (
                 (label(row), row["rtol"], row["rho"], row["threshold"], row["rho_nfe"], row["reason"])
                 for row in result["cases"]
             )), "", "## Equal tolerance", "",
             *table(("Cell", "rtol", "Arm", "ε/P", "JVPs/P", "NFE/P", "Attempts/P"), (
                 (label(row), row["rtol"], row["arm"], *(row[k] for k in ("epsilon", "jvps", "nfe", "attempts")))
                 for row in result["equal_tolerance"]
             )), "", "## Conditions C and D", "",
             *table(("Cell", "rtol", "Complete", "Floor", "Budget", "Other", "JVP ratio", "Limit", "Pass"), (
                 (label(row), row["rtol"], row["complete"], row["Floor"], row["Budget"], row["Other"],
                  row.get("ratio"), row.get("threshold"), row["passed"]) for row in (*result["C"], *result["D"])
             )), "", "## Every run", "",
             *table(("Cell", "rtol", "Arm", "Finished", "ε", "Max error", "Raw ε", "Raw max", "JVPs", "Residuals",
                     "NFE", "Attempts", "Accepted", "Rejected", "Floor", "Budget", "Other"), (
                 (label(r), r["rtol"], r["arm"], r["complete"], *(r.get(k) for k in (
                     "epsilon", "maximum", "raw_epsilon", "raw_maximum", "jvps", "residual_evaluations",
                     "function_evaluations", "attempts", "accepted", "rejected")),
                  *(r["solver_failures"][k] for k in ("Floor", "Budget", "Other")))
                 for r in report["runs"]
             )), "", "## CN estimate margin after 20", "",
             *table(("Cell", "rtol", "Arm", "Steps", "Largest raw", "Largest BE filter", "Largest step filter", "Min h"), (
                 (label(r), r["rtol"], r["arm"], *(r["margin"][k] for k in (
                     "accepted", "max_unfiltered", "max_backward_euler_filter", "max_method_filter", "min_h")))
                 for r in report["runs"] if "margin" in r
             )), "", "## Control timings", "",
             *table(("Control", "Method", "Arm", "Median (s)", "Min (s)", "Max (s)"), (
                 (r["problem"], r["method"], r["arm"], r["median_seconds"], *r["range_seconds"])
                 for r in report["timings"]
             )), "", "## Saved padded states", "",
             "Part C's P and N states are under [states/](states/). Each run's index records the snapshot and step metadata."]
    return "\n".join(lines)+"\n"


def load_job(root, job, study, digest):
    prefix = f"pc-n1-cell-{job['id']}-a"
    candidates = list(root.glob(f"{prefix}[0-9]*"))
    if not candidates:
        raise ValueError(f"{job['id']}: missing sealed job")
    path = max(candidates, key=lambda x: int(x.name.removeprefix(prefix)))
    verify_artifact(path)
    cell = read_json(path / "cell.json")
    if cell["job"] != job or cell["study_commit"] != study or cell["plan_sha256"] != digest:
        raise ValueError(f"{job['id']}: seal does not match the launch")
    if job["part"] in ("A", "B") and not cell["rhs_identity"]["passed"]:
        raise ValueError(f"{job['id']}: RHS identity gate failed")
    for spec, row in zip(job["runs"], cell["runs"], strict=True):
        if any(row[key] != value for key, value in spec.items()):
            raise ValueError(f"{job['id']}: sealed roster differs from the plan")
    return cell, path


def summarize(plan_path, artifacts, output, study):
    plan = read_json(plan_path)
    digest = sha(plan_path)
    output.mkdir(parents=True, exist_ok=False)
    rows, timings, seals = [], [], {}
    for job in plan["jobs"]:
        cell, path = load_job(artifacts, job, study, digest)
        seals[job["id"]] = sha(path / "SHA256SUMS")
        rows.extend(r | {"problem": job["problem"], "seed": job["seed"]} for r in cell["runs"])
        for method, runs in cell["timing"].items():
            for record_id, timing in runs.items():
                values = [t["seconds"] for t in timing["trials"]]
                if len(values) != 5:
                    raise ValueError(f"{job['id']} {record_id}: expected five timing repeats")
                spec, = (r for r in job["runs"] if r["id"] == record_id)
                timings.append(timing | {
                    "method": method, "arm": spec["arm"], "problem": job["problem"],
                    "median_seconds": median(values), "range_seconds": [min(values), max(values)],
                })
        if (path / "states").exists():
            shutil.copytree(path / "states" / job["id"], output / "states" / job["id"])
    report = {
        "schema": "pc-n1-results-v1", "study_commit": study, "plan_sha256": digest,
        "runner_seconds_projected": plan["runner_seconds"], "runs": rows,
        "timings": timings, "seals": seals, "verdict": analyze(rows),
    }
    write_json(output / "pc_n1.json", report)
    (output / "PC_N1_RESULTS.md").write_text(markdown(report))
    seal_artifact(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("study")
    args = parser.parse_args()
    summarize(args.plan, args.artifacts, args.output, args.study)
