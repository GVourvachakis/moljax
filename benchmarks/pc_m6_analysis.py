"""Verify the sealed PC-M6 jobs and apply the three registered conditions."""

import argparse
from collections import defaultdict
from pathlib import Path

from benchmarks.pc_c1_stage1_artifact import seal_artifact, sha, verify_artifact
from benchmarks.pc_c1_stage1_plan import read_json, write_json
from benchmarks.pc_e1_analysis import table as render_table


def ratio(mg, reference):
    return mg / reference if reference else None


def comparison(arm, reference):
    return {
        "mg_jvps": arm, "reference_jvps": reference, "ratio": ratio(arm, reference),
        "passed": 100 * arm <= 105 * reference,
    }


def verdict(records):
    failures, work, controls = [], [], []
    main = defaultdict(list)
    for record in records:
        mg = record["arms"]["MG"]
        failures.append({
            "cell": record["cell"], "realization": record["realization"],
            "completed": mg["complete"], "Budget": mg["solver_failures"]["Budget"],
            "passed": mg["complete"] and mg["solver_failures"]["Budget"] == 0,
        })
        if record["problem"] == "schnakenberg":
            main[record["cell"]].append(record)
        else:
            controls.append({"cell": record["cell"], **comparison(mg["jvps"], record["arms"]["M0"]["jvps"])})

    for cell, group in sorted(main.items()):
        disqualified = [
            {"realization": r["realization"], "complete": m1["complete"],
             "Budget": m1["solver_failures"]["Budget"]}
            for r in group if not (m1 := r["arms"]["M1"])["complete"] or m1["solver_failures"]["Budget"]
        ]
        counts = comparison(
            max(r["arms"]["MG"]["jvps"] for r in group),
            max(r["arms"]["M1"]["jvps"] for r in group),
        )
        if disqualified:
            counts.update(passed=None, ratio=None)
        work.append({"cell": cell, **counts, "excluded_m1_realizations": disqualified})

    unassessed = sum(row["passed"] is None for row in work)
    work_verdict = (
        "not assessed" if unassessed > 2
        else "fails" if any(row["passed"] is False for row in work)
        else "holds"
    )
    values = {
        "failures": "holds" if all(row["passed"] for row in failures) else "fails",
        "work": work_verdict,
        "controls": "holds" if all(row["passed"] for row in controls) else "fails",
    }
    outcome = (
        "negative result" if "fails" in values.values()
        else "not assessed" if work_verdict == "not assessed" else "MG replaces the choice of restart"
    )
    return {
        "outcome": outcome, "failures": {"result": values["failures"], "runs": failures},
        "work": {"result": values["work"], "threshold": 1.05, "unassessed": unassessed, "cells": work},
        "controls": {"result": values["controls"], "threshold": 1.05, "cells": controls},
    }


def sealed_job(artifacts, job, study, digest, expected=None):
    prefix = f"pc-m6-job-{job['id']}-a"
    directories = list(artifacts.glob(f"{prefix}[0-9]*"))
    if not directories:
        raise ValueError(f"{job['id']}: missing sealed job")
    directory = max(directories, key=lambda p: int(p.name.removeprefix(prefix)))
    verify_artifact(directory)
    sealed = read_json(directory / "job.json")
    if (sealed["job"] != job or sealed["study_commit"] != study or sealed["plan_sha256"] != digest
            or (expected is not None and sealed["program_hashes"] != expected)):
        raise ValueError(f"{job['id']}: seal does not match the launch")
    if len(sealed["records"]) != len(job["cells"]):
        raise ValueError(f"{job['id']}: sealed record count differs from the plan")
    records = []
    for record, cell in zip(sealed["records"], job["cells"], strict=True):
        if (record["cell"], record["problem"], record["realization"]) != (
            cell["id"], cell["problem"], job["realization"],
        ):
            raise ValueError(f"{job['id']}: sealed record differs from its cell")
        arms = {r["arm"]: r for r in record["runs"]}
        hashes = {arm: row["program_sha256"] for arm, row in arms.items()}
        if len(arms) != len(record["runs"]) or list(arms) != [r["arm"] for r in cell["runs"]]:
            raise ValueError(f"{record['cell']}: sealed arms differ from the plan")
        if hashes != sealed["program_hashes"][record["cell"]]:
            raise ValueError(f"{record['cell']}: program hashes differ")
        records.append({
            key: value for key, value in record.items() if key != "runs"
        } | {"arms": arms})
    return records, sha(directory / "SHA256SUMS")


def control_times(records):
    output = []
    for record in records:
        if record["problem"] == "schnakenberg":
            continue
        arms = record["arms"]
        baseline = arms["M0"]["timing"]["median_seconds"]
        rows = {}
        for arm, row in arms.items():
            timing = row["timing"]
            times = [trial["seconds"] for trial in timing["trials"]]
            rows[arm] = {
                "median_seconds": timing["median_seconds"], "range_seconds": [min(times), max(times)],
                "ratio_to_m0": ratio(timing["median_seconds"], baseline),
                "matches_counted_counts": timing["matches_counted_counts"], "complete": timing["complete"],
            }
        output.append({
            "cell": record["cell"], "arms": rows,
            "mg_matches_m0_state": arms["MG"]["endpoint_sha256"] == arms["M0"]["endpoint_sha256"],
        })
    return output


def markdown(report):
    result = report["verdict"]
    lines = [
        "# PC-M6 growing basis results", "",
        f"**Outcome** {result['outcome']}.", "",
        *render_table(("Condition", "Verdict"), (
            (condition, result[key]["result"]) for condition, key in (
                ("Every MG run completes with zero Budget failures", "failures"),
                ("MG maximum JVPs ≤ 1.05 times M1", "work"),
                ("MG control JVPs ≤ 1.05 times M0", "controls"),
            )
        )), "", "## JVP conditions", "",
        *render_table(("Condition", "Cell", "MG JVPs", "Reference JVPs", "Ratio", "Pass"), (
            (name, row["cell"], row["mg_jvps"], row["reference_jvps"], row["ratio"], row["passed"])
            for name in ("work", "controls") for row in result[name]["cells"]
        )), "", "## Every run", "",
        *render_table(("Cell", "Realization", "Arm", "Complete", "Attempts", "Accepted", "Rejected",
                       "JVPs", "Floor", "Budget", "Other", "Cycles", "Grown cycles", "Growth share"), (
            (record["cell"], record["realization"], arm, row["complete"], row["attempts"],
             row["accepted"], row["rejected"], row["jvps"],
             *(row["solver_failures"][key] for key in ("Floor", "Budget", "Other")),
             row["gmres_cycles"], row["grown_cycles"] if arm == "MG" else None,
             row["growth_share"] if arm == "MG" else None)
            for record in report["records"] for arm, row in record["arms"].items()
        )), "", "## Controls without callbacks", "",
        *render_table(("Cell", "Arm", "Median (s)", "Min (s)", "Max (s)", "Ratio to M0",
                       "Matches counted runs", "MG state equals M0"), (
            (row["cell"], arm, t["median_seconds"], *t["range_seconds"], t["ratio_to_m0"],
             t["matches_counted_counts"], row["mg_matches_m0_state"] if arm == "MG" else None)
            for row in report["control_times"] for arm, t in row["arms"].items()
        )),
    ]
    return "\n".join(lines) + "\n"


def summarize(plan_path, artifacts, output, study, expected=None):
    plan = read_json(plan_path)
    digest = sha(plan_path)
    records, seals = [], {}
    for job in plan["jobs"]:
        checks = expected[job["id"]] if expected is not None else None
        rows, seals[job["id"]] = sealed_job(artifacts, job, study, digest, checks)
        records.extend(rows)
    report = {
        "schema": "pc-m6-results-v1", "study_commit": study, "plan_sha256": digest,
        "projected_runner_seconds": plan["runner_seconds"], "records": records, "seals": seals,
        "verdict": verdict(records), "control_times": control_times(records),
    }
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "pc_m6.json", report)
    (output / "PC_M6_RESULTS.md").write_text(markdown(report))
    seal_artifact(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("study")
    parser.add_argument("programs", type=Path)
    args = parser.parse_args()
    expected = {row["id"]: row["expected"] for row in read_json(args.programs)["include"]}
    summarize(args.plan, args.artifacts, args.output, args.study, expected)
