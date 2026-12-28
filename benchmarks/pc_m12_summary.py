"""Verify the sealed PC-M12 records and apply the registered conditions."""

import argparse
import json
import re
from pathlib import Path

from benchmarks.pc_c1_stage1_artifact import seal_artifact, sha, verify_artifact

LIMITS = {"V1": 22, "V2": 20, "V3": 20, "V4": 6}


def ratio(top, bottom):
    return top / bottom if top is not None and bottom else None


def assess(row):
    cell, arms = row["cell"], row["arms"]
    complete = all(
        arm["counted"]["complete"] and len(arm["trials"]) == cell["repeats"]
        and all(trial["complete"] for trial in arm["trials"])
        for arm in arms.values()
    )

    def compare(numerator, denominator, quantity):
        if quantity == "time":
            return ratio(arms[numerator]["median_seconds"], arms[denominator]["median_seconds"])
        return ratio(arms[numerator]["counted"]["jvps"], arms[denominator]["counted"]["jvps"])

    if cell["part"] == "D":
        staged, default = (arms[key]["counted"] for key in ("F150s", "D0"))
        counts_equal = all(staged[key] == default[key] for key in ("attempts", "accepted"))
        work = compare("F150s", "D0", "work")
        time = compare("F150s", "D0", "time")
        return {
            "complete": complete,
            "ratios": {"F150s_over_D0_jvps": work, "F150s_over_D0_time": time},
            "attempts_and_accepted_equal": counts_equal,
            "conditions": {"V4": complete and counts_equal and work is not None and work <= 1.01
                           and time is not None and time <= 1.05},
        }
    failure = arms["F150"]["counted"]
    failure_fraction = ratio(failure["solver_failures"], failure["attempts"])
    comparisons = {
        f"{top}_over_{bottom}_{label}": compare(top, bottom, kind)
        for top, bottom in (("M50", "F150"), ("M150", "F150"), ("M150s", "F150s"),
                            ("M150", "M50"), ("F150s", "F150"))
        for label, kind in (("jvps", "work"), ("time", "time"))
    }
    plain_work = [comparisons[f"{arm}_over_F150_jvps"] for arm in ("M50", "M150")]
    plain_time = [comparisons[f"{arm}_over_F150_time"] for arm in ("M50", "M150")]
    staged_time = comparisons["M150s_over_F150s_time"]
    return {
        "complete": complete, "ratios": comparisons, "F150_solver_failure_fraction": failure_fraction,
        "conditions": {
            "V1": complete and failure_fraction is not None and failure_fraction <= 0.01,
            "V2": complete and all(x is not None for x in plain_work) and min(plain_work) <= 0.80,
            "V3": complete and all(x is not None for x in plain_time) and min(plain_time) <= 0.70
            and staged_time is not None and staged_time <= 0.70,
        },
    }


def summarize(plan_path, study, artifacts):
    plan = json.loads(plan_path.read_text())
    digest = sha(plan_path)
    defaults = artifacts / "pc-m12-defaults"
    verify_artifact(defaults)
    lowering = json.loads((defaults / "lowering.json").read_text())
    if not lowering["equal"]:
        raise ValueError("the default programs changed")
    result = []
    for cell in plan["jobs"]:
        prefix = "pc-m12-cell-" + cell["id"] + "-a"
        candidates = [p for p in artifacts.iterdir() if re.fullmatch(re.escape(prefix) + r"[0-9]+", p.name)]
        if not candidates:
            result.append({"cell": cell, "missing": True})
            continue
        selected = max(candidates, key=lambda p: int(p.name.removeprefix(prefix)))
        verify_artifact(selected)
        row = json.loads((selected / "cell.json").read_text())
        if row["cell"] != cell or set(row["arms"]) != set(cell["arms"]):
            raise ValueError(f"{selected.name}: wrong cell or arms")
        if row["study_commit"] != study or row["plan_sha256"] != digest:
            raise ValueError(f"{selected.name}: wrong plan or study commit")
        result.append(row | assess(row) | {"artifact": selected.name})
    conditions = {}
    for key, limit in LIMITS.items():
        applicable = [row for row in result if (row["cell"]["part"] == "D") == (key == "V4")]
        passed = sum(row.get("conditions", {}).get(key, False) for row in applicable)
        conditions[key] = {"pass": passed >= limit, "passing": passed, "required": limit,
                           "total": len(applicable), "not_passing": [
                               row["cell"]["id"] for row in applicable
                               if not row.get("conditions", {}).get(key, False)]}
    return {
        "schema": "pc-m12-results/v1", "study_commit": study, "plan_sha256": digest,
        "planned_runner_seconds": plan["runner_seconds"], "trim": plan["trim"], "cells": result,
        "conditions": conditions, "default_programs": lowering,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("study")
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = summarize(args.plan, args.study, args.artifacts)
    args.output.mkdir()
    (args.output / "pc_m12.json").write_text(json.dumps(data, indent=2, allow_nan=False, sort_keys=True) + "\n")
    seal_artifact(args.output)
    print(json.dumps(data["conditions"], indent=2))


if __name__ == "__main__":
    main()
