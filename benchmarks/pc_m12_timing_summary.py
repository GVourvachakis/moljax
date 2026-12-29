"""Combine sealed A1 timings with the original counts and apply V3 and V4."""

import argparse
import json
import re
from pathlib import Path

from benchmarks.pc_c1_stage1_artifact import seal_artifact, sha, verify_artifact

COUNTS = ("attempts", "accepted")


def assess(row, original):
    cell, arms = row["cell"], row["arms"]
    gates = {}
    for arm, body in arms.items():
        anchor = original["arms"][arm]["counted"] if original else body["counted"]
        trials = body["trials"]
        first = trials[0]
        gates[arm] = {
            "no_compiles": all(t["backend_compiles"] == 0 for t in trials),
            "complete": len(trials) == cell["repeats"] and all(t["complete"] for t in trials),
            "stable_counts": all(all(t[k] == first[k] for k in COUNTS) for t in trials),
            "matches_reference_counts": all(100 * abs(first[k] - anchor[k]) <= anchor[k] for k in COUNTS),
        }
    valid = all(all(g.values()) for g in gates.values())

    def ratio(a, b):
        return arms[a]["median_seconds"] / arms[b]["median_seconds"]

    out = {"gate": valid, "gates": gates, "conditions": {}}
    if cell["part"] == "D":
        work = original["ratios"]["F150s_over_D0_jvps"]
        equal_steps = all(arms["F150s"]["trials"][0][k] == arms["D0"]["trials"][0][k] for k in COUNTS)
        time = ratio("F150s", "D0")
        out |= {"F150s_over_D0_time": time, "F150s_over_D0_jvps": work,
                "same_attempts_and_acceptances": equal_steps,
                "conditions": {"V4": valid and equal_steps and work <= 1.01 and time <= 1.05}}
    elif cell["part"] == "E":
        out["M150_over_M50_jvps"] = arms["M150"]["counted"]["jvps"] / arms["M50"]["counted"]["jvps"]
    else:
        plain = min(ratio("M50", "F150"), ratio("M150", "F150"))
        staged = ratio("M150s", "F150s")
        out |= {"best_plain_time_ratio": plain, "staged_time_ratio": staged,
                "conditions": {"V3": valid and plain <= 0.70 and staged <= 0.70}}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("study")
    parser.add_argument("original", type=Path)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    assert sha(args.original) == plan["original_sha256"]
    original = json.loads(args.original.read_text())
    previous = {r["cell"]["id"]: r for r in original["cells"]}
    digest = sha(args.plan)
    result = []
    for cell in plan["jobs"]:
        prefix = "pc-m12-timing-cell-" + cell["id"] + "-a"
        candidates = [p for p in args.artifacts.iterdir()
                      if re.fullmatch(re.escape(prefix) + r"[0-9]+", p.name)]
        if not candidates:
            result.append({"cell": cell, "missing": True, "gate": False, "conditions": {}})
            continue
        selected = max(candidates, key=lambda p: int(p.name.removeprefix(prefix)))
        verify_artifact(selected)
        row = json.loads((selected / "cell.json").read_text())
        assert row["cell"] == cell and set(row["arms"]) == set(cell["arms"])
        assert row["study_commit"] == args.study and row["plan_sha256"] == digest
        result.append(row | assess(row, previous.get(cell["id"])) | {"artifact": selected.name})
    conditions = {}
    for key, threshold in (("V3", 20), ("V4", 6)):
        group = [r for r in result if r["cell"]["part"] != "E" and
                 (r["cell"]["part"] == "D") == (key == "V4")]
        passed = sum(r["conditions"].get(key, False) for r in group)
        conditions[key] = {"pass": passed >= threshold, "passing": passed,
                           "required": threshold, "total": len(group)}
    checks = args.artifacts / "pc-m12-timing-gate"
    verify_artifact(checks)
    data = {"schema": "pc-m12-a1/v1", "study_commit": args.study, "plan_sha256": digest,
            "original_sha256": plan["original_sha256"], "planned_runner_seconds": plan["runner_seconds"],
            "checks": json.loads((checks / "checks.json").read_text()),
            "default_programs": json.loads((checks / "lowering.json").read_text()),
            "conditions": conditions, "cells": result}
    args.output.mkdir()
    (args.output / "pc_m12_a1.json").write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    seal_artifact(args.output)
    print(json.dumps(conditions))


if __name__ == "__main__":
    main()
