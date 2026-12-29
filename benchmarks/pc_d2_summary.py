"""Score PC-D2 cells from their sealed forecasts and timings."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from statistics import median

from benchmarks.pc_c1_stage1_artifact import seal_artifact, sha, verify_artifact

ARMS = ("F", "M", "L4", "L5", "L6", "L8")


def score(row):
    forecast, truth = row["forecast"]["main"], row["truth"]
    ready = all(row["gates"].values())
    chosen = forecast["selected"]
    fastest = min(ARMS, key=lambda a: truth[a]["median_seconds"])
    fastest_block = min(ARMS[2:], key=lambda a: truth[a]["median_seconds"])
    error = {
        a: forecast["gains"][a] / truth[a]["gain"] - 1
        for a in ARMS if a != "M" and a in forecast["gains"]
    }
    regret = truth[chosen]["median_seconds"] / truth[fastest]["median_seconds"] if chosen else None
    gain = truth[chosen]["gain"] if chosen else None
    q1 = {a: ready and a in error and abs(error[a]) <= .25 for a in ARMS if a != "M"}
    q2 = ready and regret is not None and regret <= 1.10
    q3 = ready and chosen in ARMS[2:] and gain is not None and gain >= 1.20
    same_delta = {a: forecast["gains"][a] / item["gain"] - 1
                  for a,item in row["same_seed"].items() if a in forecast["gains"]}
    return {"assessed": ready, "relative_forecast_error": error, "same_seed_error": same_delta,
            "chosen": chosen, "fastest": fastest, "fastest_block": fastest_block,
            "chosen_over_fastest": regret, "chosen_gain": gain, "Q1": q1,"Q2": q2,"Q3": q3}


def summarize(plan_path, study, archive):
    plan = json.loads(plan_path.read_text())
    digest = sha(plan_path)
    cells = []
    for cell in plan["jobs"]:
        prefix = "pc-d2-cell-" + cell["id"] + "-a"
        found = [p for p in archive.iterdir() if re.fullmatch(re.escape(prefix)+r"[0-9]+",p.name)]
        if not found:
            cells.append({"cell": cell, "missing": True, "assessed": False, "Q1": {}, "Q2": False, "Q3": False})
            continue
        selected = max(found, key=lambda p: int(p.name.removeprefix(prefix)))
        verify_artifact(selected)
        row = json.loads((selected/"cell.json").read_text())
        frozen = selected/"forecast.json"
        if row["cell"] != cell or row["study_commit"] != study or row["plan_sha256"] != digest:
            raise ValueError(f"{selected.name}: wrong cell, study or plan")
        if row["forecast_sha256"] != sha(frozen) or row["forecast"] != json.loads(frozen.read_text()):
            raise ValueError(f"{selected.name}: wrong frozen forecast")
        cells.append(row | score(row) | {"artifact":selected.name})
    limits = {"Q1": (86, 95), "Q2": (17, 19), "Q3": (8, 16)}
    counts = {"Q1": sum(sum(r["Q1"].values()) for r in cells),
              "Q2": sum(r["Q2"] for r in cells),
              "Q3": sum(r["Q3"] for r in cells if r["cell"]["stiff"])}
    conditions = {name: {"passing": counts[name], "required": lower, "total": total,
                         "pass": counts[name] >= lower} for name,(lower,total) in limits.items()}
    blocks = {}
    for size in (64,128):
        group = [r for r in cells if r["assessed"] and r["cell"]["size"]==size]
        blocks[str(size)] = {"fastest_block_counts": dict(Counter(r["fastest_block"] for r in group)),
                             "overall_winner_counts": dict(Counter(r["fastest"] for r in group))}
    return {"schema": "pc-d2/v1", "study_commit": study, "plan_sha256": digest,
            "planned_runner_seconds": plan["runner_seconds"], "trim": plan["trim"], "conditions": conditions,
            "blocks_by_grid": blocks, "cells": cells,
            "validation": json.loads(Path(".github/pc-d2/validation.json").read_text())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("study")
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = summarize(args.plan,args.study,args.artifacts)
    args.output.mkdir()
    (args.output/"pc_d2.json").write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n")
    seal_artifact(args.output)
    print(json.dumps(data["conditions"], indent=2))
    print("Maximum timed compile events:",
          max((max(t["backend_compiles"] for t in a["trials"])
               for r in data["cells"] for a in r.get("truth",{}).values()), default=None))
    print("Median recording seconds:",
          median(r["recording"]["seconds"] for r in data["cells"] if "recording" in r))


if __name__ == "__main__":
    main()
