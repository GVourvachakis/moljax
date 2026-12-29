"""Score PC-D1 and retain the populations and denominators behind each decision."""

import argparse
import json
import re
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import median

import numpy as np
from scipy.stats import spearmanr

from benchmarks.pc_c1_stage1_artifact import seal_artifact, sha, verify_artifact

ARMS = ("FFT", "mean-field")
REQUIRED = {"Q4": 13, "Q5": 14, "Q6": 14}


def ratio(top, bottom):
    return top / bottom if bottom else None


def failures(run):
    return ratio(run["solver_failures"], run["attempts"]) if run else None


def spectrum(systems):
    def split(row):
        return row["FFT"], row["mean-field"]

    outside, inside, separation = [], [], []
    for system in systems:
        f, m = split(system)
        (outside if f["nu"] > 0 else inside).append(f["iterations"])
        if f["iterations"] > 50 and m["iterations"] <= 50:
            separation.append(np.sign(f["nu"]) != np.sign(m["nu"]))
    correlation = {}
    factors = {"negative_nu": [-s["FFT"]["nu"] for s in systems],
               "sigma": [s["sigma"] for s in systems]}
    k = [s["FFT"]["iterations"] for s in systems]
    for name, x in factors.items():
        rank = spearmanr(x, k).statistic if len(set(x)) > 1 and len(set(k)) > 1 else None
        correlation[name] = float(rank) if rank is not None and isfinite(rank) else None

    residuals, products = {}, {}
    for arm in ARMS:
        observations = [r[arm] for r in systems]
        values = [r["residual_after_50"] for r in observations]
        residuals[arm] = {"min": min(values), "median": median(values), "max": max(values)} if values else None
        products[arm] = {key: sum(r[key] for r in observations)
                         for key in ("nu_products_A", "nu_products_AT", "trial_products_A")}
    n_over = sum(k > 50 for k in inside)
    n_separated = int(sum(separation))
    return {"systems": len(systems),
            "Q1": {"eligible": len(outside), "passing": sum(k <= 50 for k in outside),
                   "largest_k": max(outside, default=None), "pass": bool(outside) and max(outside) <= 50},
            "Q2": {"eligible": len(inside), "passing": n_over, "fraction": ratio(n_over, len(inside)),
                   "pass": bool(inside) and n_over * 5 >= len(inside) * 4},
            "Q3": {"eligible": len(separation), "passing": n_separated,
                   "fraction": ratio(n_separated, len(separation)),
                   "pass": bool(separation) and n_separated * 2 >= len(separation)},
            "spearman": correlation, "residual_after_50": residuals, "products": products}


def score(row, cap):
    counts, early, systems = row["counts"], row["early"], row["systems"]
    valid = row["recording_matches"] and bool(systems) and all(
        counts[a] and (counts[a]["complete"] or (a == "F50" and counts[a]["attempts"] == cap))
        for a in ("F150", "M150", "F50", "M50", "FB")) and early is not None
    predicted = ratio(sum(r["FFT"]["iterations"] for r in systems),
                      sum(r["mean-field"]["iterations"] for r in systems))
    observed = ratio(counts["F150"]["krylov"], counts["M150"]["krylov"])
    error = predicted / observed - 1 if predicted is not None and observed else None
    f50, fb, m50 = (failures(counts[a]) for a in ("F50", "FB", "M50"))
    danger = f50 > .01 if f50 is not None else None
    guess = early["K"] > 50 if early else None
    nu_guess = any(s["FFT_nu"] <= 0 for s in early["systems"]) if early else None
    sigma_guess = any(s["sigma"] > 100 for s in early["systems"]) if early else None
    km = max((r["mean-field"]["iterations"] for r in systems), default=None)
    return {
        "complete": valid, "conditions": {"Q4": valid and error is not None and abs(error) <= .25,
                                         "Q5": valid and guess == danger,
                                         "Q6": valid and fb is not None and fb <= .01},
        "Q4": {"predicted": predicted, "observed": observed, "relative_error": error},
        "Q5": {"F50_loses_more_than_1pct": danger, "K_over_50": guess,
               "nu_nonpositive": nu_guess, "sigma_over_100": sigma_guess},
        "failure_fractions": {"F50": f50, "FB": fb, "M50": m50},
        "max_k_M": km,
        "M50_rare_failures_despite_k": bool(km and km > 50 and m50 is not None and m50 <= .01),
    }


def summarize(plan_path, study, artifacts):
    plan = json.loads(plan_path.read_text())
    digest = sha(plan_path)
    rows, by_problem = [], defaultdict(list)
    for cell in plan["jobs"]:
        prefix = "pc-d1-cell-" + cell["id"] + "-a"
        candidates = [p for p in artifacts.iterdir()
                      if re.fullmatch(re.escape(prefix) + r"[0-9]+", p.name)]
        if not candidates:
            rows.append({"cell": cell, "missing": True, "conditions": {}})
            continue
        selected = max(candidates, key=lambda p: int(p.name.removeprefix(prefix)))
        verify_artifact(selected)
        row = json.loads((selected / "cell.json").read_text())
        assert row["cell"] == cell and row["plan_sha256"] == digest and row["study_commit"] == study
        by_problem[cell["problem"]].extend(row["systems"])
        rows.append(row | score(row, plan["F50_attempt_cap"]) | {"artifact": selected.name})
    pooled = spectrum([s for group in by_problem.values() for s in group])
    conditions = {name: pooled[name] for name in ("Q1", "Q2", "Q3")}
    for name, required in REQUIRED.items():
        nonpass = [row["cell"]["id"] for row in rows if not row["conditions"].get(name, False)]
        count = len(rows) - len(nonpass)
        conditions[name] = {"passing": count, "required": required, "total": len(rows),
                            "pass": count >= required, "not_passing": nonpass}
    return {"schema": "pc-d1/v1", "study_commit": study, "plan_sha256": digest,
            "planned_runner_seconds": plan["runner_seconds"], "F50_attempt_cap": plan["F50_attempt_cap"],
            "checks": json.loads(Path(".github/pc-d1/validation.json").read_text()),
            "conditions": conditions, "pooled": pooled,
            "by_problem": {k: spectrum(v) for k, v in by_problem.items()}, "cells": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("study")
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = summarize(args.plan, args.study, args.artifacts)
    args.output.mkdir()
    (args.output / "pc_d1.json").write_text(json.dumps(data, indent=2, allow_nan=False, sort_keys=True) + "\n")
    seal_artifact(args.output)
    print(json.dumps(data["conditions"]))


if __name__ == "__main__":
    main()
