"""Price and freeze the PC-E1 roster from sealed PC-M5 and Stage 1 results."""

import argparse
import math
from pathlib import Path

from benchmarks.pc_c1_stage1_artifact import sha
from benchmarks.pc_c1_stage1_plan import CONTROL_HORIZONS, METHODS, read_json, write_json

ROOT = Path(__file__).resolve().parent / "results" / "pc_e1"
PRICING = ROOT / "pricing.json"
CEILING_SECONDS = 6 * 3600
COMPARISONS = ("1e-4", "1e-5", "1e-6")
MAIN_TOLERANCES = ("1e-3", "3e-4", "1e-4", "3e-5", "1e-5", "3e-6", "1e-6")


def price_run(prices, problem, method, arm, rtol):
    if problem == "schnakenberg":
        rows = [r for r in prices["main"] if r["method"] == method and r["arm"] == arm]
        low, high = [
            max(r["jvps"] * r["seconds_per_jvp"] for r in rows if r["rtol"] == tol)
            for tol in (1e-4, 1e-6)
        ]
    else:
        fft, = (r for r in prices["fft"] if (r["problem"], r["method"]) == (problem, method))
        rows = [r for r in prices["controls"] if (r["problem"], r["method"]) == (problem, method)]
        coarse, fine = (next(r for r in rows if r["rtol"] == tol) for tol in (1e-4, 1e-6))
        if arm == "B":
            low, high = max(coarse["secondsB"], fft["b"]["seconds"]), fine["secondsB"]
        else:
            low = fft["e"]["seconds"]
            high = low * fine["jvpsB"] / coarse["jvpsB"]
    # Transfer the measured growth rate in work across tolerances. Charge setup
    # and additional snapshot callbacks separately.
    weight = math.log10(1e-4 / float(rtol)) / 2
    return math.ceil(low * (high / low) ** weight + prices["per_run_allowance_seconds"])


def price_reference(prices, problem):
    if problem == "schnakenberg":
        modeled = 1.5 * max(prices["graded_reference_seconds"].values())
    else:
        modeled = math.fsum(prices["control_reference_seconds"][problem].values())
    return math.ceil(modeled)


def make_job(prices, problem, seed, main_tolerances):
    main = problem == "schnakenberg"
    tolerances = main_tolerances if main else COMPARISONS
    baseline, estimator = ("M1", "X1") if main else ("B", "E")
    extra = ("3e-7",) if main else ("3e-4", "3e-7")
    runs = []
    for method in METHODS:
        for arm, arm_tolerances in ((baseline, tolerances), (estimator, (*tolerances, *extra))):
            for rtol in arm_tolerances:
                realizations = (0, 1, 2) if main and seed == 45 and rtol == "1e-4" else (0,)
                for realization in realizations:
                    runs.append({
                        "id": f"{method}-{arm}-{rtol}-r{realization}",
                        "method": method, "arm": arm, "rtol": rtol, "realization": realization,
                        "runner_seconds": price_run(prices, problem, method, arm, rtol),
                    })
    reference_seconds = price_reference(prices, problem)
    overhead = prices["per_job_allowance_seconds"]
    return {
        "id": f"{problem}-{seed}", "problem": problem, "seed": seed, "size": 64,
        "horizon": 2 if main else int(CONTROL_HORIZONS[problem]),
        "baseline_arm": baseline, "estimator_arm": estimator, "runs": runs,
        "reference_seconds": reference_seconds, "overhead_seconds": overhead,
        "runner_seconds": sum(run["runner_seconds"] for run in runs) + reference_seconds + overhead,
    }


def make_plan(pricing=PRICING):
    prices = read_json(pricing)
    seeds, tolerances = (45, 46, 47, 48), MAIN_TOLERANCES
    trims = []
    for trim in (None, "drop rtol 3e-6 and 3e-5", "drop seed 48"):
        if trim:
            trims.append(trim)
            if len(trims) == 1:
                tolerances = tuple(x for x in tolerances if x not in ("3e-6", "3e-5"))
            else:
                seeds = seeds[:-1]
        jobs = [make_job(prices, "schnakenberg", seed, tolerances) for seed in seeds]
        jobs.extend(make_job(prices, problem, 42, tolerances) for problem in CONTROL_HORIZONS)
        total = sum(job["runner_seconds"] for job in jobs) + prices["fan_in_allowance_seconds"]
        if total <= CEILING_SECONDS:
            break
    return {
        "schema": "pc-e1-plan-v1", "pricing_sha256": sha(pricing), "jobs": jobs,
        "trims": trims, "ceiling_runner_seconds": CEILING_SECONDS, "runner_seconds": total,
        "fan_in_allowance_seconds": prices["fan_in_allowance_seconds"],
        "fits_ceiling": total <= CEILING_SECONDS,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, make_plan())
