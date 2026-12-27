"""Price PC-M6 using the sealed PC-M5 A1 measurements."""

import argparse
import math
from itertools import product
from pathlib import Path

from benchmarks.pc_c1_stage1_artifact import sha, verify_artifact
from benchmarks.pc_c1_stage1_plan import (
    CONTROL_DT0,
    CONTROL_HORIZONS,
    METHODS,
    TOLERANCES,
    read_json,
    write_json,
)

ROOT = Path(__file__).resolve().parent / "results"
FROZEN = ROOT / "pc_m6" / "plan.json"
PC_M5 = ROOT / "pc_m5" / "a1"
CEILING_SECONDS = 4 * 3600
JOB_SETUP_SECONDS = 60
CI_AND_SUMMARY_SECONDS = 420
ARMS = ("M0", "M1", "MG")
REPEATS = 5


def measured(source, problem, method, tolerance, arm):
    rows = [
        (r["seconds_instrumented"], key, r)
        for key, cell in source["cells"].items()
        if (cell["job"]["problem"], cell["job"]["size"], cell["job"]["method"], cell["job"]["rtol"])
        == (problem, 64, method, tolerance)
        for r in cell["runs"] if r["arm"] == arm and r["newton_tol"] == 1e-8 and r["complete"]
    ]
    _, key, record = max(rows, key=lambda row: (row[0], row[1]))
    return key, record


def price_cell(source, problem, seed, method, tolerance):
    main = problem == "schnakenberg"
    specs = []
    for arm in ARMS:
        priced_as = ("M1" if arm == "MG" else arm) if main else "M0"
        source_cell, record = measured(source, problem, method, tolerance, priced_as)
        seconds = record["seconds_instrumented"]
        timing_seconds = 0
        if not main:
            timing = record["timing"]
            timing_seconds = math.ceil(timing["warmup_seconds"] + REPEATS * timing["median_seconds"])
        specs.append({
            "id": f"{arm}-1e-08", "arm": arm, "newton_tol": 1e-8,
            "nk": "K1" if arm == "M1" else "K0",
            "instrumented_seconds": math.ceil(seconds),
            "timing_seconds": timing_seconds,
            "price_source": f"{source_cell}/{priced_as}",
            "source_jvps": record["jvps"], "source_seconds_per_jvp": seconds / record["jvps"],
        })
    return {
        "id": f"{problem}-64-{seed}-{method}-{tolerance:g}",
        "problem": problem, "size": 64, "seed": seed, "method": method, "rtol": tolerance,
        "horizon": CONTROL_HORIZONS.get(problem, 100), "dt0": CONTROL_DT0.get(problem, 0.01),
        "runs": specs,
    }


def job(name, cells, realization):
    return {
        "id": name, "realization": realization, "cells": cells,
        "runner_seconds": JOB_SETUP_SECONDS + sum(
            r["instrumented_seconds"] + r["timing_seconds"] for c in cells for r in c["runs"]
        ),
    }


def make_plan(source=PC_M5):
    verify_artifact(source)
    raw = source / "pc_m5_a1.json"
    a1 = read_json(raw)
    main = {
        seed: [price_cell(a1, "schnakenberg", seed, method, tol)
               for method, tol in product(METHODS, TOLERANCES)]
        for seed in (45, 46)
    }
    controls = [
        price_cell(a1, problem, 42, method, 1e-4)
        for problem, method in product(CONTROL_HORIZONS, METHODS)
    ]
    jobs = [
        job(f"schnakenberg-{seed}-r{r}", cells, r)
        for seed, cells in main.items()
        for r in (0, 1, 2)
    ]
    jobs.extend(job(c["id"], [c], 0) for c in controls)
    full_seconds = sum(j["runner_seconds"] for j in jobs) + CI_AND_SUMMARY_SECONDS
    trim = full_seconds > CEILING_SECONDS
    if trim:
        jobs = [j for j in jobs if j["realization"] != 2]
    total = sum(j["runner_seconds"] for j in jobs) + CI_AND_SUMMARY_SECONDS
    return {
        "schema": "pc-m6-plan-v1", "source_sha256": sha(raw), "ceiling_runner_seconds": CEILING_SECONDS,
        "full_runner_seconds": full_seconds, "runner_seconds": total, "trim_realization_2": trim,
        "fits_ceiling": total <= CEILING_SECONDS, "jobs": jobs,
        "pricing": {
            "main": "Longest matching instrumented A1 run on seeds 43 and 44. MG priced at M1.",
            "controls": "A1 M0 for all arms, with one measured warm-up and five median trial times per arm.",
            "job_setup_seconds": JOB_SETUP_SECONDS, "ci_and_summary_seconds": CI_AND_SUMMARY_SECONDS,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, make_plan())
