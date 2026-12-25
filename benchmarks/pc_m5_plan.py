"""Deterministic PC-M5 cell plan, using archived timing and work inputs only."""

import argparse
import math
import random
from itertools import product
from pathlib import Path

from benchmarks.pc_c1_stage1_plan import (
    CONTROL_DT0,
    CONTROL_HORIZONS,
    METHODS,
    STAGE0,
    TOLERANCES,
    cell_key,
    read_budget,
    read_json,
    write_json,
)

CEILING_HOURS = 12
ORDER_SEED = 20261225
EXPLORATORY_WORK = {
    (64, "cn", 1e-4, "M1", 1e-8): 43_471,
    (64, "bdf2", 1e-4, "M1", 1e-8): 37_620,
    (64, "cn", 1e-6, "M1", 1e-8): 109_286,
    (64, "bdf2", 1e-6, "M1", 1e-8): 111_980,
    (64, "bdf2", 1e-4, "P1", 1e-8): 42_895,
    (128, "cn", 1e-4, "M1", 1e-7): 42_286,
    (128, "bdf2", 1e-4, "M1", 1e-7): 34_802,
}


def rate(record):
    return record["seconds"] / record["counts"]["jvps"]


def run(arm, tolerance, seconds_per_jvp, work, rate_source, work_source):
    nk = "K0" if arm in ("F0", "M0") else "K1"
    return dict(id=f"{arm}-{tolerance:g}", arm=arm, nk=nk, newton_tol=tolerance,
                estimate_jvps=work, seconds_per_jvp=seconds_per_jvp,
                rate_source=rate_source, work_source=work_source,
                projected_seconds=work * seconds_per_jvp)


def job(problem, size, seed, method, tolerance, role, reference, runs, rng):
    order = list(runs)
    rng.shuffle(order)
    return dict(id=f"{problem}-{size}-{seed}-{method}-{tolerance:g}", problem=problem,
                size=size, seed=seed, method=method, rtol=tolerance, role=role,
                dt0=CONTROL_DT0.get(problem, 0.01), horizon=CONTROL_HORIZONS.get(problem, 100),
                reference=reference, runs=order,
                projected_seconds=math.fsum(item["projected_seconds"] for item in order))


def candidates(stage):
    budget = read_budget(stage)
    a4 = read_json(stage / "fidelity_spread_a4.json")["cells"]
    rng = random.Random(ORDER_SEED)
    result = []
    for (size, seed), method, tolerance in product(
        ((64, 43), (64, 44), (128, 43), (128, 42)), METHODS, TOLERANCES
    ):
        role = "accuracy" if (size, seed) == (128, 42) else "confirmatory"
        reference = f"ladder-{size}-{seed}" if size == 64 or role == "accuracy" else None
        if size == 64:
            rate_key = cell_key(size, seed, method, tolerance, "K0")
            work_key = cell_key(size, 42, method, tolerance, "K0")
            baseline_work = a4[work_key]["records"]["K1-port"]["counts"]["jvps"]
            baseline_source = f"Stage 0 A4 {work_key}/K1-port"
            arms = tuple(product(("F1", "M0", "M1", "P1"), (1e-8,)))
        else:
            rate_key = cell_key(size, 42, method, tolerance, "K1")
            baseline_work = budget[rate_key]["counts"]["jvps"]
            baseline_source = f"Stage 0 wave 2 {rate_key}"
            arms = tuple(product(("F1", "M1"), (1e-8, 1e-7) if role == "confirmatory" else (1e-7,)))
        runs = []
        for arm, newton in arms:
            key = size, method, tolerance, arm, newton
            work = EXPLORATORY_WORK.get(key, baseline_work)
            source = "PC-M5 protocol §1 exploratory count" if key in EXPLORATORY_WORK else baseline_source
            runs.append(run(arm, newton, rate(budget[rate_key]), work, f"Stage 0 wave 2 {rate_key}", source))
        result.append(job("schnakenberg", size, seed, method, tolerance, role, reference, runs, rng))
    for problem, method, tolerance in product(CONTROL_HORIZONS, METHODS, TOLERANCES):
        key = cell_key(64, 42, method, tolerance, "K0")
        observed = budget[key]
        runs = [
            run(arm, 1e-8, rate(observed), 2 * observed["counts"]["jvps"], f"Stage 0 wave 2 {key}",
                f"Stage 1 control proxy, twice Stage 0 {key}")
            for arm in ("F0", "M0")
        ]
        result.append(job(problem, 64, 42, method, tolerance, "control", None, runs, rng))
    return result


def remove_p1(jobs):
    trimmed = []
    for item in jobs:
        runs = [run for run in item["runs"] if run["arm"] != "P1"]
        trimmed.append(item | {"runs": runs, "projected_seconds": math.fsum(run["projected_seconds"] for run in runs)})
    return trimmed


def make_plan(stage=STAGE0):
    jobs = candidates(stage)
    no_tight128 = [item for item in jobs if item["size"] != 128 or item["rtol"] != 1e-6]
    scenarios = (
        ([], jobs),
        (["128² rtol 1e-6"], no_tight128),
        (["128² rtol 1e-6", "P1"], remove_p1(no_tight128)),
    )
    projections = []
    for removed, jobs in scenarios:
        hours = math.fsum(item["projected_seconds"] for item in jobs) / 3600
        projections.append(dict(removed=removed, jobs=len(jobs), runner_hours=hours))
        if hours <= CEILING_HOURS:
            break
    return dict(schema="pc-m5-plan-v1", order_seed=ORDER_SEED, ceiling_runner_hours=CEILING_HOURS,
                fits_ceiling=hours <= CEILING_HOURS, projections=projections, jobs=jobs,
                runner_hours=hours, study_commit="f5f9cee01f625433d291978341772950003451da")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, make_plan())


if __name__ == "__main__":
    main()
