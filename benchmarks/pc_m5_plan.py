"""Deterministic PC-M5 cell plan, using archived timing and work inputs only."""

import argparse
import math
import random
from itertools import product
from pathlib import Path

from benchmarks.pc_c1_stage1_artifact import sha
from benchmarks.pc_c1_stage1_plan import (
    CONTROL_DT0,
    CONTROL_HORIZONS,
    METHODS,
    STAGE0,
    TOLERANCES,
    cell_key,
    read_budget,
    read_json,
    reference_plan,
    write_json,
)

CEILING_HOURS = 12
A2_CEILING_HOURS = 4
FROZEN_A1 = Path("benchmarks/results/pc_m5/plan_a1.json")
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
REHEARSAL_WORK = {
    ("bdf2", 1e-4): {"M0": 45_080, "M1": 36_510, "P1": 42_048, "X0": 16_860, "X1": 15_340},
    ("cn", 1e-4): {"M0": 376_238, "M1": 42_380, "P1": 59_968, "X0": 32_678, "X1": 21_412},
    ("bdf2", 1e-6): {"M1": 110_671, "P1": 116_212, "X1": 51_638},
    ("cn", 1e-6): {"M0": 635_634, "M1": 107_894, "X1": 50_146},
}
# The twelve complete periodic 64² D1 rows of PC-M2 trajectories.csv at 456fc1b.
CONTROL_PRICES = {
    ("gray-scott", "bdf2", 1e-4): 12.633151713999993,
    ("gray-scott", "bdf2", 1e-6): 30.71575946300004,
    ("gray-scott", "cn", 1e-4): 14.636219291000003,
    ("gray-scott", "cn", 1e-6): 28.14972277199996,
    ("hopf", "bdf2", 1e-4): 54.976160772,
    ("hopf", "bdf2", 1e-6): 358.057869027,
    ("hopf", "cn", 1e-4): 37.31633165100001,
    ("hopf", "cn", 1e-6): 275.030403601,
    ("turing", "bdf2", 1e-4): 8.385587798999978,
    ("turing", "bdf2", 1e-6): 17.169061131000007,
    ("turing", "cn", 1e-4): 11.614860405000002,
    ("turing", "cn", 1e-6): 16.262513108000007,
}
# The verified pilot reference_r2.json reports this timing for seed 43.
PILOT_L8_SECONDS = 334.289662187


def rate(record):
    return record["seconds"] / record["counts"]["jvps"]


def run(arm, tolerance, seconds_per_jvp, work, rate_source, work_source):
    nk = "K0" if arm in ("F0", "M0", "X0") else "K1"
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


def candidates(stage, *, a1=False):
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
        if a1:
            arms += (("X0", 1e-8), ("X1", 1e-8)) if size == 64 else (("X0", 1e-7), ("X1", 1e-7))
        runs = []
        for arm, newton in arms:
            key = size, method, tolerance, arm, newton
            work = EXPLORATORY_WORK.get(key, baseline_work)
            source = "PC-M5 protocol §1 exploratory count" if key in EXPLORATORY_WORK else baseline_source
            if a1 and arm != "F1":
                counts = REHEARSAL_WORK[method, tolerance] if size == 64 else {}
                if arm in counts:
                    work, source = counts[arm], "PC-M5 A1 §1 rehearsal"
                elif arm in ("X0", "X1"):
                    fallback = size, method, tolerance, "M1", newton
                    work = counts.get("M1", EXPLORATORY_WORK.get(fallback, baseline_work))
                    source = f"M1 price at the same tolerance ({work} JVPs)"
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
        if a1:
            old_system = problem.replace("-", "_")
            source = f"PC-M2 456fc1b {old_system}_64_periodic_{method}_{tolerance:g}_D1"
            seconds = CONTROL_PRICES[problem, method, tolerance]
            runs = [
                dict(id=f"{arm}-1e-08", arm=arm, nk="K0", newton_tol=1e-8, rate_source=source,
                     passes=5, projected_seconds=5 * seconds)
                for arm in ("F0", "M0", "X0")
            ]
        result.append(job(problem, 64, 42, method, tolerance, "control", None, runs, rng))
    return result


def remove_p1(jobs):
    trimmed = []
    for item in jobs:
        runs = [run for run in item["runs"] if run["arm"] != "P1"]
        trimmed.append(item | {"runs": runs, "projected_seconds": math.fsum(run["projected_seconds"] for run in runs)})
    return trimmed


def make_plan(stage=STAGE0, *, a1=False, own_ladder=False):
    if own_ladder and not a1:
        raise ValueError("The replacement seed-43 ladder is only used under A1")
    jobs = candidates(stage, a1=a1)
    references = []
    if own_ladder:
        seed43 = next(row for row in reference_plan("1b", stage) if row["id"] == "ladder-64-43")
        seed43["finest_level"] = 10
        seed43["projected_seconds"] = math.fsum([seed43["projected_seconds"], 6 * PILOT_L8_SECONDS])
        references.append(seed43)
    no_tight128 = [item for item in jobs if item["size"] != 128 or item["rtol"] != 1e-6]
    scenarios = (
        ([], jobs),
        (["128² rtol 1e-6"], no_tight128),
        (["128² rtol 1e-6", "P1"], remove_p1(no_tight128)),
    )
    projections = []
    for removed, jobs in scenarios:
        hours = math.fsum(item["projected_seconds"] for item in jobs + references) / 3600
        projections.append(dict(removed=removed, jobs=len(jobs), runner_hours=hours))
        if hours <= CEILING_HOURS:
            break
    extra = {"reference_jobs": references} if a1 else {}
    return dict(schema="pc-m5-plan-a1" if a1 else "pc-m5-plan-v1",
                order_seed=ORDER_SEED, ceiling_runner_hours=CEILING_HOURS,
                fits_ceiling=hours <= CEILING_HOURS, projections=projections, jobs=jobs,
                runner_hours=hours, study_commit="f5f9cee01f625433d291978341772950003451da", **extra)


def make_a2_plan(a1_path=FROZEN_A1):
    a1 = read_json(a1_path)
    if a1["schema"] != "pc-m5-plan-a1" or not a1["fits_ceiling"]:
        raise ValueError("A2 requires the frozen, admissible A1 plan")
    jobs = []
    realizations = [1, 2, 3, 4]
    for cell in a1["jobs"]:
        if cell["role"] != "confirmatory":
            continue
        small = cell["size"] == 64
        arms = {"M0", "M1", "X0", "X1"} if small else {"M1", "X0", "X1"}
        tolerance = 1e-8 if small else 1e-7
        runs = [spec for spec in cell["runs"] if spec["arm"] in arms and spec["newton_tol"] == tolerance]
        if {spec["arm"] for spec in runs} != arms:
            raise ValueError(f"Missing A2 arm in {cell['id']}")
        jobs.append(cell | {
            "runs": runs, "realizations": realizations,
            "projected_seconds": len(realizations) * math.fsum(spec["projected_seconds"] for spec in runs),
        })
    if len(jobs) != 10 or sum(len(job["runs"]) for job in jobs) * len(realizations) != 152:
        raise ValueError("Wrong set of registered A2 runs")
    hours = math.fsum(job["projected_seconds"] for job in jobs) / 3600
    return {
        "schema": "pc-m5-plan-a2", "a1_plan_sha256": sha(a1_path), "jobs": jobs,
        "runner_hours": hours, "ceiling_runner_hours": A2_CEILING_HOURS,
        "fits_ceiling": hours <= A2_CEILING_HOURS and a1["runner_hours"] + hours <= CEILING_HOURS,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--a1", action="store_true")
    mode.add_argument("--a2", action="store_true")
    parser.add_argument("--own-ladder", action="store_true")
    args = parser.parse_args()
    plan = make_a2_plan() if args.a2 else make_plan(a1=args.a1, own_ladder=args.own_ladder)
    write_json(args.output, plan)


if __name__ == "__main__":
    main()
