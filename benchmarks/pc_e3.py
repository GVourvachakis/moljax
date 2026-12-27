"""Measure the public core estimate against the sealed PC-E1 and PC-E2 runs."""

import argparse
import json
import math
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import jax
import jax.numpy as jnp

from benchmarks import benchmark_mean_field as bench
from benchmarks.pc_c1_stage1_artifact import seal_artifact, sha, verify_artifact
from benchmarks.pc_e1_analysis import estimator_curve, work_ratio
from moljax.core import Grid2D
from moljax.core.model import create_gray_scott_periodic_fft
from moljax.experimental.brusselator_conditioning import (
    REGIMES,
    _initial_state,
    build_brusselator_system,
)


def write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def problem_for(job):
    name = job["problem"]
    if name == "schnakenberg":
        return bench.schnakenberg(job["size"], job["seed"])
    size = job["size"]
    length = 2.5 if name == "gray-scott" else 5.0
    grid = Grid2D.uniform(size, size, 0.0, length, 0.0, length)
    if name == "gray-scott":
        model, cache, _ = create_gray_scott_periodic_fft(grid)
        x, y = grid.meshgrid(include_ghost=True)
        q = jnp.exp(-8.0 * ((x - 1.25) ** 2 + (y - 1.25) ** 2))
        state = model.apply_bcs({"u": 1.0 - 0.5 * q, "v": 0.25 * q}, 0.0)
    else:
        regime = REGIMES[name]
        model, cache, _ = build_brusselator_system(regime, grid)
        state = _initial_state(model, regime, 1e-3, 20260821)
    return bench.Problem(model, cache, state)


def configure(job, row):
    main = job["problem"] == "schnakenberg"
    spec = job | row | {"restart": 50 if main else 20, "newton_tol": 1e-8}
    option = "auxiliary" if row["arm"] == "A" else "defect"
    return spec, option


def checked_counts(result, archived):
    allowed = {key: max(1.0, 0.01 * archived[key]) for key in ("attempts", "accepted")}
    allowed["jvps"] = 0.03 * archived["jvps"]
    differences = {key: result[key] - archived[key] for key in allowed}
    agrees = result["complete"] and archived["complete"] and all(
        abs(delta) <= allowed[key] for key, delta in differences.items()
    )
    return {"agrees": agrees, "differences": differences, "allowed": allowed}


def measure(job, runs, repeats):
    problem = problem_for(job)
    arm = "mean-field" if job["problem"] == "schnakenberg" else "FFT"
    inverse = problem.preconditioner(arm)
    adaptive_integrate = bench.st.adaptive_integrate
    rows = []
    for row in runs:
        spec, option = configure(job, row)
        with patch.object(bench.st, "adaptive_integrate", partial(adaptive_integrate, error_estimate=option)):
            start = perf_counter()
            result, _ = bench.counted(problem, spec, inverse)
            counted_seconds = perf_counter() - start
            start = perf_counter()
            jax.block_until_ready(bench.integrate(problem, spec, inverse))
            warmup_seconds = perf_counter() - start
        rows.append(row | {"counted": result, "counted_seconds": counted_seconds,
                           "warmup_seconds": warmup_seconds, "trials": []}
                    | checked_counts(result, row["archived"]))
        print(job["id"], row["id"], result, flush=True)

    for repeat in range(repeats):
        for row in rows if repeat != 1 else reversed(rows):
            spec, option = configure(job, row)
            with patch.object(bench.st, "adaptive_integrate", partial(adaptive_integrate, error_estimate=option)):
                start = perf_counter()
                value = jax.block_until_ready(bench.integrate(problem, spec, inverse))
                seconds = perf_counter() - start
            row["trials"].append(bench.stats(value, spec["horizon"]) | {"seconds": seconds})
    for row in rows:
        row["median_seconds"] = median(trial["seconds"] for trial in row["trials"])
        row["matches_counted_counts"] = all(
            all(trial[key] == row["counted"][key] for key in ("accepted", "rejected", "status"))
            for trial in row["trials"]
        )
    return rows


def price(plan):
    samples = {}
    for job in plan["jobs"]:
        if job["id"] not in ("schnakenberg-45", "hopf-42"):
            continue
        rtol = "1e-4" if job["problem"] == "schnakenberg" else "1e-6"
        sample = measure(job, [r for r in job["runs"] if r["method"] == "cn" and r["rtol"] == rtol], 1)
        samples[job["problem"]] = {r["arm"]: r for r in sample}
        jax.clear_caches()

    def estimate(job, repeats):
        group = "schnakenberg" if job["problem"] == "schnakenberg" else "hopf"
        costs = []
        for row in job["runs"]:
            sample = samples[group][row["arm"]]
            scale = row["archived"]["jvps"] / sample["archived"]["jvps"]
            # Keep a fixed compilation allowance even for nearly costless controls.
            costs.append(max(10, (sample["counted_seconds"] + sample["warmup_seconds"]) * scale)
                         + repeats * sample["median_seconds"] * scale)
        return math.ceil(120 + math.fsum(costs))

    trims = []
    for hopf in (3, 2, 1):
        estimates = {
            job["id"]: estimate(job, hopf if job["problem"] == "hopf" else 3) for job in plan["jobs"]
        }
        total = sum(estimates.values()) + 240 + math.ceil(math.fsum(
            row["counted_seconds"] + row["warmup_seconds"] + row["median_seconds"]
            for sample in samples.values() for row in sample.values()
        ))
        if total <= 21600:
            break
        if hopf > 1:
            trims.append(f"Drop Hopf repeat {hopf}")
    return {"samples": samples, "job_runner_seconds": estimates, "runner_seconds": total,
            "hopf_repeats": hopf, "trims": trims, "fits_ceiling": total <= 21600}


def run_cell(job, hopf):
    rows = []
    for method in ("cn", "bdf2"):
        rows.extend(measure(job, [r for r in job["runs"] if r["method"] == method],
                            hopf if job["problem"] == "hopf" else 3))
        jax.clear_caches()
    return rows


def comparable(row, metric):
    return {"id": row["id"], "epsilon": row["archived"]["epsilon"], "rtol": row["rtol"],
            "jvps": row[metric], "complete": row["counted"]["complete"], "valid": row["archived"]["valid"]}


def cases_for(job, rows):
    cases = []
    for method in ("cn", "bdf2"):
        group = [r for r in rows if r["method"] == method]
        estimator = [r for r in group if r["arm"] == "D"]
        agree = {r["id"]: r["agrees"] for r in group}
        for baseline in (r for r in group if r["arm"] == "A"):
            results = {}
            for name, metric in (("tau", "median_seconds"), ("rho", "counted_jvps")):
                curve = estimator_curve([comparable(r, metric) for r in estimator])
                ratio, reason, knots = work_ratio(comparable(baseline, metric), curve)
                if not all(agree[key] for key in [baseline["id"], *knots]):
                    ratio, reason = None, "PC-E3 part a disagreement"
                results.update({name: ratio, f"{name}_reason": reason, f"{name}_knots": knots})
            cases.append({"job": job["id"], "problem": job["problem"], "method": method,
                          "rtol": baseline["rtol"]} | results)
    return cases


def summarize(plan, artifacts, output):
    digest = sha(plan)
    pricing = artifacts / "pc-e3-pricing"
    verify_artifact(pricing)
    prices = json.loads((pricing / "pricing.json").read_text())
    payload = {}
    for folder in sorted(artifacts.glob("pc-e3-cell-*")):
        verify_artifact(folder)
        value = json.loads((folder / "cell.json").read_text())
        if value["plan_sha256"] != digest or value["study_commit"] != prices["study_commit"]:
            raise ValueError(f"{folder.name}: provenance mismatch")
        if value["job"] in payload:
            raise ValueError(f"{folder.name}: duplicate cell")
        payload[value["job"]] = value["rows"]
    jobs = json.loads(plan.read_text())["jobs"]
    if set(payload) != {job["id"] for job in jobs}:
        raise ValueError("PC-E3 cells are missing")
    rows = [r for group in payload.values() for r in group]
    for row in rows:
        row["counted_jvps"] = row["counted"]["jvps"]
    cases = [case for job in jobs for case in cases_for(job, payload[job["id"]])]
    main = [c for c in cases if c["problem"] == "schnakenberg" and c["tau"] is not None]
    controls = [c for c in cases if c["problem"] != "schnakenberg" and c["tau"] is not None]
    limits = {"main_coverage": len(main) >= 20,
              "control_coverage": len({(c["problem"], c["method"]) for c in controls}) == 6,
              "main_time": all(c["tau"] <= 1 for c in main),
              "control_time": all(c["tau"] <= 1.05 for c in controls)}
    result = {"plan_sha256": digest, "study_commit": prices["study_commit"], "pricing": prices,
              "default_hashes": prices["default_hashes"], "disagreements": [r for r in rows if not r["agrees"]],
              "agreement": all(r["agrees"] for r in rows), "time_conditions": limits,
              "saves_time": all(limits.values()), "cases": cases, "cells": payload}
    output.mkdir()
    write(output / "pc_e3.json", result)
    seal_artifact(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("price", "cell", "summary"))
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--default-hashes", type=Path)
    parser.add_argument("--study")
    parser.add_argument("--job")
    parser.add_argument("--hopf", type=int)
    parser.add_argument("--artifacts", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    jax.config.update("jax_enable_x64", True)
    if args.mode == "summary":
        summarize(args.plan, args.artifacts, args.output)
        return
    args.output.mkdir()
    provenance = {"plan_sha256": sha(args.plan), "study_commit": args.study}
    if args.mode == "price":
        result = price(plan) | provenance | {"default_hashes": json.loads(args.default_hashes.read_text())}
        write(args.output / "pricing.json", result)
    else:
        job, = (job for job in plan["jobs"] if job["id"] == args.job)
        write(args.output / "cell.json", {"job": args.job, "rows": run_cell(job, args.hopf)} | provenance)
    seal_artifact(args.output)


if __name__ == "__main__":
    main()
