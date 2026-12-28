"""Measure staged GMRES growth with paired cold, timed and counted runs."""

import argparse
import json
import math
from contextlib import ExitStack
from dataclasses import replace
from functools import partial
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks import benchmark_mean_field as bench
from benchmarks import pc_m11_previous
from benchmarks.pc_c1_stage1_artifact import seal_artifact, sha, verify_artifact
from moljax.core import Grid2D
from moljax.core import newton_krylov as nk
from moljax.core.model import create_brusselator_periodic_fft, create_gray_scott_periodic_fft
from moljax.experimental.brusselator_conditioning import (
    REGIMES,
    _initial_state,
    build_brusselator_system,
)

STAGED = ("S10", "S5")
SETTINGS = {"D0": (20, False), "D1": (50, False), "G": (20, True),
            "S10": (10, True), "S5": (5, True)}


def rescaled_brusselator(size, seed):
    grid = Grid2D.uniform(size, size, 0.0, 1.0, 0.0, 1.0)
    model, cache, _ = create_brusselator_periodic_fft(grid, Du=1, Dv=16, a=1.0, b=1.8)
    original, = model.nonlinear_ops

    def scaled_reaction(state, grid, t, params):
        reaction = original.apply(state, grid, t, params)
        return jax.tree.map(lambda x: 1000*x, reaction)

    model = replace(model, nonlinear_ops=(replace(original, apply=scaled_reaction),))
    rng = np.random.RandomState(seed)
    y0 = {name: jnp.pad(jnp.asarray(base*(1.0+0.01*rng.randn(size, size))), grid.n_ghost)
          for name, base in zip(bench.FIELDS, (1.0, 1.8), strict=True)}
    return bench.Problem(model, cache, model.apply_bcs(y0, 0.0))


def problem_for(job):
    name, size, seed = job["problem"], job["size"], job["seed"]
    if name == "schnakenberg":
        return bench.schnakenberg(size, seed)
    if name == "rescaled-brusselator":
        return rescaled_brusselator(size, seed)
    length = 2.5 if name == "gray-scott" else 5.0
    grid = Grid2D.uniform(size, size, 0.0, length, 0.0, length)
    if name == "gray-scott":
        model, cache, _ = create_gray_scott_periodic_fft(grid)
        x, y = grid.meshgrid(include_ghost=True)
        q = jnp.exp(-8.0*((x-1.25)**2+(y-1.25)**2))
        state = model.apply_bcs({"u":1.0-0.5*q, "v":0.25*q}, 0.0)
    else:
        regime = REGIMES[name]
        model, cache, _ = build_brusselator_system(regime, grid)
        state = _initial_state(model, regime, 1e-3, 20260821)
    return bench.Problem(model, cache, state)


def run_arm(problem, cell, inverse, arm, counted=False):
    restart, grow = SETTINGS[arm]
    spec = cell | {"restart": restart}
    with ExitStack() as edits:
        edits.enter_context(patch.object(bench, "NKParams", partial(nk.NKParams, grow_basis=grow)))
        if arm == "G":
            edits.enter_context(patch.object(nk, "_gmres_growing_solve", pc_m11_previous._gmres_growing_solve))
        if counted:
            return bench.counted(problem, spec, inverse)
        start = perf_counter()
        result = jax.block_until_ready(bench.integrate(problem, spec, inverse))
        seconds = perf_counter() - start
    return bench.stats(result, cell["horizon"]) | {"seconds": seconds}


def measure(cell):
    problem = problem_for(cell)
    inverse = problem.preconditioner("mean-field" if cell["main"] else "FFT")
    order = cell["arms"]
    arms = {arm: {"first_call": run_arm(problem, cell, inverse, arm), "trials": []}
            for arm in order}
    for repeat in range(cell["timing_repeats"]):
        for arm in order if repeat % 2 == 0 else reversed(order):
            arms[arm]["trials"].append(run_arm(problem, cell, inverse, arm))
    states = {}
    for arm in order:
        counts, state = run_arm(problem, cell, inverse, arm, counted=True)
        if counts["complete"]:
            states[arm] = bench.interior(state, problem.model.grid)
        row = arms[arm]
        row["counted"] = counts
        times = [trial["seconds"] for trial in row["trials"]]
        row["median_seconds"] = median(times)
        row["range_seconds"] = [min(times), max(times)]
        row["matches_counted_counts"] = all(
            all(r[k] == counts[k] for k in ("accepted", "rejected", "status"))
            for r in [row["first_call"], *row["trials"]]
        )
        print(cell["id"], arm, counts, row["median_seconds"], flush=True)
    distances = {arm: bench.distance(states["D0"], states[arm])
                 if {"D0", arm} <= states.keys() else None for arm in order if arm != "D0"}
    return {"cell": cell, "arms": arms, "end_distance_to_D0": distances}


def processor():
    models = sorted({line.split(":", 1)[1].strip()
                     for line in Path("/proc/cpuinfo").read_text().splitlines()
                     if line.startswith("model name")})
    if not models:
        raise ValueError("the runner did not report a processor model")
    return " / ".join(models)


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, sort_keys=True) + "\n")


def run_job(plan, job, study, output):
    rows = []
    for cell in job["cells"]:
        jax.clear_caches()
        rows.append(measure(cell))
    output.mkdir()
    write(output / "cell.json", {"job": job["id"], "replica": job["replica"], "rows": rows,
        "processor": processor(), "study_commit": study, "plan_sha256": sha(plan),
        "versions": {p: version(p) for p in ("jax", "jaxlib", "numpy", "scipy")}})
    seal_artifact(output)


def complete(row):
    return row["counted"]["complete"] and row["first_call"]["complete"] and all(
        trial["complete"] for trial in row["trials"])


def repayment(row, baseline, horizon):
    delta = baseline["median_seconds"] - row["median_seconds"]
    if delta <= 0 or not (complete(row) and complete(baseline)):
        return None
    first_difference = row["first_call"]["seconds"] - baseline["first_call"]["seconds"]
    calls = max(1, math.ceil(1 + first_difference / delta))
    return {"calls": calls, "equivalent_horizon": calls * horizon}


def score_job(job, cell):
    arms = job["arms"]
    d0 = arms["D0"]
    comparator = arms["G"] if cell["main"] else d0
    limits = {k: max(1, 0.01 * d0["counted"][k]) for k in ("jvps", "attempts", "accepted")}
    comparisons = {}
    for arm, row in arms.items():
        timing = {k: row["median_seconds"] / arms[k]["median_seconds"]
                  if complete(row) and complete(arms[k]) else None for k in ("D0", "D1", "G") if k in arms}
        deltas = {k: row["counted"][k] - d0["counted"][k] for k in limits}
        solver_delta = row["counted"]["solver_failures"] - comparator["counted"]["solver_failures"]
        jvp_ratio = (row["counted"]["jvps"] / comparator["counted"]["jvps"]
                     if comparator["counted"]["jvps"] else None)
        if not (complete(row) and complete(comparator)):
            work = None
        elif cell["main"]:
            work = solver_delta <= 1 and jvp_ratio is not None and jvp_ratio <= 1.05
        else:
            work = all(abs(deltas[k]) <= limits[k] for k in limits)
        comparisons[arm] = {"time_ratios": timing, "work": work, "solver_failure_delta": solver_delta,
                            "work_jvp_ratio": jvp_ratio, "control_deltas": deltas, "control_limits": limits,
                            "repayment": repayment(row, d0, cell["horizon"])}
    return job | {"comparisons": comparisons}


def assess_cell(cell, jobs, expected):
    missing = len(jobs) != expected
    medians = {}
    for arm in cell["arms"]:
        first = [job["arms"][arm]["first_call"]["seconds"] for job in jobs]
        timed = [job["arms"][arm]["median_seconds"] for job in jobs]
        ratios, spread = {}, {}
        for ref in ("D0", "D1", "G"):
            values = [job["comparisons"][arm]["time_ratios"].get(ref) for job in jobs]
            if not missing and values and None not in values:
                ratios[ref] = median(values)
                spread[ref] = [min(values), max(values)]
        medians[arm] = {"ratio": ratios, "job_ratio_range": spread,
                        "first_seconds": median(first) if first else None,
                        "median_seconds": median(timed) if timed else None}
    conditions = {}
    for arm in STAGED:
        m = medians[arm]["ratio"]
        ratio_d0 = m.get("D0")
        ratio_g = m.get("G")
        conditions[arm] = {
            "work": (not missing and all(job["comparisons"][arm]["work"] is True for job in jobs)),
            "no_loss_default": ratio_d0 is not None and ratio_d0 <= (1.10 if cell["main"] else 1.05),
            "control_gain": (ratio_d0 is not None and ratio_d0 <= 0.90) if not cell["main"] else None,
            "no_loss_g": (ratio_g is not None and ratio_g <= 1.05) if cell["main"] else None,
        }
    return {"cell": cell, "jobs": jobs, "expected_jobs": expected, "missing_job": missing,
            "medians": medians, "conditions": conditions}


def summary(plan_path, study, artifacts, output):
    plan = json.loads(plan_path.read_text())
    digest = sha(plan_path)
    checks = artifacts / "pc-m11-defaults"
    verify_artifact(checks)
    hashes = json.loads((checks / "lowering.json").read_text())
    if not hashes["equal"]:
        raise ValueError("the staged default lowerings differ from upstream")
    expected = {j["id"]: j for j in plan["jobs"]}
    by_cell = {}
    observed = set()
    for folder in sorted(artifacts.glob("pc-m11-cell-*")):
        verify_artifact(folder)
        row = json.loads((folder / "cell.json").read_text())
        key = row["job"]
        if row["study_commit"] != study or row["plan_sha256"] != digest or key in observed:
            raise ValueError(f"{key}: inconsistent artifact provenance")
        observed.add(key)
        job = expected[key]
        if [r["cell"] for r in row["rows"]] != job["cells"] or row["replica"] != job["replica"]:
            raise ValueError(f"{key}: result differs from the frozen cell plan")
        for r in row["rows"]:
            sample = r | {k: row[k] for k in ("job", "processor", "replica", "versions")}
            by_cell.setdefault(r["cell"]["id"], []).append(score_job(sample, r["cell"]))
    unique = {}
    for job in plan["jobs"]:
        for cell in job["cells"]:
            key = cell["id"]
            original, n = unique.setdefault(key, (cell, 0))
            if original != cell:
                raise ValueError(f"{key}: inconsistent planned replicates")
            unique[key] = (cell, n + 1)
    cells = [assess_cell(c, by_cell.get(key, []), n) for key, (c, n) in unique.items()]
    conditions = {}
    eligible = []
    means = {}
    for arm in STAGED:
        control_gains = sum(r["conditions"][arm]["control_gain"] is True for r in cells)
        cond = {"work": all(r["conditions"][arm]["work"] for r in cells),
                "no_loss_default": all(r["conditions"][arm]["no_loss_default"] for r in cells),
                "control_gain": control_gains >= 6,
                "no_loss_g": all(r["conditions"][arm]["no_loss_g"] is True for r in cells if r["cell"]["main"])}
        ratios = [r["medians"][arm]["ratio"].get("D0") for r in cells]
        means[arm] = math.exp(math.fsum(map(math.log, ratios)) / len(ratios)) if None not in ratios else None
        if all(cond.values()):
            eligible.append(arm)
        conditions[arm] = cond | {"control_gains": control_gains}
    if len(eligible) == 2:
        low, high = sorted(eligible, key=means.get)
        recommendation = "S10" if means[high] < 1.01 * means[low] else low
    else:
        recommendation = eligible[0] if eligible else None
    output.mkdir()
    write(output / "pc_m11.json", {"study_commit": study, "plan_sha256": digest, "default_hashes": hashes,
          "cells": cells, "missing_jobs": sorted(expected.keys() - observed),
          "conditions": conditions, "geometric_means": means, "recommendation": recommendation})
    seal_artifact(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("study")
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cell")
    mode.add_argument("--artifacts", type=Path)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    if args.cell:
        job, = (job for job in json.loads(args.plan.read_text())["jobs"] if job["id"] == args.cell)
        run_job(args.plan, job, args.study, args.output)
    else:
        summary(args.plan, args.study, args.artifacts, args.output)


if __name__ == "__main__":
    main()
