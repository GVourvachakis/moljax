"""Run PC-M7 cells and verify the sealed results before forming the tables."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import jax
import numpy as np

from benchmarks.benchmark_mean_field import Problem, counted, distance, measure, schnakenberg
from benchmarks.pc_c1_stage1_artifact import seal_artifact, sha, verify_artifact
from moljax.core import Grid2D
from moljax.core import newton_krylov as nk
from moljax.core import stepping as st
from moljax.experimental.brusselator_conditioning import (
    REGIMES,
    _initial_state,
    build_brusselator_system,
)


def turing():
    regime = REGIMES["turing"]
    grid = Grid2D.uniform(64, 64, 0.0, 5.0, 0.0, 5.0)
    model, cache, _ = build_brusselator_system(regime, grid)
    return Problem(model, cache, _initial_state(model, regime, 1e-3, 20260821))


def with_previous_state(step, context_type):
    """Use the step's input y_n solely as the state supplied to prepare."""
    def wrapped(model, y, *args, **kwargs):
        class PreviousStateContext(context_type):
            def __init__(self, *context_args, **context_kwargs):
                context_kwargs["state"] = y
                super().__init__(*context_args, **context_kwargs)

        with patch.object(nk, "PrecondContext", PreviousStateContext):
            return step(model, y, *args, **kwargs)

    return wrapped


def state_cells(job):
    problem = turing() if job["problem"] == "turing" else schnakenberg(job["size"], job["seed"])
    rows = []
    for case in job["cases"]:
        spec = job | case
        print(job["id"], case["method"], case["rtol"], flush=True)
        args = problem, spec, problem.preconditioner("mean-field")
        x0, _ = counted(*args)
        with ExitStack() as edits:
            base = nk.PrecondContext
            for name in ("be_step", "cn_step", "bdf2_step"):
                edits.enter_context(patch.object(st, name, with_previous_state(getattr(st, name), base)))
            previous, _ = counted(*args)
        ratio = x0["jvps"] / previous["jvps"] if previous["jvps"] else None
        rows.append(case | dict(x0=x0, y_n=previous, jvp_ratio=ratio, passes=(
            ratio is not None and ratio <= 1.02 and x0["complete"]
            and x0["solver_failures"] <= previous["solver_failures"]
        )))
        jax.clear_caches()
    return rows


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def run_cell(plan, job_id, study, output):
    job, = (job for job in json.loads(plan.read_text())["jobs"] if job["id"] == job_id)
    if job["part"] == "S":
        result = dict(state=state_cells(job))
        output.mkdir(parents=True, exist_ok=False)
    else:
        result = measure(job, output)
    write_json(output / "cell.json", result | dict(job=job, study_commit=study, plan_sha256=sha(plan)))
    seal_artifact(output)


def number(value):
    return "—" if value is None else f"{value:.8g}"


def by_field(values):
    return "—" if values is None else " / ".join(number(values[f]) for f in ("u", "v"))


def render(result):
    lines = ["# PC-M7 mean-field results", "", f"**Part S:** {result['verdict']}.", "",
             "| Problem / seed | Method | rtol | x₀ JVPs | yₙ JVPs | x₀/yₙ | x₀ / yₙ solver failures | x₀ completes | Holds |",
             "| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |"]
    for row in result["state"]:
        x0, yn = row["x0"], row["y_n"]
        lines.append(f"| {row['job']} | {row['method']} | {row['rtol']} | {x0['jvps']} | {yn['jvps']} | "
                     f"{number(row['jvp_ratio'])} | {x0['solver_failures']} / {yn['solver_failures']} | "
                     f"{x0['complete']} | {row['passes']} |")
    lines += ["", "## Part T", "",
              "Seconds are medians, with the observed range in parentheses. Gains are FFT divided by mean-field.", "",
              "| Grid | Seed | Method | rtol | FFT JVPs | Mean-field JVPs | JVP gain | FFT seconds | Mean-field seconds | Time gain |",
              "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in result["timing"]:
        job, arms = row["job"], row["arms"]
        f, m = arms["FFT"], arms["mean-field"]

        def time_cell(arm):
            lo, hi = arm["range_seconds"]
            return f"{arm['median_seconds']:.4g} ({lo:.4g}–{hi:.4g})"

        lines.append(f"| {job['size']}² | {job['seed']} | {job['method']} | {job['rtol']} | "
                     f"{f['counted']['jvps']} | {m['counted']['jvps']} | {number(row['jvp_gain'])} | "
                     f"{time_cell(f)} | {time_cell(m)} | {number(row['time_gain'])} |")
    lines += ["", "## Part F", "",
              "Field order is u / v. The distance uses FFT as the reference for each pair.", "",
              "| Grid | Seed | Method | rtol | Raw distance | Aligned distance | FFT interior RHS ∞ | Mean-field interior RHS ∞ |",
              "| --- | ---: | --- | --- | --- | --- | --- | --- |"]
    for row in result["timing"]:
        job, dist = row["job"], row["end_distance"] or {}
        lines.append(
            f"| {job['size']}² | {job['seed']} | {job['method']} | {job['rtol']} | {by_field(dist.get('raw'))} | "
            f"{by_field(dist.get('aligned'))} | {by_field(row['arms']['FFT'].get('endpoint_rhs_inf'))} | "
            f"{by_field(row['arms']['mean-field'].get('endpoint_rhs_inf'))} |"
        )
    lines += ["", "### FFT tolerance scale", "",
              "| Seed | Method | Raw distance | Aligned distance |", "| ---: | --- | --- | --- |"]
    for row in result["tolerance_scale"]:
        d = row["distance"] or {}
        lines.append(f"| {row['seed']} | {row['method']} | {by_field(d.get('raw'))} | {by_field(d.get('aligned'))} |")
    return "\n".join(lines) + "\n"


def summary(plan_path, cells, checks, study, output):
    plan = json.loads(plan_path.read_text())
    verify_artifact(checks)
    hashes = json.loads((checks / "lowering.json").read_text())
    payload = {}
    endpoints = {}
    for folder in sorted(cells.iterdir()):
        verify_artifact(folder)
        row = json.loads((folder / "cell.json").read_text())
        key = row["job"]["id"]
        if row["study_commit"] != study or row["plan_sha256"] != sha(plan_path):
            raise ValueError(f"{key}: wrong study commit or plan hash")
        if key in payload and row != payload[key]:
            raise ValueError(f"{key}: conflicting results")
        payload[key] = row
        endpoint = folder / "fft_end.npz"
        if endpoint.is_file():
            with np.load(endpoint, allow_pickle=False) as data:
                endpoints[key] = dict(data)
    if set(payload) != {job["id"] for job in plan["jobs"]}:
        raise ValueError("Cell roster mismatch")
    state, timing = [], []
    for job in plan["jobs"]:
        row = payload[job["id"]]
        if row["job"] != job:
            raise ValueError(f"{job['id']}: job mismatch")
        if job["part"] == "S":
            state.extend(case | {"job": job["id"]} for case in row["state"])
        else:
            f, m = row["arms"]["FFT"], row["arms"]["mean-field"]
            row["jvp_gain"] = (f["counted"]["jvps"] / m["counted"]["jvps"]
                               if f["counted"]["complete"] and m["counted"]["complete"] else None)
            row["time_gain"] = (f["median_seconds"] / m["median_seconds"]
                                if all(t["complete"] for arm in (f, m) for t in arm["trials"]) else None)
            timing.append(row)
    scales = []
    for seed in (43, 44):
        for method in ("cn", "bdf2"):
            coarse = endpoints.get(f"t-64-{seed}-{method}-1e-4")
            fine = endpoints.get(f"t-64-{seed}-{method}-1e-6")
            scales.append(dict(seed=seed, method=method,
                               distance=distance(fine, coarse) if coarse is not None and fine is not None else None))
    result = dict(study_commit=study, plan_sha256=sha(plan_path), state=state,
                  timing=timing, tolerance_scale=scales, default_hashes=hashes,
                  verdict="holds" if len(state) == 20 and all(r["passes"] for r in state) else "fails")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "pc_m7.json", result)
    (output / "PC_M7_RESULTS.md").write_text(render(result))
    seal_artifact(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    cell = sub.add_parser("cell")
    for name in ("plan", "job", "study", "output"):
        cell.add_argument(name, type=Path if name in ("plan", "output") else str)
    combine = sub.add_parser("summary")
    for name in ("plan", "cells", "checks", "study", "output"):
        combine.add_argument(name, type=str if name == "study" else Path)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    if args.action == "cell":
        run_cell(args.plan, args.job, args.study, args.output)
    else:
        summary(args.plan, args.cells, args.checks, args.study, args.output)


if __name__ == "__main__":
    main()
