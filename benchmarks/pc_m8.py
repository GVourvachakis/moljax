"""Use the mean-field benchmark on a rescaled Turing Brusselator."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks import benchmark_mean_field as bench
from benchmarks.pc_c1_stage1_artifact import seal_artifact, sha, verify_artifact
from moljax.core import Grid2D
from moljax.core.model import create_brusselator_periodic_fft


def write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def brusselator(size, seed):
    gamma, a, b = 1000, 1.0, 1.8
    grid = Grid2D.uniform(size, size, 0.0, 1.0, 0.0, 1.0)
    model, cache, _ = create_brusselator_periodic_fft(grid, Du=1, Dv=16, a=a, b=b)
    original, = model.nonlinear_ops

    def scaled_reaction(state, grid, t, params):
        reaction = original.apply(state, grid, t, params)
        return jax.tree.map(lambda x: gamma * x, reaction)

    model = replace(model, nonlinear_ops=(replace(original, apply=scaled_reaction),))
    rng = np.random.RandomState(seed)
    y0 = {name: jnp.pad(jnp.asarray(base * (1.0 + 0.01 * rng.randn(size, size))), grid.n_ghost)
          for name, base in zip(bench.FIELDS, (a, b / a), strict=True)}
    return bench.Problem(model, cache, model.apply_bcs(y0, 0.0))


def counted_arm(problem, job, name):
    inverse = problem.preconditioner("FFT" if name == "FFT" else "mean-field")
    settings = job | {"restart": 20} if name == "M20" else job
    counts, endpoint = bench.counted(problem, settings, inverse)
    print(job["id"], name, counts, flush=True)
    state = None
    rhs = None
    if counts["complete"]:
        state = bench.interior(endpoint, problem.model.grid)
        residual = bench.interior(problem.model.rhs(endpoint, job["horizon"]), problem.model.grid)
        rhs = {f: float(np.max(np.abs(value))) for f, value in residual.items()}
    return {"counted": counts, "endpoint_rhs_inf": rhs}, state


def run_cell(plan, job_id, study, output):
    job, = (job for job in json.loads(plan.read_text())["jobs"] if job["id"] == job_id)
    problem = brusselator(job["size"], job["seed"])
    if job["repeats"]:
        with patch.object(bench, "schnakenberg", brusselator):
            row = bench.measure(job, output)
    else:
        output.mkdir()
        f, y_f = counted_arm(problem, job, "FFT")
        m, y_m = counted_arm(problem, job, "mean-field")
        if y_f is not None:
            np.savez(output / "fft_end.npz", **y_f)
        distance = bench.distance(y_f, y_m) if y_f is not None and y_m is not None else None
        row = {"arms": {"FFT": f, "mean-field": m}, "end_distance": distance}
    row["arms"]["M20"], _ = counted_arm(problem, job, "M20")
    write(output / "cell.json", row | {"job": job, "study_commit": study, "plan_sha256": sha(plan)})
    seal_artifact(output)


def fraction(row):
    return row["solver_failures"] / row["attempts"] if row["attempts"] else None


def decide(jobs, endpoints):
    cells = []
    for row in jobs:
        job = row["job"]
        arms = row["arms"]
        f, m = (arms[name]["counted"] for name in ("FFT", "mean-field"))
        coarse = job["rtol"] == "1e-4"
        f_fraction, m_fraction = fraction(f), fraction(m)
        gain = f["jvps"] / m["jvps"] if m["jvps"] else None
        condition1 = f_fraction >= 0.1 if coarse and f_fraction is not None else None
        condition2 = None if m_fraction is None or gain is None else (
            m["complete"] and m_fraction <= 0.01 and gain >= (2 if coarse else 1)
        )
        key = job["seed"], job["method"]
        fine, coarse_f = (endpoints.get((*key, tol)) for tol in ("1e-6", "1e-4"))
        diameter = max(bench.distance(fine, coarse_f)["aligned"].values()) if (
            fine is not None and coarse_f is not None) else None
        distance = row["end_distance"]
        aligned = max(distance["aligned"].values()) if distance is not None else None
        condition3 = None
        if aligned is not None and f["complete"] and m["complete"]:
            if aligned <= 1e-4:
                condition3 = True
            elif diameter is not None:
                condition3 = aligned <= diameter
        cells.append(row | {"fft_failure_fraction": f_fraction, "mean_field_failure_fraction": m_fraction,
                            "jvp_gain": gain, "aligned_max": aligned, "fft_tolerance_diameter": diameter,
                            "condition1": condition1, "condition2": condition2, "condition3": condition3})
    outcomes = {}
    for key in ("condition1", "condition2", "condition3"):
        assessed = [r[key] for r in cells if key != "condition1" or r["job"]["rtol"] == "1e-4"]
        outcomes[key] = False if False in assessed else None if None in assessed else True
    if outcomes["condition1"] is None or outcomes["condition2"] is None:
        verdict = "Not assessed"
    elif outcomes["condition1"] is False:
        verdict = "The search for a second problem continues"
    elif outcomes["condition2"] is False:
        verdict = "The gain does not carry over to this problem"
    elif outcomes["condition3"] is False:
        verdict = "End states differ beyond the registered limits"
    elif outcomes["condition3"] is None:
        verdict = "The solution comparison is incomplete"
    else:
        verdict = "The second problem is found and mean-field preconditioning helps"
    return {"cells": cells, "conditions": outcomes, "verdict": verdict}


def summary(plan_path, study, artifacts, output):
    plan = json.loads(plan_path.read_text())
    digest = sha(plan_path)
    rows = {}
    endpoints = {}
    for folder in sorted(artifacts.iterdir()):
        verify_artifact(folder)
        row = json.loads((folder / "cell.json").read_text())
        job = row["job"]
        if row["study_commit"] != study or row["plan_sha256"] != digest or job["id"] in rows:
            raise ValueError(f"{folder.name}: inconsistent cell provenance")
        rows[job["id"]] = row
        path = folder / "fft_end.npz"
        if path.is_file():
            with np.load(path, allow_pickle=False) as archive:
                endpoints[job["seed"], job["method"], job["rtol"]] = {
                    field: archive[field] for field in bench.FIELDS}
    if set(rows) != {job["id"] for job in plan["jobs"]}:
        raise ValueError("PC-M8 cells are missing")
    output.mkdir()
    results = decide([rows[job["id"]] for job in plan["jobs"]], endpoints)
    write(output / "pc_m8.json", results | {"study_commit": study, "plan_sha256": digest})
    seal_artifact(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("study")
    parser.add_argument("output", type=Path)
    args = parser.add_mutually_exclusive_group(required=True)
    args.add_argument("--cell")
    args.add_argument("--artifacts", type=Path)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    if args.cell:
        run_cell(args.plan, args.cell, args.study, args.output)
    else:
        summary(args.plan, args.study, args.artifacts, args.output)


if __name__ == "__main__":
    main()
