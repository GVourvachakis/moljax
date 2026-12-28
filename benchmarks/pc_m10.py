"""Measure the three-field Brusselator using the mean-field benchmark counter."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import least_squares

from benchmarks import benchmark_mean_field as bench
from benchmarks.pc_c1_stage1_artifact import seal_artifact, sha, verify_artifact
from moljax.core import Grid2D
from moljax.core.bc import BCType, FieldBCSpec
from moljax.core.fft_solvers import create_fft_cache
from moljax.core.model import MOLModel
from moljax.core.operators import LinearOp, NonlinearOp, laplacian_2d
from moljax.core.preconditioners import create_fft_preconditioner
from moljax.experimental.mean_field import create_mean_field_preconditioner

FIELDS = ("u", "v", "w")
KEYS = dict(zip(FIELDS, ("Du", "Dv", "Dw"), strict=True))
ARMS = ("FFT", "mean-field")
GAMMA = 1000
A, B, C, E = 1.0, 2.2, 1.0, 1.0
DIFFUSION = (1.0, 16.0, 1.0)


class ThreeFieldProblem(bench.Problem):
    def preconditioner(self, arm):
        if arm == "FFT":
            return create_fft_preconditioner(KEYS, self.fft_cache)
        if arm == "mean-field":
            return create_mean_field_preconditioner(self.model, self.fft_cache, KEYS)
        raise ValueError(f"Unknown preconditioner: {arm}")


def diffusion(state, grid, t, params):
    return {f: params[KEYS[f]] * laplacian_2d(state[f], grid) for f in FIELDS}


def reaction(state, grid, t, params):
    u, v, w = (state[f] for f in FIELDS)
    uv = u**2 * v
    exchange = C*u - E*w
    return {"u": GAMMA*(A - (B+1)*u + uv - exchange),
            "v": GAMMA*(B*u - uv), "w": GAMMA*exchange}


def build(size, seed):
    grid = Grid2D.uniform(size, size, 0.0, 1.0, 0.0, 1.0)
    cache = create_fft_cache(grid, jnp.float64)
    params = dict(zip(KEYS.values(), DIFFUSION, strict=True)) | {"dtype": jnp.float64}
    model = MOLModel(grid=grid, bc_spec={f: FieldBCSpec(kind=BCType.PERIODIC) for f in FIELDS},
                     params=params, linear_ops=(LinearOp("diffusion", diffusion),),
                     nonlinear_ops=(NonlinearOp("reaction", reaction),),
                     metadata={"field_names": list(FIELDS), "pde_type": "reaction_diffusion",
                               "stiff": True})
    rng = np.random.RandomState(seed)
    y0 = {f: jnp.pad(jnp.asarray(base*(1.0+0.01*rng.randn(size, size))), grid.n_ghost)
          for f, base in zip(FIELDS, (A, B/A, C*A/E), strict=True)}
    return ThreeFieldProblem(model, cache, model.apply_bcs(y0, 0.0))


def distance(target, candidate):
    """Fit one periodic shift jointly to all three fields, using PC-M8's alignment."""
    x = np.stack([np.asarray(target[f], dtype=float) for f in FIELDS])
    y = np.stack([np.asarray(candidate[f], dtype=float) for f in FIELDS])
    raw = {f: bench.relative_inf(y[i], x[i]) for i, f in enumerate(FIELDS)}
    if np.array_equal(x, y):
        return {"raw": raw, "aligned": raw.copy(), "shift": [0.0, 0.0]}
    shape = np.asarray(x.shape[-2:])
    frequencies = -2j*np.pi*np.stack(np.meshgrid(
        np.fft.fftfreq(shape[0]), np.fft.fftfreq(shape[1]), indexing="ij"))
    spectrum = np.fft.fft2(y, axes=(-2, -1))

    def translated(shift):
        return spectrum*np.exp(np.einsum("i,ijk->jk", shift, frequencies))

    def residual(shift):
        return (np.fft.ifft2(translated(shift), axes=(-2, -1)).real - x).ravel()

    def jacobian(shift):
        derivatives = frequencies[:, None]*translated(shift)
        return np.fft.ifft2(derivatives, axes=(-2, -1)).real.reshape(2, -1).T

    start = bench.phase_peak(x[0], y[0])
    result = least_squares(residual, start, jac=jacobian, ftol=1e-14, xtol=1e-14, gtol=1e-14)
    if not result.success:
        return {"raw": raw, "aligned": None, "shift": None, "reason": result.message}
    shift = (result.x + shape/2) % shape - shape/2
    shifted = np.fft.ifft2(translated(shift), axes=(-2, -1)).real
    return {"raw": raw, "aligned": {f: bench.relative_inf(shifted[i], x[i]) for i, f in enumerate(FIELDS)},
            "shift": shift.tolist()}


def linear_modes():
    reaction_jac = GAMMA*np.array([[B-1-C, A*A, E], [-B, -A*A, 0], [C, 0, -E]])
    mode_indices = {i*i+j*j for i in range(33) for j in range(33)}
    growth = {q: float(np.max(np.linalg.eigvals(reaction_jac - 4*np.pi**2*q*np.diag(DIFFUSION)).real))
              for q in mode_indices}
    fastest = max(growth, key=growth.get)
    eigenvalues = np.linalg.eigvals(reaction_jac - 4*np.pi**2*fastest*np.diag(DIFFUSION))
    eigenvalue = eigenvalues[np.argmax(eigenvalues.real)]
    return {"zero_mode_max_real": growth[0], "growing_squared_indices": sorted(q for q in growth if growth[q]>0),
            "fastest_squared_index": fastest, "wavenumber": float(2*np.pi*np.sqrt(fastest)),
            "fastest_eigenvalue": [float(eigenvalue.real), float(eigenvalue.imag)]}


def endpoint(problem, y, horizon):
    fields = bench.interior(problem.model.rhs(y, horizon), problem.model.grid)
    return {f: float(np.max(np.abs(v))) for f, v in fields.items()}


def run_cell(plan, job, study, output):
    if job["repeats"]:
        with patch.object(bench, "schnakenberg", build), patch.object(bench, "distance", distance):
            row = bench.measure(job, output)
    else:
        output.mkdir()
        problem = build(job["size"], job["seed"])
        rows, states = {}, {}
        for arm in ARMS:
            counts, state = bench.counted(problem, job, problem.preconditioner(arm))
            rows[arm] = {"counted": counts}
            if counts["complete"]:
                states[arm] = bench.interior(state, problem.model.grid)
                rows[arm]["endpoint_rhs_inf"] = endpoint(problem, state, job["horizon"])
        row = {"arms": rows, "end_distance": distance(states["FFT"], states["mean-field"])
               if len(states)==2 else None}
    print(job["id"], {arm: row["arms"][arm]["counted"] for arm in ARMS}, flush=True)
    write(output / "cell.json", row | {"job": job, "study_commit": study, "plan_sha256": sha(plan)})
    seal_artifact(output)


def score(row):
    if "arms" not in row:
        return row | {"conditions": [None, None, None]}
    f, m = (row["arms"][a]["counted"] for a in ARMS)
    fail_f = f["solver_failures"]/f["attempts"] if f["attempts"] else None
    fail_m = m["solver_failures"]/m["attempts"] if m["attempts"] else None
    gain = f["jvps"]/m["jvps"] if m["jvps"] else None
    aligned = row["end_distance"]["aligned"] if row["end_distance"] is not None else None
    decision = [None if fail_f is None else fail_f>=0.1,
                None if fail_m is None or gain is None else m["complete"] and fail_m<=0.01 and gain>=2,
                None if not f["complete"] or not m["complete"] or aligned is None
                else all(val is not None and val<=1e-4 for val in aligned.values())]
    return row | {"conditions": decision, "fft_failure_fraction": fail_f, "mean_field_failure_fraction": fail_m,
                  "jvp_gain": gain}


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, sort_keys=True) + "\n")


def summary(plan_path, study, artifacts, output):
    plan = json.loads(plan_path.read_text())
    payload = {}
    for folder in sorted(artifacts.glob("pc-m10-cell-*")):
        verify_artifact(folder)
        row = json.loads((folder/"cell.json").read_text())
        key = row["job"]["id"]
        if row["study_commit"] != study or row["plan_sha256"] != sha(plan_path) or key in payload:
            raise ValueError(f"{key}: inconsistent artifact provenance")
        payload[key] = row
    cells = [score(payload.get(job["id"], {"job":job, "missing":True})) for job in plan["jobs"]]
    conditions = [None if None in values else all(values)
                  for values in zip(*(r["conditions"] for r in cells), strict=True)]
    first, second, third = conditions
    if first is None or second is None:
        verdict = "Not assessed"
    elif not first:
        verdict = "The solver-limited three-field question remains open"
    elif not second:
        verdict = "The gain does not carry over here"
    elif third is None:
        verdict = "The solution comparison is incomplete"
    elif not third:
        verdict = "The end states differ beyond the registered limit"
    else:
        verdict = "The gain carries over to three fields"
    output.mkdir()
    write(output/"pc_m10.json", {"study_commit": study, "plan_sha256": sha(plan_path), "cells": cells,
                               "conditions": conditions, "verdict": verdict, "linear_modes": linear_modes()})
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
        job, = (job for job in json.loads(args.plan.read_text())["jobs"] if job["id"]==args.cell)
        run_cell(args.plan, job, args.study, args.output)
    else:
        summary(args.plan, args.study, args.artifacts, args.output)


if __name__ == "__main__":
    main()
