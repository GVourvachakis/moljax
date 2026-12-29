"""Hosted checks of the low-mode projection, recording and timing paths."""

import argparse
import json
from pathlib import Path
from statistics import median

import jax
import jax.numpy as jnp
import numpy as np
from scipy import linalg

from benchmarks import pc_d2_replay as replay
from benchmarks.benchmark_mean_field import stats
from benchmarks.pc_c1_stage1_artifact import seal_artifact
from benchmarks.pc_d2_low_mode_block import create_low_mode_preconditioner
from moljax.core.preconditioners import PrecondContext


def relative(a, b):
    return float(np.linalg.norm(a-b) / max(np.linalg.norm(b), np.finfo(float).tiny))


def laplacian(grid):
    def axis(n, spacing):
        eye = np.eye(n)
        return (np.roll(eye, 1, 0) + np.roll(eye, -1, 0) - 2*eye) / spacing**2

    return np.kron(axis(grid.ny, grid.dy), np.eye(grid.nx)) + np.kron(np.eye(grid.ny), axis(grid.nx, grid.dx))


def fourier_basis(grid, m):
    yy, xx = np.meshgrid(np.arange(grid.ny), np.arange(grid.nx), indexing="ij")
    columns = [np.ones(grid.nx * grid.ny)]
    for kx in range(m + 1):
        for ky in range(-m, m + 1):
            if kx > 0 or ky > 0:
                angle = 2*np.pi*(kx*xx/grid.nx + ky*yy/grid.ny)
                columns.extend([np.sqrt(2)*np.cos(angle).ravel(), np.sqrt(2)*np.sin(angle).ravel()])
    return np.column_stack(columns) / np.sqrt(grid.nx * grid.ny)


def flatten(state, grid, keys):
    return np.concatenate([np.asarray(state[k][grid.interior_slice]).ravel() for k in keys])


def dense_checks():
    rows = []
    rng = np.random.RandomState(12)
    for name in ("schnakenberg", "three-field-brusselator"):
        problem = replay.build({"problem": name, "size": 16}, 61)
        model, state = problem.model, problem.y0
        grid, keys = model.grid, tuple(state)
        mean = problem.preconditioner("mean-field")
        low = create_low_mode_preconditioner(model, mean.fft_cache, mean.field_diffusivity_keys, m=3)
        context = PrecondContext(grid=grid, dt=1.0, params=model.params, state=state)
        r_jac = np.asarray(low.reaction_jacobian(context))
        reaction = np.block([[np.diag(r_jac[i,j].ravel()) for j in range(len(keys))]
                             for i in range(len(keys))])
        diffusion = np.kron(np.diag([model.params[mean.field_diffusivity_keys[f]] for f in keys]),
                             laplacian(grid))
        A = np.eye(reaction.shape[0]) - context.dt*(reaction+diffusion)
        basis = np.kron(np.eye(len(keys)), fourier_basis(grid, 3))
        rhs = {f: jnp.asarray(rng.randn(*v.shape)) for f,v in state.items()}
        rhs_flat = flatten(rhs, grid, keys)
        projected = linalg.solve(basis.T @ A @ basis, basis.T @ rhs_flat)

        @jax.jit
        def apply_pair(dt):
            ctx = PrecondContext(grid=grid, dt=dt, params=model.params, state=state)
            block = low.prepare(ctx)
            return block.apply(rhs, ctx), mean.prepare(ctx).apply(rhs, ctx), block.use

        block, baseline, used = apply_pair(1.0)
        z, z0 = (flatten(v, grid, keys) for v in (block, baseline))
        diff = z-z0
        err_low = relative(basis.T @ z, projected)
        err_high = float(np.linalg.norm(diff - basis @ (basis.T @ diff)) / np.linalg.norm(z0))
        assert bool(used) and max(err_low, err_high) < 1e-10
        a, b, omit = apply_pair(1e-12)
        equal = all(np.array_equal(a[k],b[k]) for k in keys)
        assert not bool(omit) and equal
        rows.append({"problem": name, "fields": len(keys), "block_dimension": basis.shape[1],
                     "projected_inverse_relative_error": err_low, "high_modes_relative_error": err_high,
                     "below_threshold_exact": equal})
    return rows


def replay_checks():
    output = []
    for method in ("cn", "bdf2"):
        cell = {"problem": "schnakenberg", "size": 16, "method": method,
                "horizon": .025, "newton_tol": 1e-8, "dt0": .01}
        problem = replay.build(cell, 61)
        horizon = float(cell["horizon"])
        arm = replay.candidate(problem, cell, "M")
        answer = jax.block_until_ready(replay.integrate(problem, cell, arm, horizon))
        ordinary = stats(answer, horizon)
        records, recorder = replay.record(problem, cell, 8)
        assert ordinary["complete"] and recorder["counts"]["complete"]
        assert all(ordinary[k] == recorder["counts"][k] for k in ("attempts","accepted"))
        first, programs, errors = replay.inspect_replays(problem, cell, records, ("M","L3"))
        assert not errors, (method, errors)
        common = [j for j in range(len(records)) if all(first[k][j][2] for k in first)]
        measured = replay.replay_times(records, common, programs, 2)
        assert len(measured)==2 and all(r["backend_compiles"]==0 for v in measured.values() for r in v)
        full = {}
        for name in ("M","L3"):
            variant = replay.candidate(problem, cell, name)
            _, warm = replay.timed_call(lambda: replay.integrate(problem, cell, variant, horizon/10))
            out, second = replay.timed_call(lambda: replay.integrate(problem, cell, variant, horizon))
            assert second["backend_compiles"]==0 and stats(out, horizon)["complete"]
            full[name] = {"warm_compiles": warm["backend_compiles"], "timed_compiles": second["backend_compiles"]}
        output.append({"method": method, "attempts": ordinary["attempts"], "accepted": ordinary["accepted"],
                       "recording_matches": True, "replay_matches": len(records), "replay_mismatches": 0,
                       "common_solves": len(common), "timed_full": full,
                       "timed_scan_max_compiles": max(r["backend_compiles"] for v in measured.values() for r in v),
                       "timed_scan_median_seconds": {k: median(r["seconds"] for r in v) for k,v in measured.items()}})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    checks = {"dense": dense_checks(), "replay": replay_checks()}
    args.output.mkdir()
    data = json.dumps(checks, indent=2, allow_nan=False)
    (args.output / "checks.json").write_text(data + "\n")
    seal_artifact(args.output)
    print(data)


if __name__ == "__main__":
    main()
