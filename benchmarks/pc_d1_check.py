"""Hosted validation of PC-D1's linear readings and attempt cap."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy import linalg

from benchmarks import pc_d1_run as bench
from benchmarks.pc_c1_stage1_artifact import seal_artifact
from moljax.core import newton_krylov as nk
from moljax.core.preconditioners import PrecondContext


def dense(system, diffusivities, spacing):
    ny, nx = system.shape

    def axis(n, step):
        eye = np.eye(n)
        return (np.roll(eye, 1, 0) + np.roll(eye, -1, 0) - 2*eye) / step**2

    lap = np.kron(axis(ny, spacing[0]), np.eye(nx)) + np.kron(np.eye(ny), axis(nx, spacing[1]))
    local = np.block([[np.diag(system.R[i, j].ravel()) for j in range(system.fields)]
                      for i in range(system.fields)])
    diff = np.eye(system.size) - system.c * np.kron(np.diag(diffusivities), lap)
    reaction = system.R.mean((2, 3))
    mean_field = diff - system.c * np.kron(reaction, np.eye(ny * nx))
    j = diff - system.c * local
    return {arm: linalg.solve(p, j) for arm, p in zip(bench.ARMS, (diff, mean_field), strict=True)}


def relative(a, b):
    return float(np.linalg.norm(a-b) / max(np.linalg.norm(b), np.finfo(float).tiny))


def interior(problem, state):
    return np.stack([np.asarray(state[f][problem.model.grid.interior_slice]) for f in sorted(state)])


def dense_checks():
    rows = []
    rng = np.random.RandomState(101)
    for problem_name in ("schnakenberg", "three-field-brusselator"):
        problem = bench.build({"problem": problem_name, "size": 16, "seed": 61})
        x = interior(problem, problem.y0)
        system = bench.system_builder(problem)(x, 0.012)
        ds = [problem.model.params["D" + f] for f in sorted(problem.y0)]
        grid = problem.model.grid
        matrix = dense(system, ds, (grid.dy, grid.dx))
        vector = rng.randn(system.size)
        for arm, a in matrix.items():
            direct = relative(system.apply(vector, arm), a @ vector)
            transpose = relative(system.apply_transpose(vector, arm), a.T @ vector)
            value, pairs = system.smallest_symmetric_eigenvalue(arm)
            exact = float(linalg.eigvalsh((a + a.T) / 2, subset_by_index=[0, 0])[0])
            assert max(direct, transpose) < 1e-10
            assert abs(value - exact) <= 1e-3 * max(1, abs(exact))
            rows.append({"problem": problem_name, "arm": arm, "A_relative": direct,
                         "transpose_relative": transpose, "nu": value, "dense_nu": exact,
                         "nu_absolute_error": abs(value - exact), "pairs": pairs})
    return rows


def jvp_checks():
    results = []
    for method, name in (("cn", "schnakenberg"), ("bdf2", "three-field-brusselator")):
        problem = bench.build({"problem": name, "size": 16, "seed": 61})
        model, state = problem.model, problem.y0
        fields = sorted(state)
        dt, previous = 0.016, 0.012
        alpha = float(nk.bdf2_alpha0(dt, previous)) if method == "bdf2" else 1.0
        c = dt / alpha if method == "bdf2" else dt / 2
        residual = (nk.create_bdf2_residual(model, state, state, dt, dt, previous) if method == "bdf2"
                    else nk.create_implicit_residual(model, state, dt, dt, method="cn"))
        vec = np.random.RandomState(107).randn(len(fields), 16, 16)
        tangent = {f: jnp.zeros_like(state[f]).at[model.grid.interior_slice].set(v)
                   for f, v in zip(fields, vec, strict=True)}
        _, product = jax.jvp(residual, (state,), (tangent,))
        context = PrecondContext(grid=model.grid, state=state, dt=c, params=model.params)
        system = bench.system_builder(problem)(interior(problem, state), c)
        for arm in bench.ARMS:
            inverse = problem.preconditioner(arm)
            prepare = getattr(inverse, "prepare", None)
            if prepare is not None:
                inverse = prepare(context)
            exact = interior(problem, inverse.apply(product, context)).ravel() / alpha
            error = relative(system.apply(vec.ravel(), arm), exact)
            assert error < 1e-10
            results.append({"method": method, "problem": name, "arm": arm, "relative": error})
    return results


def recorded_checks():
    cell = {"problem": "schnakenberg", "size": 16, "seed": 61, "method": "bdf2",
            "horizon": 0.03, "dt0": 0.01, "rtol": "1e-4", "newton_tol": 1e-8}
    problem = bench.build(cell)
    flags = []
    with bench.observe(problem, lambda active: flags.append(bool(active)), flags_only=True):
        counts = bench.counted(problem, cell, "mean-field", 150)
    recordings, _early, _counts, equal = bench.record(problem, cell, counts, flags, 1)
    assert equal and len(recordings) >= 10
    build = bench.system_builder(problem)
    grid = problem.model.grid
    ds = [problem.model.params["D" + f] for f in sorted(problem.y0)]
    cap = 50

    @jax.jit
    def core(a, b):
        return nk._gmres_solve(lambda x: a @ x, b, jnp.zeros_like(b), 1e-6, cap, restart=cap)[1]

    rows = []
    for r in recordings[:12]:
        system = build(r["state"], r["c"])
        matrices = dense(system, ds, (grid.dy, grid.dx))
        for arm in bench.ARMS:
            a = matrices[arm]
            trial, history = system.trial(r["rhs"], arm, cap=cap)
            preconditioned = system.precondition(r["rhs"], arm).ravel()
            actual = int(core(a, preconditioned))
            work = min(trial, cap)
            assert abs(work - actual) <= 1, (r["index"], arm, trial, actual)
            if work != actual:
                # The two implementations reduce in different orders.
                # A one-iteration difference needs a borderline residual.
                index = min(work, actual)
                value = history[index]
                assert abs(value / 1e-6 - 1) < 1e-5, (r["index"], arm, value)
            rows.append({"solve": r["index"], "kind": r["method"], "arm": arm, "trial": trial,
                         "trial_work": work, "core": actual,
                         "reason": "rounding at the relative stopping tolerance" if work != actual else None})
    assert len({r["solve"] for r in rows if r["trial_work"] == r["core"]}) >= 10
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    checks = {"dense": dense_checks(), "jvp": jvp_checks(), "gmres": recorded_checks()}
    config = {"problem": "schnakenberg", "size": 16, "seed": 61, "method": "cn", "horizon": 0.3,
              "dt0": 0.05, "rtol": "1e-6", "newton_tol": 1e-8}
    capped = bench.counted(bench.build(config), config, "FFT", 50, limit=3)
    assert capped["attempts"] == 3 and capped["rejected"] > 0 and not capped["complete"], capped
    checks["attempt_cap"] = capped
    args.output.mkdir()
    data = json.dumps(checks, indent=2, allow_nan=False)
    (args.output / "checks.json").write_text(data + "\n")
    seal_artifact(args.output)
    print(data)


if __name__ == "__main__":
    main()
