"""Saved-attempt replay using the audited Newton arithmetic and SciPy sparse LU."""

from __future__ import annotations

from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from benchmarks import pc_m2_observer as obs
from benchmarks import pc_mean_field_analysis as mf
from moljax.core import newton_krylov as nk
from moljax.core import stepping as st


def stencil(n, dx, basis):
    diagonal = np.full(n, -2.0)
    if basis == "dct":
        diagonal[[0, -1]] = -1
    elif basis != "periodic":
        raise ValueError(f"unsupported basis: {basis}")
    diagonal_matrix = sparse.diags(
        (np.ones(n - 1), diagonal, np.ones(n - 1)), (-1, 0, 1), format="lil"
    )
    if basis == "periodic":
        diagonal_matrix[0, -1] = diagonal_matrix[-1, 0] = 1.0
    return diagonal_matrix.tocsc() / (dx * dx)


class SparseNewton:
    """Full padded Jacobian. Ghost reactions depend on the BC-mapped interior."""

    def __init__(self, problem, system):
        n = self.n = problem.shape[0]
        self.g = g = problem.grid.n_ghost
        self.width = w = n + 2 * g
        self.size = 2 * w * w
        if problem.shape != (n, n, 2):
            raise ValueError("two species on a square grid are required")
        unit = sparse.eye(n, format="csc")
        lx = stencil(n, problem.grid.dx, problem.kind)
        ly = stencil(n, problem.grid.dy, problem.kind)
        lap = sparse.kron(ly, unit, format="csc") + sparse.kron(unit, lx, format="csc")
        diff = sparse.kron(lap, sparse.diags(np.asarray(problem.diffusion)), format="coo")
        padded_ids = np.arange(self.size).reshape(2, w, w).transpose(1, 2, 0)
        interior_ids = padded_ids[g : g + n, g : g + n].reshape(-1)
        self.diff = sparse.csc_matrix(
            (diff.data, (interior_ids[diff.row], interior_ids[diff.col])),
            shape=(self.size, self.size),
        )
        self.identity = sparse.eye(self.size, format="csc")
        mode = "wrap" if problem.kind == "periodic" else "edge"
        self.nodes = np.pad(np.arange(n * n).reshape(n, n), g, mode=mode).ravel()
        mapped_ids = interior_ids.reshape(-1, 2)[self.nodes]
        self.row = np.repeat(padded_ids.reshape(-1, 2), 2, axis=1).ravel()
        self.col = np.tile(mapped_ids, (1, 2)).ravel()
        self.system = system

    def matrix(self, y, alpha, beta):
        padded_state = np.asarray(y).reshape(2, self.width, self.width).transpose(1, 2, 0)
        block = mf.reaction_blocks(
            self.system, padded_state[self.g : self.g + self.n, self.g : self.g + self.n]
        ).reshape(-1, 2, 2)
        reaction = sparse.csc_matrix(
            (block[self.nodes].ravel(), (self.row, self.col)), shape=self.diff.shape
        )
        mat = alpha * self.identity - beta * (self.diff + reaction)
        mat.eliminate_zeros()
        return mat

    def correction(self, y, b, alpha, beta):
        matrix = self.matrix(y, float(alpha), float(beta))
        try:
            result = splu(matrix).solve(np.asarray(b)).astype(b.dtype, copy=False)
        except (RuntimeError, ValueError) as err:
            raise RuntimeError("PC-M2 LU failure") from err
        if not np.all(np.isfinite(result)):
            raise RuntimeError("PC-M2 LU failure")
        return result


def first_system(problem, sample, method=None):
    """Primary (or explicitly requested BE) residual at the actual core predictor."""
    row = sample["record"]
    p = problem
    y = {k: jnp.asarray(v) for k, v in sample["start"].items()}
    previous = (
        {k: jnp.asarray(v) for k, v in sample["previous"].items()}
        if sample["previous"] is not None
        else y
    )
    t = jnp.asarray(row["t"], st._time_dtype())
    h = jnp.asarray(row["h"], p.model.dtype)
    old_h = jnp.asarray(row["h_prev"], p.model.dtype)
    stage = method or ("bdf2" if row["stage"] == "bdf2" else "cn")
    if stage == "bdf2":
        residual = nk.create_bdf2_residual(p.model, y, previous, t + h, h, old_h)
        x0 = st._bdf2_predictor(p.model, y, previous, h, old_h)
        alpha = nk.bdf2_alpha0(h, old_h)
        beta = h
    else:
        residual = nk.create_implicit_residual(p.model, y, t + h, h, stage)
        x0 = st._newton_start(p.model, y, t, h)
        alpha = jnp.asarray(1.0, p.model.dtype)
        beta = h / 2.0 if stage == "cn" else h
    return residual, x0, alpha, beta


@lru_cache(maxsize=8)
def _replayer(p, system, stage, params, oracle):
    comp = SparseNewton(p, system) if oracle else None

    # Keep effective and previous step sizes dynamic, as in the trajectory.
    @jax.jit
    def pair(y, previous, t, h, old_h):
        def step(core, alpha, beta):
            if not oracle:
                return obs.step_with_work(core, obs.newton_with_work())

            def solve(**kw):
                def correction(x, b):
                    return jax.pure_callback(
                        comp.correction, jax.ShapeDtypeStruct(b.shape, b.dtype), x, b, alpha, beta
                    )

                return obs.newton_with_work(exact=True)(**kw, linear_solver=correction)

            return obs.step_with_work(core, solve)

        be = step(st.be_step, 1.0, h)
        if stage == "bdf2_startup":
            auxiliary = be(p.model, y, t, h, p.preconditioner, params)
            primary = step(st.cn_step, 1.0, h / 2)(p.model, y, t, h, p.preconditioner, params)
        elif stage == "cn":
            primary = step(st.cn_step, 1.0, h / 2)(p.model, y, t, h, p.preconditioner, params)
            auxiliary = be(p.model, y, t, h, p.preconditioner, params)
        else:
            alpha = nk.bdf2_alpha0(h, old_h)
            primary = step(st.bdf2_step, alpha, h)(
                p.model, y, previous, t, h, old_h, p.preconditioner, params
            )
            auxiliary = be(p.model, y, t, h, p.preconditioner, params)
        return primary, auxiliary

    return pair


def replay(problem, system, sample, params, *, oracle=False):
    """Recreate the same pair of step functions. No controller is rerun."""
    p = problem
    row = sample["record"]
    y = {k: jnp.asarray(v) for k, v in sample["start"].items()}
    previous = (
        {k: jnp.asarray(v) for k, v in sample["previous"].items()}
        if sample["previous"] is not None
        else y
    )
    pair = _replayer(p, system, row["stage"], params, oracle)
    return jax.block_until_ready(
        pair(
            y,
            previous,
            jnp.asarray(row["t"], st._time_dtype()),
            jnp.asarray(row["h"], p.model.dtype),
            jnp.asarray(row["h_prev"], p.model.dtype),
        )
    )


def replay_check(sample, observed):
    checks = {}
    for kind, (y, stats, _) in zip(("primary", "auxiliary"), observed, strict=True):
        expected = sample["record"][f"{kind}_stats_sha256"]
        match = obs.digest(stats._asdict()) == expected
        checks[kind] = {
            "bitwise_result": obs.digest(y) == sample[f"{kind}_sha256"],
            "bitwise_stats": match,
        }
    return checks
