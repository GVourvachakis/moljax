"""Dense and matrix-free checks for the experimental mean-field applies."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from benchmarks.pc_mean_field_study import Problem
from moljax.core.fft_nonperiodic import (
    laplacian_symbol_dirichlet,
    laplacian_symbol_neumann_cell,
)
from moljax.experimental import mean_field_preconditioner as mf

pytestmark = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="x64 study")


@pytest.mark.parametrize("name", ["hopf", "schnakenberg"])
def test_locality_and_jvp_blocks(name):
    p = Problem(name, 8, "periodic")
    u = p.stack(p.y0)
    jacobian = np.array(jax.jacfwd(p.reaction)(u)).reshape(64, 2, 64, 2)
    extracted = mf.pointwise_reaction_blocks(p.reaction, u)
    np.testing.assert_array_equal(jacobian[np.arange(64), :, np.arange(64), :], extracted)
    jacobian[np.arange(64), :, np.arange(64), :] = 0
    assert np.count_nonzero(jacobian) == 0


def dense(action, shape):
    n = np.prod(shape)
    vectors = jnp.eye(n).reshape(n, *shape)
    return np.asarray(jax.vmap(action)(vectors)).reshape(n, n).T


@pytest.mark.parametrize("kind", ["periodic", "dct"])
def test_homogeneous_matrix_and_gmres(kind):
    p = Problem("turing", 8, kind)
    u = p.steady
    gh = 0.3
    blocks = p.blocks(u)
    data = mf.prepare(blocks, p.symbol, p.diffusion, gh, kind=kind)

    def action(v):
        return p.assemble(v, blocks, gh)

    def inv(v):
        return mf.apply(v, data, method="mean_field", kind=kind)

    A, Pinv = dense(action, u.shape), dense(inv, u.shape)
    assert np.linalg.norm(A - np.linalg.inv(Pinv)) <= 1e-12 * np.linalg.norm(A)
    b = jax.random.normal(jax.random.PRNGKey(42), (u.size,), dtype=u.dtype)
    stats = mf.right_gmres(
        lambda x: action(x.reshape(u.shape)).ravel(),
        lambda y: inv(y.reshape(u.shape)).ravel(),
        b,
    )
    assert stats["converged"] and stats["iterations"] == 1
    assert stats["physical_relative_residual"] < 1e-12


def test_circulant_optimality():
    p = Problem("hopf", 8, "periodic")
    u = p.stack(p.y0)
    gh = 0.3
    blocks = p.blocks(u)
    data = mf.prepare(blocks, p.symbol, p.diffusion, gh)
    A = dense(lambda x: p.assemble(x, blocks, gh), u.shape)
    P = np.linalg.inv(dense(lambda x: mf.apply(x, data, method="mean_field"), u.shape))
    rng = np.random.default_rng(42)
    minimum = np.linalg.norm(A - P)
    for i in range(20):
        kernel = rng.normal(size=(8, 8, 2, 2)) * 10 ** (-i % 8 - 7)
        C = np.stack(
            [np.roll(kernel, (y, x), axis=(0, 1)) for y, x in np.ndindex(8, 8)],
            axis=3,
        ).reshape(A.shape)
        assert minimum <= np.linalg.norm(A - P - C) + 1e-14


@pytest.mark.parametrize("kind", ["dct", "dst"])
def test_trig_projection(kind):
    n, m = 5, 6
    rng = np.random.default_rng(42)
    blocks = jnp.asarray(rng.normal(size=(n, m, 2, 2)))
    j, k = np.arange(n)[:, None], np.arange(n)[None, :]
    j2, q = np.arange(m)[:, None], np.arange(m)[None, :]
    if kind == "dct":
        Qn = np.cos(np.pi * (j + 0.5) * k / n) * np.sqrt((2 - (k == 0)) / n)
        Qm = np.cos(np.pi * (j2 + 0.5) * q / m) * np.sqrt((2 - (q == 0)) / m)
        symbol = laplacian_symbol_neumann_cell
    else:
        Qn = np.sin(np.pi * (j + 1) * (k + 1) / (n + 1)) * np.sqrt(2 / (n + 1))
        Qm = np.sin(np.pi * (j2 + 1) * (q + 1) / (m + 1)) * np.sqrt(2 / (m + 1))
        symbol = laplacian_symbol_dirichlet
    Q = np.kron(Qn, Qm)
    expected = np.einsum("jk,jab->kab", Q**2, blocks.reshape(n * m, 2, 2))
    np.testing.assert_allclose(
        mf.trig_reaction_means(blocks, kind).reshape(expected.shape), expected, rtol=0, atol=1e-14
    )
    spectrum = symbol(n, 1.0)[:, None] + symbol(m, 1.0)[None, :]
    B = np.kron(Q, np.eye(2))
    dd = np.array([0.1, 0.5])
    h = 0.2
    R = np.asarray(jax.scipy.linalg.block_diag(*blocks.reshape(n * m, 2, 2)))
    A = np.eye(n * m * 2) - h * (B @ np.diag((spectrum[..., None] * dd).ravel()) @ B.T + R)
    Ahat = (B.T @ A @ B).reshape(n * m, 2, n * m, 2)
    diagonal = jax.scipy.linalg.block_diag(*Ahat[np.arange(n * m), :, np.arange(n * m), :])
    P = B @ diagonal @ B.T
    data = mf.prepare(blocks, spectrum, jnp.asarray(dd), h, kind=kind)
    actual = dense(lambda x: mf.apply(x, data, method="mean_field", kind=kind), (n, m, 2))
    np.testing.assert_allclose(actual, np.linalg.inv(P), rtol=0, atol=1e-14)


def test_right_residual_at_convergence_and_cap():
    A = jnp.array([[2.0, -0.5, 0.25], [0.1, 3.0, 0.75], [-0.2, 0.1, 5.0]])
    b = jnp.array([2.0, -0.125, 0.375])
    p = jnp.array([1.0, 0.25, 0.5])
    for cap in (1, 3):
        stats = mf.right_gmres(lambda x: A @ x, lambda y: p * y, b, cap=cap)
        assert stats["iterations"] == cap
        assert stats["physical_converged"] == (cap == 3)
        assert abs(stats["final_relative_residual"] - stats["physical_relative_residual"]) < 1e-14


@pytest.mark.parametrize("kind", ["periodic", "dct", "dst"])
def test_jit_and_batch(kind):
    p = Problem("turing", 8, kind if kind != "dst" else "dct")
    u = p.stack(p.y0)
    data = mf.prepare(p.blocks(u), p.symbol, p.diffusion, 0.04, kind=kind)
    rhs = jnp.stack([u, 2 * u])
    for method in mf.METHODS:

        def invert(x, method=method):
            return mf.apply(x, data, method=method, kind=kind)

        actual = jax.jit(jax.vmap(invert))(rhs)
        assert np.isfinite(actual).all()
        np.testing.assert_allclose(actual[0], invert(u), rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(actual[1], 2 * invert(u), rtol=1e-14, atol=1e-14)


def test_sparse_recorder_matches_accepted_history():
    from unittest.mock import patch

    from benchmarks.pc_mean_field_study import AcceptedSamples
    from moljax.core import stepping
    from moljax.core.dt_policy import PIDParams

    p = Problem("hopf", 8, "periodic")
    pid = PIDParams(rtol=1e-4, atol=1e-6)

    def run(save_every):
        return jax.block_until_ready(
            stepping.adaptive_integrate(
                p.model,
                p.y0,
                0.0,
                0.15,
                0.01,
                method=stepping.IntegratorType.BDF2,
                max_steps=100,
                save_every=save_every,
                pid_params=pid,
                preconditioner=p.preconditioner,
            )
        )

    full = run(1)
    indices = np.array([1, 2, int(full.n_accepted)])
    with patch.object(stepping, "lax", AcceptedSamples(p, indices)):
        sampled = run(10)
    assert int(full.n_accepted) == int(sampled.n_accepted)
    assert int(full.n_rejected) == int(sampled.n_rejected)
    np.testing.assert_array_equal(p.stack(sampled.y_final), p.stack(full.y_final))
    np.testing.assert_array_equal(sampled.t_history[:3], full.t_history[indices])
    np.testing.assert_array_equal(sampled.dt_history[:3], full.dt_history[indices - 1])
    for name in ("u", "v"):
        np.testing.assert_array_equal(sampled.y_history[name][:3], full.y_history[name][indices])
        np.testing.assert_array_equal(
            sampled.y_history[name][3:6], full.y_history[name][indices - 1]
        )


def test_budget_uses_preregistered_drop_order_and_unpriced_subtotal():
    from benchmarks.pc_mean_field_study import MEASURE_LIMIT, budget_plan

    rows = [
        {"system": system, "N": n, "basis": "periodic", "rtol": rtol, "states": 20}
        for system, n in (("hopf", 64), ("gray_scott", 128))
        for rtol in (1e-4, 1e-6)
    ]
    prices = {
        tag: {"low_seconds": 200.0, "high_seconds": 200.0}
        for tag in ("hopf/64/periodic", "gray_scott/128/periodic")
    }
    plan = budget_plan(rows, prices, {})
    assert plan["drops"] == [["gray_scott", 128], ["tight", 0]]
    assert plan["predicted_seconds"] == [100_000, 50_000, 26_000]
    assert plan["predicted_seconds"][-1] > MEASURE_LIMIT
    assert "turing/64/dct" in plan["unpriced_grids"]
