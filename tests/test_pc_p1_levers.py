"""Dense checks of the reaction preconditioners and solver regressions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from benchmarks import gmres_basis_growth_gpu as gpu
from benchmarks import pc_p0_krylov_flags as p0
from benchmarks import pc_p1_levers as p1


@pytest.fixture(autouse=True)
def x64():
    original = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.clear_caches()
        jax.config.update("jax_enable_x64", original)


@pytest.mark.parametrize("method", ["cn", "be", "bdf2"])
def test_dense_reaction_inverse_and_preconditioned_actions(method):
    problem = gpu.Problem(gpu.CONFIGS[method == "bdf2"], 8)
    start, previous = (problem.initial_state(seed) for seed in (42, 43))
    sample = dict(
        start=start, previous=previous,
        record=dict(stage=method, t=0.01, h=0.0014, h_prev=0.001),
    )
    args = p0.replay_args(problem, sample)
    x, _ = p0.ravel_pytree(start)
    role = "auxiliary" if method == "be" else "primary"
    evaluate, product, inverse = p0.linear_system(problem, method, role, args, x)
    step = float(p0.method_factor(method, role, args[3], args[4]) * args[3])
    coord = p0.Blocks.from_state(start)
    u, v = [np.asarray(start[k])[1:-1, 1:-1] for k in ("u", "v")]
    # Construct the padded pointwise reaction matrix independently of the scatter.
    blocks = np.eye(2) - step * p0.reaction_jacobian(u, v, problem.model.params["gamma"])
    dense_r = np.eye(x.size)
    for indices, block in zip(coord.interior.reshape(2, -1).T, blocks.reshape(-1, 2, 2), strict=True):
        dense_r[np.ix_(indices, indices)] = block
    r_inverse = np.linalg.inv(dense_r)

    def dense_action(fn):
        return np.asarray(jax.jit(jax.vmap(fn, in_axes=1, out_axes=1))(jnp.eye(x.size)))

    react = dense_action(p1.reaction_inverse(problem, start, step))
    np.testing.assert_allclose(react, r_inverse, rtol=1e-12, atol=1e-12)
    d_inverse = dense_action(inverse)
    jacobian = np.asarray(jax.jit(jax.jacfwd(evaluate))(x))
    actions = p1.preconditioners(problem, start, step, inverse)
    for name, reference in (("PR1", r_inverse @ d_inverse), ("PR2", d_inverse @ r_inverse)):
        precond = actions[name]

        def applied(v, precond=precond):
            return precond(product(v))

        np.testing.assert_allclose(dense_action(applied), reference @ jacobian, rtol=1e-12, atol=1e-12)
        scale = float(1 / p0.nk.bdf2_alpha0(args[3], args[4])) if method == "bdf2" else 1.0
        identity = dense_action(precond)[np.ix_(coord.ghosts, coord.ghosts)]
        np.testing.assert_allclose(identity, scale * np.eye(coord.ghosts.size), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("kind", ["short", "real", "complex"])
def test_dr0_agrees_with_core_gmres_history(kind):
    n = 64
    rng = np.random.default_rng(20261212)
    rhs = rng.normal(size=n)
    if kind == "short":
        matrix = np.diag(np.linspace(1.0, 2.0, n))
    else:
        offdiag = -0.75
        if kind == "complex":
            offdiag += 0.08j
            rhs = rhs + 1j * rhs[::-1]
        matrix = np.eye(n) + np.diag(np.full(n - 1, offdiag), 1)
    device_matrix = jnp.asarray(matrix)

    def action(v):
        return device_matrix @ v

    gate = p1.dr0_gate(action, jnp.asarray(rhs))
    assert gate["passed"], {k: v for k, v in gate.items() if isinstance(v, (float, bool))}


def test_deflation_reduces_products_for_a_cluster_near_zero():
    diagonal = np.concatenate((np.array([0.001, 0.0015, 0.002, 0.003, 0.006]), np.linspace(0.7, 1.3, 95)))
    rng = np.random.default_rng(4243)
    rhs = rng.standard_normal(diagonal.size)

    def action(v):
        return diagonal * v

    baseline = p1.gmres_dr(action, rhs, retain=0, budget=600)
    deflated = p1.gmres_dr(action, rhs, retain=5, budget=600)
    assert baseline["converged"] and deflated["converged"]
    assert deflated["products"] < baseline["products"]
    assert 5 in deflated["retained_counts"]
    limited = p1.gmres_dr(action, rhs, retain=5, budget=50)
    assert limited["products"] <= 50


def test_population_bins_and_auc_with_ties():
    indices = [1, 1, 10, 100]
    stats = p1.population(indices, [False, True, False, True])
    populated = [r for r in stats["bins"] if r["attempts"]]
    assert [r["rate"] for r in populated] == [0.5, 0, 1]
    assert stats["auc"] == pytest.approx(0.625)
