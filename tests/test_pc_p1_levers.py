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
    assert limited["arnoldi_products"] <= 50


def test_population_bins_and_auc_with_ties():
    indices = [1, 1, 10, 100]
    stats = p1.population(indices, [False, True, False, True])
    populated = [r for r in stats["bins"] if r["attempts"]]
    assert [r["rate"] for r in populated] == [0.5, 0, 1]
    assert stats["auc"] == pytest.approx(0.625)


def _ghost_structure_fixture():
    n = 48
    rng = np.random.default_rng(4137)
    interior = np.eye(n) - 0.93 * np.eye(n, k=1)
    matrix = np.block([[interior, np.zeros((n, n))], [1000 * np.eye(n), np.eye(n)]])
    rhs = np.r_[5e-4 * rng.standard_normal(n), rng.standard_normal(n)]
    assert np.linalg.cond(matrix) < 1e8
    return matrix, jnp.asarray(rhs)


def _ghost_core_reference(matrix, rhs):
    device = jnp.asarray(matrix)

    def action(v):
        return device @ v

    return p1.traced_s20(action, rhs), p1.core_solver(action, None, "S20")(rhs)


def test_dr0_large_norm_with_product_rounding():
    matrix, rhs = _ghost_structure_fixture()
    core, counted = _ghost_core_reference(matrix, rhs)
    rng = np.random.default_rng(441)
    eps = np.finfo(float).eps

    def action(v):
        return (matrix @ v) * (1 + eps * rng.uniform(-1, 1))

    trial = p1.gmres_dr(action, rhs, retain=0)
    gate = p1.dr0_criterion(core, counted, trial)
    assert core["history"][1] < 0.5
    assert gate["decision_equal"]
    assert gate["history_ratio"] <= 10_000
    assert gate["passed"], gate["history_ratio"]
    print(f"large-norm fixture: v0 relative metric {gate['history_max_relative']:.8g}, "
          f"v1 ratio {gate['history_ratio']:.8g}")


def test_dr0_rejects_planted_restart_product_error():
    matrix, rhs = _ghost_structure_fixture()
    core, counted = _ghost_core_reference(matrix, rhs)
    call_index = 0

    def action(v):
        nonlocal call_index
        result = matrix @ v
        if call_index in (21, 42):
            result *= 1 + 1e-5
        call_index += 1
        return result

    assert core["history"][20] > 1e-2
    trial = p1.gmres_dr(action, rhs, retain=0)
    gate = p1.dr0_criterion(core, counted, trial)
    assert call_index >= 43
    assert not gate["passed"]
    assert not gate["tie"]
    assert gate["history_ratio"] > 10_000
    print(f"planted restart-product error: v1 ratio {gate['history_ratio']:.8g}")


def _bidiagonal_fixture():
    diagonal = np.r_[[0.05, 0.08, 0.1, 0.15, 0.2], np.linspace(0.7, 1.3, 295)]
    matrix = np.diag(diagonal) + 0.3 * np.eye(diagonal.size, k=1)
    rhs = np.random.default_rng(4243).standard_normal(diagonal.size)

    def action(v):
        return matrix @ v

    return action, rhs


def test_dr_cycle_consistency_on_nonnormal_fixture():
    action, rhs = _bidiagonal_fixture()
    baseline = p1.gmres_dr(action, rhs, retain=0, budget=400)
    trial = p1.gmres_dr(action, rhs, retain=10, budget=50)
    assert baseline["converged"] and trial["converged"]
    assert trial["arnoldi_products"] < baseline["arnoldi_products"]
    assert trial["consistency_max_ratio"] <= 1000
    assert trial["arnoldi_products"] <= 50
    assert trial["residual_products"] == trial["cycles"]
    assert trial["products"] == trial["arnoldi_products"] + trial["residual_products"]
    assert trial["within_budget"] == (trial["converged"] and trial["arnoldi_products"] <= 50)
    print(f"DR0: {baseline['arnoldi_products']} Arnoldi products, ratio "
          f"{baseline['consistency_max_ratio']:.8g}. "
          f"DR: {trial['arnoldi_products']} Arnoldi products, ratio "
          f"{trial['consistency_max_ratio']:.8g}.")


def test_dr_cycle_consistency_detects_broken_restart(monkeypatch):
    action, rhs = _bidiagonal_fixture()
    original = p1.restarted_basis

    def scaled_restart(residual, retained, m):
        basis, raw, g, rotated, rotations, kept = original(residual, retained, m)
        if kept:
            raw[:kept + 1, :kept] *= 1.01
            q, r = np.linalg.qr(raw[:kept + 1, :kept], mode="complete")
            rotations[:kept + 1, :kept + 1] = q.conj().T
            rotated[:kept + 1, :kept] = r
            g[:kept + 1] = q.conj().T @ (basis[:kept + 1].conj() @ residual)
        return basis, raw, g, rotated, rotations, kept

    monkeypatch.setattr(p1, "restarted_basis", scaled_restart)
    trial = p1.gmres_dr(action, rhs, retain=10, budget=50)
    assert trial["consistency_max_ratio"] > 1000
    print(f"scaled restart-projection ratio {trial['consistency_max_ratio']:.8g}")


@pytest.mark.parametrize(("size", "within_budget"), [(50, True), (51, False)])
def test_su_uses_the_registered_budget(size, within_budget):
    # The cyclic shift reaches the first RHS component again after size products.
    rhs = jnp.zeros(size).at[0].set(1.0)
    solve = p1.core_solver(lambda vector: jnp.roll(vector, 1), None, "SU")
    row = solve(rhs)
    assert row["converged"]
    assert row["arnoldi_products"] == size
    assert row["within_budget"] is within_budget


def test_dr_exhausts_only_arnoldi_budget():
    action, rhs = _bidiagonal_fixture()
    trial = p1.gmres_dr(action, rhs, retain=10, budget=21)
    assert trial["arnoldi_products"] == 21
    assert trial["residual_products"] == trial["cycles"] == 2
    assert trial["products"] == 23
    assert trial["budget_exhausted"]
    assert not trial["within_budget"]
