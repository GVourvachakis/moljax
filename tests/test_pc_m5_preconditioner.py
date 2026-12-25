import json
from itertools import product
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from benchmarks.pc_c1_problem import FIELDS, Problem
from benchmarks.pc_m5_preconditioner import (
    MeanField,
    PreparedInverse,
    guarded_inverse,
    mean_block,
    modal_inverse,
    modal_matrices,
)
from moljax.core.preconditioners import PrecondContext


@pytest.fixture
def float64():
    previous = jax.config.x64_enabled
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", previous)


def test_modal_inverse_matches_dense_periodic_solve_and_passes_through_ghosts(float64):
    problem = Problem(4)
    grid = problem.grid
    step = 0.06
    diffusion = np.array([1.0, 40.0])
    block = np.array([[-7.0, 2190.0], [-990.0, -2190.0]])
    symbol = problem.preconditioner.fft_cache.laplacian_symbol[:, :3]
    matrices, count = modal_inverse(jnp.asarray(block), symbol, jnp.asarray(diffusion), step, 4)
    assert int(count) == 0
    field = np.random.default_rng(42).standard_normal((4, 4, 2))
    data = {name: jnp.pad(jnp.asarray(field[..., i]), 1, constant_values=i + 3.0)
            for i, name in enumerate(FIELDS)}
    solve = PreparedInverse(matrices, count)
    actual = solve.apply(data, PrecondContext(grid, step, problem.model.params))
    columns = np.eye(16).reshape(4, 4, 16)
    lap = sum(np.roll(columns, direction, axis) - columns for direction, axis in product((-1, 1), (0, 1)))
    lap = lap.reshape(16, 16) / grid.dx**2
    dense = np.eye(32) - step * (np.kron(lap, np.diag(diffusion)) + np.kron(np.eye(16), block))
    expected = np.linalg.solve(dense, field.reshape(-1)).reshape(4, 4, 2)
    np.testing.assert_allclose(problem.stack(actual), expected, atol=1e-13, rtol=1e-12)
    mask = np.ones((6, 6), dtype=bool)
    mask[grid.interior_slice] = False
    for name in FIELDS:
        np.testing.assert_array_equal(actual[name][mask], data[name][mask])


def test_exact_inverse_at_a_homogeneous_state(float64):
    problem = Problem(4)
    values = {"u": jnp.ones((6, 6)), "v": jnp.full((6, 6), 0.9)}
    delta = problem.pad(jnp.asarray(np.random.default_rng(8).standard_normal((4, 4, 2))))
    h = 0.04
    jacobian_delta = jax.jvp(lambda y: problem.model.rhs(y, 0.0), (values,), (delta,))[1]
    rhs = jax.tree.map(lambda x, action: x - h * action, delta, jacobian_delta)
    actual = MeanField(problem).attempt(values).at(h).apply(rhs, PrecondContext(problem.grid, h, {}))
    np.testing.assert_allclose(problem.stack(actual), problem.stack(delta), atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("at_mean", (False, True))
def test_state_dependent_block_against_finite_differences(float64, at_mean):
    problem = Problem(4)
    fields = problem.stack(problem.y0)
    if at_mean:
        fields = jnp.broadcast_to(fields.mean(axis=(0, 1)), fields.shape)
    epsilon = 1e-6
    columns = []
    for direction in jnp.eye(2):
        diff = (problem.reaction(fields + epsilon * direction) - problem.reaction(fields - epsilon * direction))
        columns.append(diff.mean(axis=(0, 1)) / (2 * epsilon))
    expected = jnp.stack(columns, axis=-1)
    np.testing.assert_allclose(mean_block(problem, problem.y0, at_mean=at_mean),
                               expected, rtol=1e-8, atol=1e-8)


def test_singular_mode_falls_back_to_diffusion(float64):
    problem = Problem(4)
    inverse, count = modal_inverse(jnp.eye(2), problem.preconditioner.fft_cache.laplacian_symbol[:, :3],
                                  jnp.array((1.0, 40.0)), 1.0, 4)
    assert int(count) == 1
    np.testing.assert_array_equal(inverse[0, 0], np.eye(2))


def legacy_inverse(diffusion_blocks, modal):
    singular = jnp.linalg.svd(modal, compute_uv=False)
    fallback = singular[..., -1] < 1e-10 * jnp.maximum(1, singular[..., 0])
    safe = jnp.where(fallback[..., None, None], diffusion_blocks, modal)
    return jnp.linalg.solve(safe, jnp.broadcast_to(jnp.eye(2), safe.shape)), fallback


@pytest.mark.parametrize("size", (64, 128))
def test_closed_form_matches_legacy_over_visited_step_samples(float64, size):
    data = json.loads((Path(__file__).parent / "fixtures/pc_m5_inverse_steps.json").read_text())
    problem = Problem(size, 42)
    attempt = MeanField(problem).attempt(problem.y0)
    for steps in data[str(size)]["steps"].values():
        for step in steps:
            matrices = modal_matrices(attempt.block, attempt.symbol, attempt.diffusion, step)
            actual, mask = guarded_inverse(*matrices)
            expected, legacy_mask = legacy_inverse(*matrices)
            np.testing.assert_array_equal(mask, legacy_mask)
            assert float(jnp.max(jnp.abs(actual - expected))) <= 1e-12 * float(jnp.max(jnp.abs(expected)))

    matrices = modal_matrices(jnp.eye(2), attempt.symbol, attempt.diffusion, 1.0)
    actual, mask = guarded_inverse(*matrices)
    expected, legacy_mask = legacy_inverse(*matrices)
    np.testing.assert_array_equal(mask, legacy_mask)
    assert int(mask.sum()) == 1
    np.testing.assert_array_equal(actual[0, 0], expected[0, 0])
