"""Verify the ghost measurement on a small block-triangular operator."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from benchmarks import ghost_matched_interior as ghost


@pytest.fixture(autouse=True)
def x64():
    old = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.clear_caches()
        jax.config.update("jax_enable_x64", old)


def test_padded_and_interior_stopping_tests(monkeypatch):
    matrix = jnp.array([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [4.0, -2.0, 1.0]])
    rhs = jnp.array([1.0, 2.0, 1e7])

    def action(x):
        return matrix @ x

    blocks = ghost.p0.Blocks(np.array([0, 1]), np.array([2]), 3)
    context = SimpleNamespace(
        baseline_action=action, product=action, diffusion=lambda x: x, rhs=lambda: rhs, blocks=blocks,
    )
    rng = np.random.default_rng(42)
    assert ghost.structure(action, blocks, rng)["passed"]
    bad = matrix.at[0, 2].set(1.0)
    assert not ghost.structure(lambda x: bad @ x, blocks, rng)["passed"]

    monkeypatch.setattr(ghost, "SETTINGS", {"U": (3, 3)})
    record = ghost.measurements(context)
    solves = {row["arm"]: row for row in record["solves"]}
    assert record["reference"]["reached"]
    assert solves["S0"]["reached"] and solves["S0"]["iterations"] == 1
    assert solves["S0"]["interior_relative_residual"] > ghost.TOL
    for arm in ("S1", "S2", "S3"):
        assert solves[arm]["reached"]
        assert solves[arm]["interior_relative_residual"] <= ghost.TOL
        assert solves[arm]["interior_relative_forward_error"] <= ghost.TOL
    assert solves["S3"]["iterations"] == 2
