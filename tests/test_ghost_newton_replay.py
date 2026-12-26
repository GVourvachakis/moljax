from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree

from benchmarks.ghost_newton_replay import (
    ARMS,
    SETTINGS,
    checkpoint,
    configured_norm,
    ghost_extrema,
    ghost_values,
    loading_distances,
    loading_identity,
    price_check,
    realize,
    solve,
    structure,
    system,
)
from moljax.core import Grid2D
from moljax.core.preconditioners import IdentityPreconditioner


class Periodic:
    params = {}
    grid = Grid2D.uniform(3, 3, 0.0, 1.0, 0.0, 1.0)

    def rhs(self, state, time):
        del time
        return {"u": -0.5 * jnp.pad(state["u"][self.grid.interior_slice], 1, mode="wrap")}


@pytest.fixture
def float64():
    previous = jax.config.x64_enabled
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", previous)


def test_ghost_extrema_include_the_magnitude_of_negative_entries():
    grid = Periodic.grid
    fields = {
        "u": jnp.ones((5, 5)).at[grid.interior_slice].set(500).at[0, 0].set(-3),
        "v": jnp.full((5, 5), -2.0).at[grid.interior_slice].set(-600).at[0, 1].set(-9),
    }
    stats = jax.tree.map(float, jax.jit(lambda y: ghost_extrema(y, grid))(fields))
    assert stats == {
        "ghost_maximum": 9.0, "ghost_signed_maximum": 1.0,
        "signed_by_field": {"u": {"minimum": -3.0, "maximum": 1.0},
                            "v": {"minimum": -9.0, "maximum": -2.0}},
    }


def test_padded_replay_arms_and_gate():
    problem = SimpleNamespace(model=Periodic(), grid=Periodic.grid, preconditioner=IdentityPreconditioner())
    y = {"u": jnp.arange(25, dtype=float).reshape(5, 5) / 25}
    previous = {"u": y["u"] + 0.06}
    args = y, previous, 0.0, 0.125, 0.25
    rng = np.random.default_rng(20261225)
    for stage, role in (("cn", "primary"), ("bdf2", "primary"), ("bdf2", "auxiliary")):
        assert structure(problem, stage, role, args, rng)["passed"]
        specs = {arm: system(problem, stage, role, args, arm) for arm in ARMS}
        candidate = jax.tree.map(lambda x: x + 0.1, y)
        residuals = {arm: spec.residual(candidate) for arm, spec in specs.items()}
        np.testing.assert_array_equal(residuals["N0"]["u"], residuals["N1"]["u"])
        np.testing.assert_array_equal(ghost_values(residuals["N2"], problem.grid), 0.0)
        for arm, spec in specs.items():
            value, unpack = ravel_pytree(residuals[arm])
            norm = configured_norm(unpack, problem.grid, arm)
            expected = residuals[arm]["u"]
            if arm in {"N1", "N2"}:
                expected = expected[problem.grid.interior_slice]
            np.testing.assert_allclose(norm(value), np.linalg.norm(expected))
            answer, products, _, _ = solve(problem, spec, args, SETTINGS["K0"], arm)
            assert int(products) >= int(answer.stats.lin_iters)


@pytest.mark.parametrize("change", ["h", "previous", None])
def test_loading_detects_the_wrong_step_or_previous_state(change, float64):
    problem = SimpleNamespace(model=Periodic(), grid=Periodic.grid)
    y = {"u": jnp.arange(25, dtype=float).reshape(5, 5) / 25}
    previous = {"u": y["u"] + 0.06}
    args = y, previous, 0.0, 0.125, 0.25
    spec = system(problem, "bdf2", "primary", args, "N0")
    stored = spec.start
    wrong = args
    if change == "h":
        wrong = y, previous, 0.0, 0.25, 0.25
    if change == "previous":
        wrong = y, {"u": previous["u"] + 0.04}, 0.0, 0.125, 0.25
    candidate = system(problem, "bdf2", "primary", wrong, "N0")
    distances = loading_distances(
        problem, "bdf2", "primary", args, candidate.start, stored,
        jax.tree.map(jnp.negative, candidate.residual(candidate.start)),
        jax.tree.map(jnp.negative, spec.residual(stored)), 1_310_720
    )
    assert all(value["passed"] for value in distances.values()) == (change is None)


def test_loading_rejects_the_wrong_attempt():
    row = dict(id=19, stage="cn", h=0.125, t=1.0)
    saved = dict(case="cn", attempt=19, cohort="A", stage="cn", h=0.125, t=1.0, matches=True)
    loading_identity("cn", 19, {"cohort": "A"}, row, saved)
    with pytest.raises(ValueError, match="Replay identifier mismatch"):
        loading_identity("cn", 19, {"cohort": "A"}, row, saved | {"attempt": 20})
    with pytest.raises(ValueError, match="Replay identifier mismatch"):
        loading_identity("cn", 19, {"cohort": "A"}, row | {"h": 0.25}, saved)


def test_realization_order_and_resume(tmp_path, float64):
    fields = {"v": jnp.full((2, 2), 8.0), "u": jnp.ones((2, 2))}
    args = fields, fields, 0.0, 0.1, 0.1
    assert realize(args, "bdf2", 0, 0) is args
    y, previous, *_ = realize(args, "bdf2", 0, 1)
    rng = np.random.default_rng([20261225, 0, 1])
    for state in (y, previous):
        for name in ("u", "v"):
            expected = fields[name] * (1 + 2 ** -52 * rng.integers(-1, 2, (2, 2)))
            np.testing.assert_array_equal(state[name], expected)
    key = dict(phase="measurement", attempt=19)
    path = tmp_path / "19.json"
    assert checkpoint(path, key, lambda: {"work": 1}) == {"work": 1}
    assert checkpoint(path, key, lambda: pytest.fail("A saved attempt was recomputed")) == {"work": 1}
    with pytest.raises(ValueError, match="Checkpoint identity mismatch"):
        checkpoint(path, key | {"attempt": 20}, lambda: pytest.fail("Identity was not checked"))


@pytest.mark.parametrize(("trial", "count", "passed"), [
    ((500, 300), 5, True), ((600, 500), 3, True), ((700, 600), 3, False),
])
def test_price_check(trial, count, passed):
    sampled = [dict(seconds=dict(zip(("all", "first_three"), trial, strict=True)))] * 2
    result = price_check(sampled, 40)
    assert (result["realization_count"], result["passed"]) == (count, passed)
