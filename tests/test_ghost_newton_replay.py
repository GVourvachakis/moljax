from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from benchmarks.ghost_newton_replay import (
    ARMS,
    SETTINGS,
    configured_norm,
    ghost_values,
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
