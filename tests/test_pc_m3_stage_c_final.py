"""Check the reusable GMRES basis across multiple restart cycles."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from benchmarks.pc_m3_complete_gmres import complete_cycle, gmres_solve
from benchmarks.pc_m3_stage_a import with_globals
from moljax.core.newton_krylov import _gmres_solve


@pytest.mark.parametrize("left_preconditioned", [False, True])
def test_basis_is_reused_without_changing_restart_counts(left_preconditioned):
    jax.config.update("jax_enable_x64", True)
    n = 24
    diagonal = jnp.geomspace(0.01, 100.0, n)
    matrix = jnp.diag(diagonal) + jnp.diag(jnp.full(n - 1, 0.1), 1)
    b = jnp.linspace(0.5, 1.5, n)
    x0 = jnp.zeros_like(b)

    def apply(v):
        return matrix @ v

    def scale(v):
        return v / jnp.sqrt(diagonal)

    inverse = scale if left_preconditioned else None
    _, k_core = _gmres_solve(apply, b, x0, 0.0, 24, 8, inverse)

    def fresh_cycle(op, residual, x, m, tol_abs, basis, **kwargs):
        return complete_cycle(op, residual, x, m, tol_abs, jnp.full_like(basis, jnp.nan), **kwargs)

    # Reference the same arithmetic with a new, poisoned basis on every
    # restart. Reuse must give the same result and must not read stale rows.
    fresh_solve = with_globals(gmres_solve, complete_cycle=fresh_cycle)
    expected, k_fresh = fresh_solve(apply, b, x0, 0.0, 24, 8, inverse)
    actual, k, jvps, applies, cycles, exhausted = gmres_solve(
        apply, b, x0, 0.0, 24, 8, inverse, return_work=True
    )
    assert int(k) == int(k_core) == int(k_fresh) == 24
    assert (int(cycles), bool(exhausted)) == (3, True)
    assert int(jvps) == 28
    assert int(applies) == (29 if left_preconditioned else 0)
    assert np.isfinite(actual).all()
    np.testing.assert_array_equal(actual, expected)
