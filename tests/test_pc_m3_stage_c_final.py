"""Check the reusable GMRES basis across multiple restart cycles."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from benchmarks.pc_m3_complete_gmres import gmres_solve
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
    expected, k_core = _gmres_solve(apply, b, x0, 0.0, 24, 8, inverse)
    actual, k, jvps, applies, cycles, exhausted = gmres_solve(
        apply, b, x0, 0.0, 24, 8, inverse, return_work=True
    )
    assert int(k) == int(k_core) == 24
    assert (int(cycles), bool(exhausted)) == (3, True)
    assert int(jvps) == 28
    assert int(applies) == (29 if left_preconditioned else 0)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)
