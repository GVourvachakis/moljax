"""Single-jump GMRES growth from commit 4c901c2."""

import jax.numpy as jnp
from jax import lax

from moljax.core.newton_krylov import _gmres_finish, _gmres_initial, _gmres_segment


def _gmres_growing_solve(op, rhs, x0, tol_abs, restart, budget):
    """Continue the short cycle in a larger space only when it needs to grow."""
    extra = budget - restart

    def cond(state):
        _, _, res, used = state
        return (used < budget) & (res > tol_abs)

    def body(state):
        x, residual, _, used = state
        remaining = budget - used
        short = _gmres_segment(
            op, restart, tol_abs, jnp.minimum(restart, remaining), _gmres_initial(residual, restart)
        )
        V, H, Q, g, k = short

        def grow():
            expanded = (
                jnp.pad(V, ((0, extra), (0, 0))),
                jnp.pad(H, ((0, extra), (0, extra))),
                jnp.eye(budget + 1, dtype=Q.dtype).at[:restart + 1, :restart + 1].set(Q),
                jnp.pad(g, (0, extra)),
                k,
            )
            full = _gmres_segment(op, budget, tol_abs, remaining, expanded)
            return _gmres_finish(x, budget, full)

        def finish_short():
            return _gmres_finish(x, restart, short)

        should_grow = (k == restart) & (jnp.abs(g[k]) > tol_abs) & (k < remaining)
        x, k = lax.cond(should_grow, grow, finish_short)
        residual = rhs - op(x)
        return x, residual, jnp.linalg.norm(residual), used + k

    residual = rhs - op(x0)
    initial = (x0, residual, jnp.linalg.norm(residual), jnp.array(0, dtype=jnp.int32))
    x, _, _, used = lax.while_loop(cond, body, initial)
    return x, used
