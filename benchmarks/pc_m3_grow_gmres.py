"""Grow a GMRES basis at the end of the pinned core's first segment."""

import inspect
from functools import lru_cache
from textwrap import indent

from jax import lax
from jax import numpy as jnp

from benchmarks import pc_m2_observer as obs
from moljax.core import newton_krylov as nk


def core_cycle_parts():
    """Extract the exact arithmetic of the source-pinned core cycle."""
    obs.check_core()
    source = inspect.getsource(nk._gmres_cycle)
    initial = source.index("    beta = jnp.linalg.norm(r0)")
    index = source.index("    index = jnp.arange(m + 1)")
    body = source.index("    def body(state):")
    loop = source.index("    V, H, _, g, k = lax.while_loop(")
    finish = source.index("    # Solve the k-by-k triangular system")
    return source[initial:index], source[body:loop], source[finish:]


@lru_cache(maxsize=2)
def cycle_kernels(track_history):
    initial, body, finish = core_cycle_parts()
    source = """def segment(matvec, r0, m, tol_abs, limit, state=None, history=None):
    dtype = r0.dtype
    index = jnp.arange(m + 1)
    if state is None:
"""
    source += indent(initial, "    ")
    source += """        state = V0, H0, Q0, g0, jnp.array(0, dtype=jnp.int32)

    def cond(state):
        _, _, _, g, k = state
        return jnp.logical_and(k < limit, jnp.abs(g[k]) > tol_abs)

"""
    source += body
    if track_history:
        source += """    if history is None:
        history = jnp.zeros((m + 1,), dtype=jnp.abs(state[3][0]).dtype).at[0].set(jnp.abs(state[3][0]))

    def traced_body(carry):
        state, history = carry
        state = body(state)
        g, k = state[3:]
        return state, history.at[k].set(jnp.abs(g[k]))

    return lax.while_loop(lambda carry: cond(carry[0]), traced_body, (state, history))
"""
    else:
        source += "    return lax.while_loop(cond, body, state), None\n"
    source += (
        """
def finish(x0, m, state):
    V, H, _, g, k = state
    dtype = V.dtype
"""
        + finish
    )
    namespace = nk._gmres_cycle.__globals__.copy()
    exec(compile(source, "<PC-M3 E core cycle>", "exec"), namespace)
    return namespace["segment"], namespace["finish"]


def grow_cycle(
    op, residual, x0, restart_used, max_iters, tol_abs, remaining, *, track_history=False
):
    segment, finish = cycle_kernels(track_history)
    first, history = segment(
        op, residual, restart_used, tol_abs, jnp.minimum(restart_used, remaining)
    )
    g, k = first[3:]
    extra = max_iters - restart_used

    def grow():
        V, H, Q, g, k = first
        expanded = (
            jnp.pad(V, ((0, extra), (0, 0))),
            jnp.pad(H, ((0, extra), (0, extra))),
            jnp.eye(max_iters + 1, dtype=Q.dtype).at[: restart_used + 1, : restart_used + 1].set(Q),
            jnp.pad(g, (0, extra)),
            k,
        )
        trace = jnp.pad(history, (0, extra)) if track_history else None
        state, trace = segment(op, residual, max_iters, tol_abs, remaining, expanded, trace)
        x, k = finish(x0, max_iters, state)
        return x, k, jnp.array(1, dtype=jnp.int32), trace

    def short():
        x, k = finish(x0, restart_used, first)
        trace = jnp.pad(history, (0, extra)) if track_history else None
        return x, k, jnp.array(0, dtype=jnp.int32), trace

    needs_growth = (k == restart_used) & (jnp.abs(g[k]) > tol_abs) & (k < remaining)
    return lax.cond(needs_growth, grow, short)


def _solve(matvec, b, x0, tol, max_iters, restart, M, *, observe):
    if max_iters <= restart:
        if observe:
            return (*obs.gmres_with_work()(matvec, b, x0, tol, max_iters, restart, M), jnp.int32(0))
        return nk._gmres_solve(matvec, b, x0, tol, max_iters, restart, M)

    restart_used = max(1, min(max_iters, restart))
    if M is None:
        op = matvec
        rhs = b
    else:

        def op(v):
            return M(matvec(v))

        rhs = M(b)
    tol_abs = tol * jnp.linalg.norm(rhs)

    def cond(state):
        _, _, norm, iterations, _, _ = state
        return (iterations < max_iters) & (norm > tol_abs)

    def body(state):
        x, residual, _, iterations, cycles, grown = state
        x, k, growth, _ = grow_cycle(
            op, residual, x, restart_used, max_iters, tol_abs, max_iters - iterations
        )
        residual = rhs - op(x)
        return x, residual, jnp.linalg.norm(residual), iterations + k, cycles + 1, grown + growth

    residual = rhs - op(x0)
    zero = jnp.array(0, dtype=jnp.int32)
    initial = (x0, residual, jnp.linalg.norm(residual), zero, zero, zero)
    x, _, norm, iterations, cycles, grown = lax.while_loop(cond, body, initial)
    if observe:
        products = iterations + 1 + cycles
        applies = products + 1 if M is not None else jnp.zeros_like(products)
        exhausted = (iterations == max_iters) & (norm > tol_abs)
        return x, iterations, products, applies, cycles, exhausted, grown
    return x, iterations


def gmres_solve(matvec, b, x0, tol, max_iters, restart=20, M=None):
    """Match the core interface and use at most the requested Krylov budget."""
    return _solve(matvec, b, x0, tol, max_iters, restart, M, observe=False)


def gmres_with_work(matvec, b, x0, tol, max_iters, restart=20, M=None):
    """Return core's work tuple followed by the number of cycles that grew."""
    return _solve(matvec, b, x0, tol, max_iters, restart, M, observe=True)
