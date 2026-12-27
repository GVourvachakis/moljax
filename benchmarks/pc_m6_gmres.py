"""GMRES growth kernels copied from the basis-growth study at 5623397."""

import inspect
from functools import lru_cache
from textwrap import indent

import jax.numpy as jnp
from jax import lax

from benchmarks.pc_c1_observer import check_core
from moljax.core import newton_krylov as nk

SOURCE_COMMIT = "5623397736025f353b412ad3d26cf1336a8506f1"

check_core()


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Missing or duplicate core source anchor {old!r}")
    return source.replace(old, new)


def section(source, first, last=None):
    for anchor in (first,) if last is None else (first, last):
        replace_once(source, anchor, anchor)
    return source[source.index(first):source.index(last) if last is not None else None]


def clone(function, edits=(), **bindings):
    source = inspect.getsource(function)
    for old, new in edits:
        source = replace_once(source, old, new)
    namespace = function.__globals__ | bindings
    exec(compile(source, f"<basis growth {function.__name__}>", "exec"), namespace)
    return namespace[function.__name__]


def core_cycle_parts():
    source = inspect.getsource(nk._gmres_cycle)
    return (
        section(source, "    beta = jnp.linalg.norm(r0)", "    index = jnp.arange(m + 1)"),
        section(source, "    def body(state):", "    V, H, _, g, k = lax.while_loop("),
        section(source, "    # Solve the k-by-k triangular system"),
    )


@lru_cache(maxsize=2)
def cycle_kernels(track_history):
    """Reuse the pinned CGS2 loop body byte for byte."""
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
        return (k < limit) & (jnp.abs(g[k]) > tol_abs)

"""
    source += body
    if track_history:
        source += """    if history is None:
        beta = jnp.abs(state[3][0])
        history = jnp.zeros((m + 1,), dtype=beta.dtype).at[0].set(beta)

    def traced_body(carry):
        state, history = carry
        state = body(state)
        g, k = state[3:]
        return state, history.at[k].set(jnp.abs(g[k]))

    return lax.while_loop(lambda carry: cond(carry[0]), traced_body, (state, history))
"""
    else:
        source += "    return lax.while_loop(cond, body, state), None\n"
    source += """
def finish(x0, m, state):
    V, H, _, g, k = state
    dtype = V.dtype
""" + finish
    namespace = nk._gmres_cycle.__globals__.copy()
    exec(compile(source, "<basis growth pinned cycle>", "exec"), namespace)
    return namespace["segment"], namespace["finish"]


def extend_cycle(segment, op, residual, first, history, restart, budget, tol_abs, remaining):
    V, H, Q, g, k = first
    extra = budget - restart
    expanded = (
        jnp.pad(V, ((0, extra), (0, 0))),
        jnp.pad(H, ((0, extra), (0, extra))),
        jnp.eye(budget + 1, dtype=Q.dtype).at[:restart + 1, :restart + 1].set(Q),
        jnp.pad(g, (0, extra)),
        k,
    )
    trace = jnp.pad(history, (0, extra)) if history is not None else None
    return segment(op, residual, budget, tol_abs, remaining, expanded, trace)


def grow_cycle(op, residual, x0, restart, budget, tol_abs, remaining, *, trace=False):
    segment, finish = cycle_kernels(trace)
    first, history = segment(op, residual, restart, tol_abs, jnp.minimum(restart, remaining))
    extra = budget - restart

    def grow():
        state, history_grown = extend_cycle(
            segment, op, residual, first, history, restart, budget, tol_abs, remaining
        )
        x, k = finish(x0, budget, state)
        return x, k, jnp.int32(1), k - restart, history_grown

    def short():
        x, k = finish(x0, restart, first)
        return x, k, jnp.int32(0), jnp.int32(0), jnp.pad(history, (0, extra)) if trace else None

    g, k = first[3:]
    return lax.cond((k == restart) & (jnp.abs(g[k]) > tol_abs) & (k < remaining), grow, short)


@lru_cache(maxsize=1)
def core_counted():
    return clone(nk._gmres_solve, (
        ("x, _, _, iters, _ = lax.while_loop", "x, _, res, iters, cycles = lax.while_loop"),
        ("return x, iters", """products = iters + 1 + cycles
    applies = products + 1 if M is not None else jnp.zeros_like(products)
    return x, iters, products, applies, cycles, (cycles == maxiter) & (res > tol_abs), jnp.int32(0), jnp.int32(0)"""),
    ))


def grow_solve(matvec, b, x0, tol, max_iters, restart=20, M=None, *, counted=False):
    if max_iters <= restart:
        fallback = core_counted() if counted else nk._gmres_solve
        return fallback(matvec, b, x0, tol, max_iters, restart, M)
    restart = max(1, min(max_iters, restart))
    op = matvec if M is None else lambda v: M(matvec(v))
    rhs = b if M is None else M(b)
    tol_abs = tol * jnp.linalg.norm(rhs)

    def cond(state):
        _, _, norm, k, _, _, _ = state
        return (k < max_iters) & (norm > tol_abs)

    def body(state):
        x, residual, _, k, cycles, grown, grown_iters = state
        x, used, growth, extra, _ = grow_cycle(
            op, residual, x, restart, max_iters, tol_abs, max_iters - k
        )
        residual = rhs - op(x)
        return x, residual, jnp.linalg.norm(residual), k + used, cycles + 1, grown + growth, grown_iters + extra

    residual = rhs - op(x0)
    zero = jnp.int32(0)
    init = (x0, residual, jnp.linalg.norm(residual), zero, zero, zero, zero)
    x, _, norm, iters, cycles, grown, grown_iters = lax.while_loop(cond, body, init)
    if not counted:
        return x, iters
    products = iters + 1 + cycles
    applies = products + 1 if M is not None else jnp.zeros_like(products)
    return x, iters, products, applies, cycles, (iters == max_iters) & (norm > tol_abs), grown, grown_iters
