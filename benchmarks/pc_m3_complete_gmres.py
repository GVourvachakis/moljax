"""Reusable-workspace GMRES cycle for the Stage C experiment."""

import jax
from jax import lax
from jax import numpy as jnp


def complete_cycle(matvec, r0, x0, m: int, tol_abs, basis, *, track_history=False, fine_buckets=False):
    """One GMRES cycle of at most m iterations that stops at the tolerance.

    Arnoldi with modified Gram-Schmidt, one reorthogonalization pass and
    Givens rotations, so the residual norm is known after each iteration and
    the loop stops when it is at most tol_abs. r0 is the residual b -
    matvec(x0) of the start vector. The caller computes it, so the cycle
    does not use an operator product for it. Returns (x, iterations).
    r0 and x0 are flat vectors. They can be real or complex.

    The inner products use the complex conjugate (V.conj() @ w), and the
    Givens rotations are unitary. For a real dtype, the arithmetic is the
    same as the real algorithm.
    """
    beta = jnp.linalg.norm(r0)
    dtype = r0.dtype
    if basis.shape != (m + 1, r0.size) or basis.dtype != dtype:
        raise ValueError("the workspace must match the Krylov basis dimensions and dtype")
    V0 = basis.at[0].set(r0 / jnp.where(beta > 0, beta, 1.0))
    H0 = jnp.zeros((m + 1, m), dtype=dtype)
    # The product of the Givens rotations so far. One matrix product then
    # applies them to a new column. A loop of scalar updates for the same
    # work costs more than the matrix-vector product on a GPU.
    Q0 = jnp.eye(m + 1, dtype=dtype)
    g0 = jnp.zeros((m + 1,), dtype=dtype).at[0].set(beta)
    sizes = (
        (*range(8, m + 1, 8), m + 1)
        if fine_buckets
        else tuple(sorted({min(size, m + 1) for size in (8, 16, 32, 64, m + 1)}))
    )

    history0 = jnp.zeros(m + 1, dtype=beta.dtype).at[0].set(beta) if track_history else None

    def active_rows(basis, size, last):
        indices = jnp.arange(size)
        active = indices <= last
        # Gather inactive lanes from row zero. Every index refers to a written row.
        prefix = basis[jnp.where(active, indices, 0), :]
        return jnp.where(active[:, None], prefix, 0), active

    def projector(size):
        def project(args):
            basis, w, k = args
            prefix, active = active_rows(basis, size, k)
            h = jnp.where(active, prefix.conj() @ w, 0)
            w = w - h @ prefix
            corr = jnp.where(active, prefix.conj() @ w, 0)
            w = w - corr @ prefix
            return jnp.pad(h + corr, (0, m + 1 - size)), w

        return project

    def combination(size):
        def combine(args):
            basis, y, last = args
            prefix, active = active_rows(basis, size, last)
            return jnp.where(active, y[:size], 0) @ prefix

        return combine

    projections = tuple(projector(size) for size in sizes)
    combinations = tuple(combination(size) for size in sizes)

    def bucket(last):
        return sum((last >= size).astype(jnp.int32) for size in sizes[:-1])

    def cond(state):
        _, _, _, g, k, _ = state
        return jnp.logical_and(k < m, jnp.abs(g[k]) > tol_abs)

    def body(state):
        V, H, Q, g, k, history = state
        w = matvec(V[k])
        h, w = lax.switch(bucket(k), projections, (V, w, k))
        h_next = jnp.linalg.norm(w)
        h = h.at[k + 1].set(h_next)
        V = V.at[k + 1].set(w / jnp.where(h_next > 0, h_next, 1.0))

        # Apply the earlier Givens rotations to the new column. Row k + 1
        # of Q is still the unit row, so h[k + 1] stays h_next.
        h = Q @ h

        # A unitary rotation G with rows (conj(c), s) and (-s, c) on the
        # rows k, k + 1. a = h[k] is complex, d = h_next is real and not
        # negative. With r = sqrt(|a|^2 + d^2), c = a / r and s = d / r,
        # G maps (a, d) to (r, 0): conj(c) a + s d = (|a|^2 + d^2) / r = r
        # and -s a + c d = (-d a + a d) / r = 0. G is unitary because
        # |c|^2 + s^2 = 1 and conj(c) (-s) + s conj(c) = 0. For real
        # values, conj(c) = c and G is the real Givens rotation.
        a = h[k]
        d = h_next
        r = jnp.sqrt(jnp.real(a * jnp.conj(a)) + d * d)
        r = jnp.where(r > 0, r, 1.0)
        c, s_ = a / r, d / r
        c_bar = jnp.conj(c)
        h = h.at[k].set(c_bar * a + s_ * d).at[k + 1].set(0.0)
        g = g.at[k + 1].set(-s_ * g[k]).at[k].set(c_bar * g[k])
        row_k, row_next = Q[k], Q[k + 1]
        Q = Q.at[k].set(c_bar * row_k + s_ * row_next).at[k + 1].set(-s_ * row_k + c * row_next)
        if track_history:
            history = history.at[k + 1].set(jnp.abs(g[k + 1]))
        return V, H.at[:, k].set(h), Q, g, k + 1, history

    V, H, _, g, k, history = lax.while_loop(
        cond, body, (V0, H0, Q0, g0, jnp.array(0, dtype=jnp.int32), history0)
    )

    # Solve the k-by-k triangular system; the unused part is the identity.
    used = jnp.arange(m) < k
    R = jnp.where(used[:, None] & used[None, :], H[:m, :], jnp.eye(m, dtype=dtype))
    y = jax.scipy.linalg.solve_triangular(R, jnp.where(used, g[:m], 0.0), lower=False)
    y = jnp.pad(y, (0, 1))
    correction = lax.cond(
        k > 0,
        lambda: lax.switch(bucket(k - 1), combinations, (V, y, k - 1)),
        lambda: jnp.zeros_like(x0),
    )
    return x0 + correction, k, V, history



def gmres_solve(matvec, b, x0, tol, max_iters, restart=20, M=None, *, return_work=False):
    """Match the pinned core outer solve with one reusable basis per solve.

    Allocate after the initial left-preconditioned residual and immediately
    before entering the restart loop. The buffer is carried through that loop
    and discarded when the solve returns. The loop checks the true residual.
    """
    restart_used = max(1, min(max_iters, restart))
    max_cycles = -(-max_iters // restart_used)
    if M is None:
        op = matvec
        rhs = b
    else:
        def op(v):
            return M(matvec(v))

        rhs = M(b)
    tol_abs = tol * jnp.linalg.norm(rhs)
    r0 = rhs - op(x0)
    basis = jnp.zeros((restart_used + 1, r0.size), dtype=r0.dtype)

    def cond(state):
        _, _, res, _, cycle, _ = state
        return (cycle < max_cycles) & (res > tol_abs)

    def body(state):
        x, r, _, iterations, cycle, basis = state
        x, k, basis, _ = complete_cycle(
            op, r, x, restart_used, tol_abs, basis, fine_buckets=True
        )
        r = rhs - op(x)
        return x, r, jnp.linalg.norm(r), iterations + k, cycle + 1, basis

    zero = jnp.array(0, dtype=jnp.int32)
    init = (x0, r0, jnp.linalg.norm(r0), zero, zero, basis)
    x, _, res, iterations, cycles, _ = lax.while_loop(cond, body, init)
    if return_work:
        products = iterations + 1 + cycles
        applies = products + 1 if M is not None else jnp.zeros_like(products)
        exhausted = (cycles == max_cycles) & (res > tol_abs)
        return x, iterations, products, applies, cycles, exhausted
    return x, iterations
