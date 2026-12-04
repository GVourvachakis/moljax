"""Reaction-aware inverses for species-last interior fields (experimental)."""

from functools import partial
from sys import _getframe

import jax
import jax.numpy as jnp
from jax.scipy.fft import dct, idct

from moljax.core.fft_nonperiodic import dct_I, dst_I_fast

METHODS = (
    "identity",
    "fft_diffusion",
    "pointwise_block_jacobi",
    "point_after_fft",
    "fft_after_point",
    "mean_field",
    "mean_field_midrange",
)
GMRES_CAP = 400
GMRES_TOL = 1e-8


def pointwise_reaction_blocks(reaction_rhs, u):
    """Extract local Jacobian blocks of a pointwise RHS in s JVPs."""
    columns = [
        jax.jvp(reaction_rhs, (u,), (jnp.broadcast_to(e, u.shape),))[1]
        for e in jnp.eye(u.shape[-1], dtype=u.dtype)
    ]
    return jnp.stack(columns, axis=-1).reshape(-1, u.shape[-1], u.shape[-1])


def trig_reaction_means(blocks, kind):
    """Diagonal blocks in an orthonormal tensor DCT-II or DST-I basis."""
    if kind not in ("dct", "dst"):
        raise ValueError(f"Unknown trigonometric basis {kind!r}")
    for axis, n in enumerate(blocks.shape[:-2]):
        # A squared sine/cosine is a constant plus one doubled frequency.
        x = jnp.moveaxis(blocks, axis, -1)
        if kind == "dct":
            modes = 2 * jnp.arange(n)
            folded = jnp.minimum(modes, 2 * n - modes)
            c = dct(x)
            harmonic = c[..., jnp.minimum(folded, n - 1)]
            harmonic *= jnp.where(modes < n, 1, jnp.where(modes > n, -1, 0))
            harmonic *= modes != 0
            x = (c[..., :1] + harmonic) / (2 * n)
        else:
            c = dct_I(jnp.pad(x, [(0, 0)] * (x.ndim - 1) + [(1, 1)]))
            modes = 2 * jnp.arange(1, n + 1)
            x = (c[..., :1] - c[..., jnp.minimum(modes, 2 * (n + 1) - modes)]) / (2 * (n + 1))
        blocks = jnp.moveaxis(x, -1, axis)
    return blocks


def _trig_transform(x, kind, inverse):
    for axis in range(x.ndim - 1):
        if kind == "dct":
            x = (idct if inverse else dct)(x, axis=axis, norm="ortho")
        else:
            x = jnp.apply_along_axis(dst_I_fast, axis, x) * jnp.sqrt(2.0 / (x.shape[axis] + 1))
    return x


def _matvec(blocks, rhs):
    return jnp.einsum("...ij,...j->...i", blocks, rhs)


@partial(jax.jit, static_argnames=("kind",))
def prepare(blocks, symbol, diffusion, gh, *, kind="periodic"):
    """Build the diffusion diagonal and inverse pointwise/mean-field blocks."""
    eye = jnp.eye(blocks.shape[-1], dtype=blocks.dtype)
    diagonal = 1.0 - gh * symbol[..., None] * diffusion
    local = jnp.linalg.solve(eye - gh * blocks, jnp.broadcast_to(eye, blocks.shape))
    axes = tuple(range(blocks.ndim - 2))
    average = blocks.mean(axis=axes) if kind == "periodic" else trig_reaction_means(blocks, kind)
    diffusion_blocks = diagonal[..., :, None] * eye

    def guarded(reaction_block):
        modal = diffusion_blocks - gh * reaction_block
        singular = jnp.linalg.svd(modal, compute_uv=False)
        use_diffusion = singular[..., -1] < 1e-10 * jnp.maximum(1, singular[..., 0])
        safe = jnp.where(use_diffusion[..., None, None], diffusion_blocks, modal)
        inverse = jnp.linalg.solve(safe, jnp.broadcast_to(eye, safe.shape))
        if kind == "periodic":
            # Interior half-spectrum columns stand for conjugate pairs.
            nx = blocks.shape[-3]
            weights = jnp.where(jnp.arange(nx // 2 + 1) == 0, 1, 2)
            if nx % 2 == 0:
                weights = weights.at[-1].set(1)
            use_diffusion = use_diffusion * weights
        return inverse, jnp.sum(use_diffusion)

    inverse, fallbacks = guarded(average)
    midpoint, midpoint_fallbacks = None, None
    if kind == "periodic":
        midpoint, midpoint_fallbacks = guarded(
            0.5 * (blocks.min(axis=axes) + blocks.max(axis=axes))
        )
    return diagonal, local, inverse, midpoint, fallbacks, midpoint_fallbacks


def _spectral_apply(x, multiplier, *, kind, coupled):
    axes = tuple(range(x.ndim - 1))
    if kind == "periodic":
        hat = jnp.fft.rfftn(x, axes=axes)
    else:
        hat = _trig_transform(x, kind, False)
    hat = _matvec(multiplier, hat) if coupled else hat / multiplier
    if kind == "periodic":
        return jnp.fft.irfftn(hat, s=x.shape[:-1], axes=axes)
    return _trig_transform(hat, kind, True)


@partial(jax.jit, static_argnames=("method", "kind"))
def apply(x, data, *, method, kind="periodic"):
    """Apply one inverse, or a product of two inverses, to a real field."""
    diagonal, local, inverse = data[:3]
    fft = partial(_spectral_apply, multiplier=diagonal, kind=kind, coupled=False)
    if method == "identity":
        return x
    if method == "fft_diffusion":
        return fft(x)
    if method == "pointwise_block_jacobi":
        return _matvec(local, x)
    if method == "point_after_fft":
        return _matvec(local, fft(x))
    if method == "fft_after_point":
        return fft(_matvec(local, x))
    if method == "mean_field":
        return _spectral_apply(x, inverse, kind=kind, coupled=True)
    if method == "mean_field_midrange" and kind == "periodic":
        return _spectral_apply(x, data[3], kind=kind, coupled=True)
    raise ValueError(f"Unknown preconditioner {method!r}")


def right_gmres(action, inverse, b, *, tol=GMRES_TOL, cap=GMRES_CAP, right_action=None):
    """Use the shipped counted GMRES and measure the residual at x=P⁻¹y."""
    from moljax.experimental.pme_conditioning import (
        _candidate_relative_residual,
        _counted_gmres,
    )

    reduced = None

    def capture_action(y):
        nonlocal reduced
        if reduced is None:
            # shortcut: the pinned stats-only helper does not expose its reduced
            # system; replace this adapter when it can return its last iterate.
            caller = _getframe(1).f_locals
            reduced = tuple(caller[k] for k in ("basis", "triangular", "rotated_rhs"))
        return action(inverse(y)) if right_action is None else right_action(y)

    stats = _counted_gmres(capture_action, b, tol=tol, max_iters=cap)
    norm_b = float(jnp.linalg.norm(b))
    residual = 0.0
    if reduced is not None:
        basis, triangular, rhs = reduced

        residual = _candidate_relative_residual(
            lambda y: action(inverse(y)), b, norm_b, basis, triangular, rhs, len(triangular)
        )
    # The helper counts the final extra basis vector on budget exhaustion.
    stats["iterations"] = min(stats["iterations"], cap)
    stats["physical_relative_residual"] = residual
    stats["physical_converged"] = residual <= tol
    return stats
