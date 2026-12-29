"""Mean-field preconditioner with the exact block on the lowest Fourier modes (study code for PC-D2).

The mean-field preconditioner inverts I - c(D lap + J), with J the spatial mean of the
reaction Jacobian R'. What it leaves out is the variation of R' over the grid. That part
couples Fourier modes, and it matters most where diffusion is weak: on the lowest modes.

This preconditioner keeps the mean-field inverse on every mode and replaces it on
|kx| <= m, |ky| <= m by the inverse of the dense block of I - c(D lap + R') on these modes.
For s fields the block has s (2m + 1)^2 real unknowns: 242 for s = 2 and m = 5.

The block is built once per nonlinear solve, and only when c times the largest pointwise Frobenius norm of R' - J exceeds
`threshold`, because at small steps the mean-field inverse is enough.

Periodic 2D grids, real fields, pointwise reactions.
"""

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from moljax.experimental.mean_field import MeanFieldPreconditioner


@dataclass(frozen=True)
class LowModeInverse:
    """The inverse for one solve. See LowModePreconditioner.prepare."""
    fields: tuple[str, ...]
    blocks: jnp.ndarray     # mean-field inverse, (s, s, ny, nx // 2 + 1)
    dense: jnp.ndarray      # inverse of the low-mode block, in the real basis
    pick: np.ndarray        # position of each independent low mode in the slices
    back: np.ndarray        # position in (modes, conjugates) of each slice entry
    use: Any                # whether this solve uses the dense block
    m: int

    def apply(self, r, context):
        interior = context.grid.interior_slice
        fields, m, w = self.fields, self.m, self.m + 1
        s, n, root = len(fields), len(self.pick), jnp.sqrt(2.0)
        modes = [jnp.fft.rfftn(r[f][interior]) for f in fields]
        shape = r[fields[0]][interior].shape
        mean = [sum(b * x for b, x in zip(row, modes, strict=True)) for row in self.blocks]

        def with_block(_):
            low = [jnp.concatenate([x[:w, :w], x[-m:, :w]]).reshape(-1) for x in modes]
            low = jnp.stack(low)[:, self.pick]
            # Real basis: the constant, then sqrt(2) times the real and imaginary parts.
            v = jnp.concatenate([low[:, :1].real, root * low[:, 1:].real, root * low[:, 1:].imag], 1)
            y = (self.dense @ v.reshape(-1)).reshape(s, -1)
            c = jnp.concatenate([y[:, :1] + 0j, (y[:, 1:n] + 1j * y[:, n:]) / root], 1)
            full = jnp.concatenate([c, jnp.conj(c)], 1)[:, self.back].reshape(s, 2 * m + 1, w)
            return tuple(mean[i].at[:w, :w].set(full[i, :w]).at[-m:, :w].set(full[i, w:])
                         for i in range(s))

        solved = jax.lax.cond(self.use, with_block, lambda _: tuple(mean), None)
        return {f: r[f].at[interior].set(jnp.fft.irfftn(solved[i], s=shape))
                for i, f in enumerate(fields)}


@dataclass(frozen=True)
class LowModePreconditioner(MeanFieldPreconditioner):
    """Mean-field on every mode, the exact block on |kx| <= m, |ky| <= m."""
    m: int = 5
    threshold: float = 10.0
    name: str = "low_mode"

    def reaction_jacobian(self, context):
        """The pointwise reaction Jacobian on the interior, (s, s, ny, nx)."""
        state = context.state
        fields = tuple(state)
        interior = context.grid.interior_slice

        def reaction(y):
            terms = [op.apply(y, context.grid, 0.0, context.params) for op in self.reaction_ops]
            return {f: sum(t[f] for t in terms) for f in fields}

        def column(name):
            tangent = {f: jnp.full_like(v, 1.0 if f == name else 0.0) for f, v in state.items()}
            _, d = jax.jvp(reaction, (state,), (tangent,))
            return jnp.stack([d[f][interior] for f in fields])

        return jnp.stack([column(name) for name in fields], axis=1)

    def prepare(self, context):
        reaction = self.reaction_jacobian(context)
        fields = tuple(context.state)
        s, (ny, nx), c, m = len(fields), reaction.shape[-2:], context.dt, self.m
        if 4 * m >= min(ny, nx):
            raise ValueError("The grid must resolve the products of two low modes: 4 m < min(ny, nx).")
        symbol = self.fft_cache.laplacian_symbol[..., :nx // 2 + 1]
        keys = self.field_diffusivity_keys
        diffusivity = [context.params[keys[f]] if f in keys else 0.0 for f in fields]
        mean = reaction.mean((-2, -1))
        blocks = super().prepare(context).blocks

        # One mode of each pair (k, -k): kx > 0, or kx = 0 and ky > 0, after the constant.
        ky, kx = np.meshgrid(np.arange(-m, m + 1), np.arange(m + 1), indexing="ij")
        keep = (kx > 0) | (ky > 0)
        ky, kx = np.r_[0, ky[keep]], np.r_[0, kx[keep]]
        n, size = len(ky), s * (2 * len(ky) - 1)

        def build(_):
            modes = jnp.fft.fft2(reaction) / (ny * nx)
            a, b, root = ky[1:], kx[1:], jnp.sqrt(2.0)
            minus = modes[:, :, (a[:, None] - a) % ny, (b[:, None] - b) % nx]
            plus = modes[:, :, (a[:, None] + a) % ny, (b[:, None] + b) % nx]
            edge = root * modes[:, :, a % ny, b % nx]
            coupling = jnp.concatenate([
                jnp.concatenate([modes[:, :, :1, :1].real, edge[:, :, None].real, edge[:, :, None].imag], 3),
                jnp.concatenate([edge[..., None].real, (minus + plus).real, (plus - minus).imag], 3),
                jnp.concatenate([edge[..., None].imag, (minus + plus).imag, (minus - plus).real], 3)], 2)
            low = symbol[ky % ny, kx]
            low = jnp.concatenate([low, low[1:]])
            diagonal = jnp.concatenate([1.0 - c * d * low for d in diffusivity])
            block = jnp.diag(diagonal) - c * jnp.moveaxis(coupling, 1, 2).reshape(size, size)
            return jnp.linalg.inv(block)

        variation = jnp.sqrt(jnp.max(jnp.sum((reaction - mean[..., None, None])**2, (0, 1))))
        use = c * variation > self.threshold
        dense = jax.lax.cond(use, build, lambda _: jnp.eye(size, dtype=reaction.dtype), None)

        def position(y, x):
            return (y % (2 * m + 1)) * (m + 1) + x

        pick = position(ky, kx)
        back = np.zeros((2 * m + 1) * (m + 1), int)
        back[pick] = np.arange(n)
        line = np.flatnonzero(kx == 0)[1:]
        back[position(-ky[line], 0)] = n + line
        return LowModeInverse(fields, blocks, dense, pick, back, use, m)


def create_low_mode_preconditioner(model, fft_cache, field_diffusivity_keys, m=5, threshold=10.0):
    """Create the preconditioner for a periodic 2D model with pointwise reactions."""
    return LowModePreconditioner(tuple(model.nonlinear_ops), dict(field_diffusivity_keys), fft_cache,
                                 m=m, threshold=threshold)
