"""Periodic mean-field inverses for the adaptive PC-M5 benchmark.

The periodic apply and A1.2 guard are adapted from
moljax/experimental/mean_field_preconditioner.py at
e314297c69c368b4ca5f7426bb43fd5f9ca625cf, the PC-M1 branch head.
"""

from dataclasses import dataclass

import jax.numpy as jnp

from benchmarks.pc_c1_problem import FIELDS, pointwise_reaction_blocks
from moljax.core.newton_krylov import bdf2_alpha0

SOURCE_COMMIT = "e314297c69c368b4ca5f7426bb43fd5f9ca625cf"


def mean_block(problem, state, *, at_mean=False):
    fields = problem.stack(state)
    if at_mean:
        mean = fields.mean(axis=(0, 1), keepdims=True)
        fields = jnp.broadcast_to(mean, fields.shape)
    blocks = pointwise_reaction_blocks(problem.reaction, fields)
    return blocks[0] if at_mean else blocks.mean(axis=0)


def modal_matrices(block, symbol, diffusion, step):
    """Return one diffusion block and one coupled block per Fourier mode."""
    identity = jnp.eye(2, dtype=block.dtype)
    diagonal = 1 - step * symbol[..., None] * diffusion
    diffusion_blocks = diagonal[..., :, None] * identity
    return diffusion_blocks, diffusion_blocks - step * block


def guarded_inverse(diffusion_blocks, modal):
    """Use scaled determinants for the guard and an adjugate for each inverse."""
    scale = jnp.max(jnp.abs(modal), axis=(-2, -1))
    scale = jnp.where(scale == 0, 1, scale)
    scaled = modal / scale[..., None, None]
    a, b = scaled[..., 0, 0], scaled[..., 0, 1]
    c, d = scaled[..., 1, 0], scaled[..., 1, 1]
    determinant = a * d - b * c
    frobenius_squared = a * a + b * b + c * c + d * d
    discriminant = jnp.maximum(frobenius_squared**2 - 4 * determinant**2, 0)
    largest = jnp.sqrt((frobenius_squared + jnp.sqrt(discriminant)) / 2)
    smallest = jnp.abs(determinant) / jnp.where(largest == 0, 1, largest)
    fallback = smallest < 1e-10 * jnp.maximum(1 / scale, largest)
    adjugate = jnp.stack((d, -b, -c, a), axis=-1).reshape(modal.shape)
    inverse = adjugate / jnp.where(fallback, 1, determinant)[..., None, None] / scale[..., None, None]
    diagonal = jnp.diagonal(diffusion_blocks, axis1=-2, axis2=-1)
    diffusion_inverse = jnp.eye(2, dtype=modal.dtype) / diagonal[..., :, None]
    return jnp.where(fallback[..., None, None], diffusion_inverse, inverse), fallback


def modal_inverse(block, symbol, diffusion, step, nx):
    """Prepare 2×2 inverses and count fallbacks over the full spectrum."""
    inverse, fallback = guarded_inverse(*modal_matrices(block, symbol, diffusion, step))
    weights = jnp.where(jnp.arange(nx // 2 + 1) == 0, 1, 2)
    if nx % 2 == 0:
        weights = weights.at[-1].set(1)
    return inverse, jnp.sum(fallback * weights)


@dataclass(frozen=True)
class PreparedInverse:
    matrices: object
    fallbacks: object

    def apply(self, residual, context):
        interior = context.grid.interior_slice
        fields = jnp.stack([residual[name][interior] for name in FIELDS], axis=-1)
        modes = jnp.fft.rfftn(fields, axes=(0, 1))
        solved = jnp.einsum("...ij,...j->...i", self.matrices, modes)
        interior_result = jnp.fft.irfftn(solved, s=fields.shape[:2], axes=(0, 1))
        return {
            name: residual[name].at[interior].set(interior_result[..., i].astype(residual[name].dtype))
            for i, name in enumerate(FIELDS)
        }


@dataclass(frozen=True)
class AttemptInverse:
    block: object
    symbol: object
    diffusion: object
    nx: int

    def at(self, step):
        return PreparedInverse(*modal_inverse(self.block, self.symbol, self.diffusion, step, self.nx))

    def cn(self, h):
        return self.at(h / 2)

    def bdf2(self, h, h_prev):
        return self.at(h / bdf2_alpha0(h, h_prev))


@dataclass(frozen=True)
class MeanField:
    problem: object
    at_mean: bool = False

    def attempt(self, state):
        grid = self.problem.grid
        cache = self.problem.preconditioner.fft_cache
        return AttemptInverse(
            mean_block(self.problem, state, at_mean=self.at_mean),
            cache.laplacian_symbol[:, :grid.nx // 2 + 1],
            jnp.asarray([self.problem.model.params[name] for name in ("Du", "Dv")]),
            grid.nx,
        )
