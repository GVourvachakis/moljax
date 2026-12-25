"""Periodic mean-field inverses for the adaptive PC-M5 benchmark.

The periodic apply and A1.2 guard are adapted from
moljax/experimental/mean_field_preconditioner.py at
e314297c69c368b4ca5f7426bb43fd5f9ca625cf, the PC-M1 branch head.
"""

from dataclasses import dataclass

import jax.numpy as jnp

from benchmarks.pc_c1_problem import FIELDS, pointwise_reaction_blocks

SOURCE_COMMIT = "e314297c69c368b4ca5f7426bb43fd5f9ca625cf"


def mean_block(problem, state, *, at_mean=False):
    fields = problem.stack(state)
    if at_mean:
        mean = fields.mean(axis=(0, 1), keepdims=True)
        fields = jnp.broadcast_to(mean, fields.shape)
    blocks = pointwise_reaction_blocks(problem.reaction, fields)
    return blocks[0] if at_mean else blocks.mean(axis=0)


def modal_inverse(block, symbol, diffusion, step, nx):
    """Prepare 2×2 inverses and count fallbacks over the full spectrum."""
    identity = jnp.eye(2, dtype=block.dtype)
    diagonal = 1 - step * symbol[..., None] * diffusion
    diffusion_blocks = diagonal[..., :, None] * identity
    modal = diffusion_blocks - step * block
    singular = jnp.linalg.svd(modal, compute_uv=False)
    fallback = singular[..., -1] < 1e-10 * jnp.maximum(1, singular[..., 0])
    safe = jnp.where(fallback[..., None, None], diffusion_blocks, modal)
    inverse = jnp.linalg.solve(safe, jnp.broadcast_to(identity, safe.shape))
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
