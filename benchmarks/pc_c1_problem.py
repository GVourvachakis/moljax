"""The periodic Schnakenberg cell from the PC-M2 worker at 5a6d87b.

The reaction-block helper is from moljax/experimental/mean_field_preconditioner.py
at 5a6d87b (SHA-256 4e443c1e82022381923c6f3d172da6c4cda0391944d1337422b2f2dab82461c1).
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from moljax.core import Grid2D, IntegratorType, PIDParams
from moljax.core.fft_solvers import extract_interior
from moljax.core.model import create_schnakenberg_periodic_fft
from moljax.core.preconditioners import create_fft_preconditioner

FIELDS = ("u", "v")
TIMES = (0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0)
MAX_STEPS = 2_000_000


@dataclass(frozen=True)
class Cell:
    size: int
    method: str
    rtol: float
    seed: int = 42
    nk: str = "K0"

    @property
    def legacy_id(self):
        return f"schnakenberg_{self.size}_periodic_{self.method}_{self.rtol:g}_D1"

    @property
    def key(self):
        return f"{self.size}-{self.seed}-{self.method}-{self.rtol:g}-{self.nk}"

    @property
    def method_enum(self):
        return getattr(IntegratorType, self.method.upper())

    def pid(self, dt_max=1.0):
        return PIDParams(rtol=self.rtol, atol=0.01 * self.rtol, dt_max=dt_max)


def pointwise_reaction_blocks(reaction_rhs, u):
    """Extract local Jacobian blocks of a pointwise RHS in s JVPs."""
    columns = [
        jax.jvp(reaction_rhs, (u,), (jnp.broadcast_to(e, u.shape),))[1]
        for e in jnp.eye(u.shape[-1], dtype=u.dtype)
    ]
    return jnp.stack(columns, axis=-1).reshape(-1, u.shape[-1], u.shape[-1])


class Problem:
    def __init__(self, size, seed=42):
        self.grid = Grid2D.uniform(size, size, 0.0, 1.0, 0.0, 1.0)
        self.model, cache, self.diffusivities = create_schnakenberg_periodic_fft(
            self.grid, Du=1, Dv=40, a=0.1, b=0.9, gamma=1000
        )
        self.preconditioner = create_fft_preconditioner({"u": "Du", "v": "Dv"}, cache)
        rng = np.random.RandomState(seed)
        interior = np.stack([s + 0.01 * rng.randn(size, size) for s in (1.0, 0.9)], axis=-1)
        self.y0 = self.model.apply_bcs(self.pad(jnp.asarray(interior)), 0.0)
        self.blocks = jax.jit(
            lambda u: pointwise_reaction_blocks(self.reaction, u).reshape(size, size, 2, 2)
        )

    def stack(self, u):
        return jnp.stack([extract_interior(u[k], self.grid) for k in FIELDS], axis=-1)

    def pad(self, u):
        return {k: jnp.pad(u[..., i], self.grid.n_ghost) for i, k in enumerate(FIELDS)}

    def reaction(self, u):
        return self.stack(self.model.nonlinear_rhs(self.pad(u), 0.0))
