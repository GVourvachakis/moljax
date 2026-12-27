"""Print hashes of the public default adaptive driver on a fixed input."""

import hashlib
import json

import jax
import jax.numpy as jnp

from moljax.core.grid import Grid2D
from moljax.core.model import create_gray_scott_periodic_fft
from moljax.core.preconditioners import create_fft_preconditioner
from moljax.core.stepping import IntegratorType, adaptive_integrate

jax.config.update("jax_enable_x64", True)

grid = Grid2D.uniform(4, 4, 0.0, 2.5, 0.0, 2.5)
model, cache, _ = create_gray_scott_periodic_fft(grid)
x, y = grid.meshgrid(include_ghost=True)
bump = jnp.exp(-8 * ((x - 1.25) ** 2 + (y - 1.25) ** 2))
state = model.apply_bcs({"u": 1.0 - 0.5 * bump, "v": 0.25 * bump}, 0.0)
fft = create_fft_preconditioner({"u": "Du", "v": "Dv"}, cache)

hashes = {}
for name in ("BE", "CN", "BDF2"):
    method = IntegratorType[name]

    @jax.jit
    def run(y0, t0, end, dt, method=method):
        return adaptive_integrate(model, y0, t0, end, dt, method=method,
                                  preconditioner=fft, max_steps=64)

    lowered = run.lower(state, 0.0, 0.02, 0.001)
    hashes[name] = hashlib.sha256(lowered.as_text().encode()).hexdigest()
print(json.dumps(hashes, indent=2))
