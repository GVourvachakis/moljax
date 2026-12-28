"""Problem builders and shared translations from PC-M8, PC-M9 and PC-M10."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import least_squares

from benchmarks import benchmark_mean_field as bench
from moljax.core import Grid2D
from moljax.core.bc import BCType, FieldBCSpec
from moljax.core.fft_solvers import create_fft_cache
from moljax.core.model import (
    MOLModel,
    create_brusselator_periodic_fft,
    create_gray_scott_periodic_fft,
)
from moljax.core.operators import LinearOp, NonlinearOp, laplacian_2d
from moljax.core.preconditioners import create_fft_preconditioner
from moljax.experimental.brusselator_conditioning import (
    REGIMES,
    _initial_state,
    build_brusselator_system,
)
from moljax.experimental.mean_field import create_mean_field_preconditioner

FIELDS = ("u", "v", "w")
KEYS = dict(zip(FIELDS, ("Du", "Dv", "Dw"), strict=True))
GAMMA = 1000
A, B, C, E = 1.0, 2.2, 1.0, 1.0
DIFFUSION = (1.0, 16.0, 1.0)


class ThreeFieldProblem(bench.Problem):
    def preconditioner(self, arm):
        if arm == "FFT":
            return create_fft_preconditioner(KEYS, self.fft_cache)
        if arm == "mean-field":
            return create_mean_field_preconditioner(self.model, self.fft_cache, KEYS)
        raise ValueError(f"Unknown preconditioner: {arm}")


def diffusion(state, grid, t, params):
    return {f: params[KEYS[f]] * laplacian_2d(state[f], grid) for f in FIELDS}


def reaction(state, grid, t, params):
    u, v, w = (state[f] for f in FIELDS)
    uv = u**2 * v
    exchange = C*u - E*w
    return {"u": GAMMA*(A - (B+1)*u + uv - exchange),
            "v": GAMMA*(B*u - uv), "w": GAMMA*exchange}


def three_field_brusselator(size, seed):
    grid = Grid2D.uniform(size, size, 0.0, 1.0, 0.0, 1.0)
    cache = create_fft_cache(grid, jnp.float64)
    params = dict(zip(KEYS.values(), DIFFUSION, strict=True)) | {"dtype": jnp.float64}
    model = MOLModel(grid=grid, bc_spec={f: FieldBCSpec(kind=BCType.PERIODIC) for f in FIELDS},
                     params=params, linear_ops=(LinearOp("diffusion", diffusion),),
                     nonlinear_ops=(NonlinearOp("reaction", reaction),),
                     metadata={"field_names": list(FIELDS), "pde_type": "reaction_diffusion",
                               "stiff": True})
    rng = np.random.RandomState(seed)
    y0 = {f: jnp.pad(jnp.asarray(base*(1.0+0.01*rng.randn(size, size))), grid.n_ghost)
          for f, base in zip(FIELDS, (A, B/A, C*A/E), strict=True)}
    return ThreeFieldProblem(model, cache, model.apply_bcs(y0, 0.0))


def distance(target, candidate):
    """Fit one periodic shift jointly to all three fields, using PC-M8's alignment."""
    x = np.stack([np.asarray(target[f], dtype=float) for f in FIELDS])
    y = np.stack([np.asarray(candidate[f], dtype=float) for f in FIELDS])
    raw = {f: bench.relative_inf(y[i], x[i]) for i, f in enumerate(FIELDS)}
    if np.array_equal(x, y):
        return {"raw": raw, "aligned": raw.copy(), "shift": [0.0, 0.0]}
    shape = np.asarray(x.shape[-2:])
    frequencies = -2j*np.pi*np.stack(np.meshgrid(
        np.fft.fftfreq(shape[0]), np.fft.fftfreq(shape[1]), indexing="ij"))
    spectrum = np.fft.fft2(y, axes=(-2, -1))

    def translated(shift):
        return spectrum*np.exp(np.einsum("i,ijk->jk", shift, frequencies))

    def residual(shift):
        return (np.fft.ifft2(translated(shift), axes=(-2, -1)).real - x).ravel()

    def jacobian(shift):
        derivatives = frequencies[:, None]*translated(shift)
        return np.fft.ifft2(derivatives, axes=(-2, -1)).real.reshape(2, -1).T

    start = bench.phase_peak(x[0], y[0])
    result = least_squares(residual, start, jac=jacobian, ftol=1e-14, xtol=1e-14, gtol=1e-14)
    if not result.success:
        return {"raw": raw, "aligned": None, "shift": None, "reason": result.message}
    shift = (result.x + shape/2) % shape - shape/2
    shifted = np.fft.ifft2(translated(shift), axes=(-2, -1)).real
    return {"raw": raw, "aligned": {f: bench.relative_inf(shifted[i], x[i]) for i, f in enumerate(FIELDS)},
            "shift": shift.tolist()}


def rescaled_brusselator(size, seed):
    gamma, a, b = 1000, 1.0, 1.8
    grid = Grid2D.uniform(size, size, 0.0, 1.0, 0.0, 1.0)
    model, cache, _ = create_brusselator_periodic_fft(grid, Du=1, Dv=16, a=a, b=b)
    original, = model.nonlinear_ops

    def scaled_reaction(state, grid, t, params):
        reaction = original.apply(state, grid, t, params)
        return jax.tree.map(lambda x: gamma * x, reaction)

    model = replace(model, nonlinear_ops=(replace(original, apply=scaled_reaction),))
    rng = np.random.RandomState(seed)
    y0 = {name: jnp.pad(jnp.asarray(base * (1.0 + 0.01 * rng.randn(size, size))), grid.n_ghost)
          for name, base in zip(bench.FIELDS, (a, b / a), strict=True)}
    return bench.Problem(model, cache, model.apply_bcs(y0, 0.0))


def problem_for(job):
    name, size, seed = job["problem"], job["size"], job["seed"]
    if name == "schnakenberg":
        return bench.schnakenberg(size, seed)
    if name == "rescaled-brusselator":
        return rescaled_brusselator(size, seed)
    if name == "three-field-brusselator":
        return three_field_brusselator(size, seed)
    length = 2.5 if name == "gray-scott" else 5.0
    grid = Grid2D.uniform(size, size, 0.0, length, 0.0, length)
    if name == "gray-scott":
        model, cache, _ = create_gray_scott_periodic_fft(grid)
        x, y = grid.meshgrid(include_ghost=True)
        q = jnp.exp(-8.0*((x-1.25)**2+(y-1.25)**2))
        state = model.apply_bcs({"u":1.0-0.5*q, "v":0.25*q}, 0.0)
    else:
        regime = REGIMES[name]
        model, cache, _ = build_brusselator_system(regime, grid)
        state = _initial_state(model, regime, 1e-3, 20260821)
    return bench.Problem(model, cache, state)
