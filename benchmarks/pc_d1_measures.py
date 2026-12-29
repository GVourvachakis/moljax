"""Readings on recorded Newton systems for PC-D1, and three further test problems.

A system is the first Newton iteration of one implicit solve: the start value
x0, the step coefficient c and the first residual b. On the interior points of
a periodic grid the preconditioned operator is

    A v = P^-1 (v - c (D lap v + R'(x0) v)),

with P the FFT diffusion preconditioner or the mean-field preconditioner.
Arrays have the shape (field, y, x). R' has the shape (field, field, y, x).
"""

import numpy as np
import scipy.fft as sfft
from scipy.sparse.linalg import LinearOperator, eigsh


class System:
    def __init__(self, reaction_jacobian, c, diffusivities, laplacian_symbol):
        self.R = np.asarray(reaction_jacobian, float)
        self.c = float(c)
        self.fields, self.shape = self.R.shape[0], self.R.shape[2:]
        self.size = self.fields * self.shape[0] * self.shape[1]
        symbol = laplacian_symbol[..., : self.shape[1] // 2 + 1]
        self.diffusion = 1.0 - self.c * symbol[None] * np.asarray(diffusivities)[:, None, None]
        blocks = -self.c * self.R.mean((2, 3))[:, :, None, None] * np.ones(symbol.shape)
        for i in range(self.fields):
            blocks[i, i] += self.diffusion[i]
        inverse = np.linalg.inv(np.moveaxis(blocks, (0, 1), (-2, -1)))
        self.mean_field = np.moveaxis(inverse, (-2, -1), (0, 1))

    def _spectral(self, v, symbol):
        return sfft.irfft2(sfft.rfft2(v) * symbol, s=self.shape)

    def jacobian(self, v, transpose=False):
        rule = "gfyx,gyx->fyx" if transpose else "fgyx,gyx->fyx"
        return self._spectral(v, self.diffusion) - self.c * np.einsum(rule, self.R, v)

    def precondition(self, v, arm, transpose=False):
        if arm == "FFT":
            return self._spectral(v, 1.0 / self.diffusion)
        rule = "gfyx,gyx->fyx" if transpose else "fgyx,gyx->fyx"
        return sfft.irfft2(np.einsum(rule, self.mean_field, sfft.rfft2(v)), s=self.shape)

    def apply(self, v, arm):
        v = v.reshape(self.fields, *self.shape)
        return self.precondition(self.jacobian(v), arm).ravel()

    def apply_transpose(self, v, arm):
        v = v.reshape(self.fields, *self.shape)
        return self.jacobian(self.precondition(v, arm, True), True).ravel()

    def smallest_symmetric_eigenvalue(self, arm):
        """Return nu and the number of products with A and with its transpose.

        A positive nu places the field of values in the open right
        half-plane.
        """
        products = [0]

        def symmetric(v):
            products[0] += 1
            return 0.5 * (self.apply(v, arm) + self.apply_transpose(v, arm))

        start = np.random.RandomState(0).randn(self.size)
        operator = LinearOperator((self.size, self.size), matvec=symmetric, dtype=float)
        value = eigsh(operator, k=1, which="SA", tol=1e-3, ncv=24, v0=start,
                      maxiter=4000, return_eigenvectors=False)
        return float(value[0]), products[0]

    def reaction_size(self):
        """Return sigma, c times the largest pointwise 2-norm of R'(x0)."""
        blocks = np.moveaxis(self.R, (0, 1), (-2, -1))
        return self.c * float(np.linalg.norm(blocks, 2, axis=(-2, -1)).max())

    def trial(self, b, arm, tol=1e-6, cap=300):
        """Left-preconditioned GMRES without a restart.

        Return the iterations to the relative preconditioned residual tol
        (cap + 1 if it is not reached) and the residual history.
        """
        r = self.precondition(np.asarray(b, float).reshape(self.fields, *self.shape), arm).ravel()
        norm = np.linalg.norm(r)
        if not norm > 0:
            raise ValueError("the first residual is zero")
        basis = np.zeros((cap + 1, self.size))
        basis[0] = r / norm
        rotations, tail, history = [], 1.0, [1.0]
        for k in range(cap):
            w = self.apply(basis[k], arm)
            h = basis[: k + 1] @ w
            w = w - h @ basis[: k + 1]
            again = basis[: k + 1] @ w
            w = w - again @ basis[: k + 1]
            below = np.linalg.norm(w)
            column = np.append(h + again, below)
            for j, (cosine, sine) in enumerate(rotations):
                column[j], column[j + 1] = (cosine * column[j] + sine * column[j + 1],
                                            cosine * column[j + 1] - sine * column[j])
            length = np.hypot(column[k], column[k + 1])
            if not length:
                # The invariant subspace cannot decrease the residual further.
                history.extend([abs(tail)] * (cap - k))
                return cap + 1, np.array(history)
            rotations.append((column[k] / length, column[k + 1] / length))
            tail *= -rotations[-1][1]
            history.append(abs(tail))
            if history[-1] <= tol:
                return k + 1, np.array(history)
            basis[k + 1] = w / below
        return cap + 1, np.array(history)


def _problem(n, seed, diffusivities, reaction, start):
    """Build a two-field periodic model on the unit square. start(noise) gives the interior fields."""
    import jax.numpy as jnp

    from benchmarks import benchmark_mean_field as bench
    from moljax.core import Grid2D
    from moljax.core.bc import BCType, FieldBCSpec
    from moljax.core.fft_solvers import create_fft_cache
    from moljax.core.model import MOLModel
    from moljax.core.operators import LinearOp, NonlinearOp, laplacian_2d

    grid = Grid2D.uniform(n, n, 0.0, 1.0, 0.0, 1.0)
    params = {"Du": diffusivities[0], "Dv": diffusivities[1], "dtype": jnp.float64}
    linear = LinearOp("diffusion", lambda s, g, t, p: {f: p["D" + f] * laplacian_2d(s[f], g) for f in "uv"})
    model = MOLModel(
        grid=grid, bc_spec={f: FieldBCSpec(kind=BCType.PERIODIC) for f in "uv"}, params=params,
        linear_ops=(linear,),
        nonlinear_ops=(NonlinearOp("reaction", lambda s, g, t, p: reaction(s["u"], s["v"])),),
        metadata={},
    )
    rng = np.random.RandomState(seed)
    fields = start(lambda: 0.01 * rng.randn(n, n))
    padded = {f: jnp.pad(jnp.asarray(v), grid.n_ghost) for f, v in zip("uv", fields, strict=True)}
    return bench.Problem(model, create_fft_cache(grid, jnp.float64), model.apply_bcs(padded, 0.0))


def gierer_meinhardt(n, seed):
    return _problem(n, seed, (1.0, 40.0),
                    lambda u, v: {"u": 1000 * (0.1 - u + u**2 / v), "v": 1000 * (u**2 - v)},
                    lambda noise: (1.1 * (1 + noise()), 1.1**2 * (1 + noise())))


def lengyel_epstein(n, seed):
    def reaction(u, v):
        rate = u * v / (1 + u**2)
        return {"u": 1000 * (12 - u - 4 * rate), "v": 2700 * (u - rate)}

    return _problem(n, seed, (1.0, 13.5), reaction,
                    lambda noise: (2.4 * (1 + noise()), 6.76 * (1 + noise())))


def fitzhugh_nagumo(n, seed):
    return _problem(n, seed, (1.0, 20.0),
                    lambda u, v: {"u": 1000 * (u - u**3 - v), "v": 1000 * (3 * u - 2 * v)},
                    lambda noise: (noise(), noise()))
