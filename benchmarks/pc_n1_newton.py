"""PC-N1's source edits of the pinned, residual-carrying Newton solver."""

from functools import lru_cache

import jax.numpy as jnp

from benchmarks.pc_c1_observer import newton_with_work
from moljax.core.state import scaled_error_norm


def forcing(residual, kappa, lower=1e-6, upper=0.1):
    return jnp.clip(0.1 * kappa / residual, lower, upper)


def eisenstat_walker(iteration, residual_2, previous_2, previous_eta, weighted, kappa,
                     lower=1e-6, upper=0.1):
    safeguard = 0.9 * previous_eta**2
    eta = 0.9 * (residual_2 / jnp.where(iteration == 0, 1.0, previous_2))**2
    eta = jnp.where(safeguard > 0.1, jnp.maximum(eta, safeguard), eta)
    eta = jnp.where(iteration == 0, upper, jnp.minimum(eta, upper))
    return jnp.clip(jnp.maximum(eta, 0.5 * kappa / weighted), lower, upper)


@lru_cache(maxsize=32)
def weighted_solver(atol, rtol, kappa, *, ew=False, lower=1e-6, upper=0.1):
    def norm(residual, state, grid):
        return scaled_error_norm(residual, state, grid, atol, rtol)

    def choose(iteration, residual, previous, previous_eta, weighted):
        if ew:
            return eisenstat_walker(iteration, residual, previous, previous_eta,
                                    weighted, kappa, lower, upper)
        return forcing(weighted, kappa, lower, upper)

    eta = ("choose_eta(state.iter_count, r_norm, state.previous_norm, state.previous_eta, state.weighted_norm)"
           if ew else "choose_eta(state.iter_count, r_norm, r_norm, 0., state.weighted_norm)")
    extra_fields = "\n        previous_norm: jnp.ndarray\n        previous_eta: jnp.ndarray" if ew else ""
    extra_initial = ", previous_norm=r0_norm, previous_eta=jnp.full_like(r0_norm, eta_upper)" if ew else ""
    extra_update = ", previous_norm=r_norm, previous_eta=eta" if ew else ""
    edits = (
        ("        residual_flat: jnp.ndarray",
         "        residual_flat: jnp.ndarray\n        weighted_norm: jnp.ndarray" + extra_fields),
        ("        # Solve J @ dx", f"        eta = {eta}\n\n        # Solve J @ dx"),
        ("tol=nk_params.krylov_tol,", "tol=eta,"),
        ("        return NewtonState(",
         "        weighted = weighted_norm(unravel(r_final_flat), unravel(x_final_flat), grid)\n"
         "        return NewtonState("),
        ("converged=r_final < nk_params.newton_tol,",
         f"converged=weighted <= kappa,\n            weighted_norm=weighted{extra_update},"),
        ("    # Run Newton iteration",
         "    initial_weighted = weighted_norm(r0, x0, grid)\n\n    # Run Newton iteration"),
        ("converged=r0_norm < nk_params.newton_tol,",
         f"converged=initial_weighted <= kappa,\n        weighted_norm=initial_weighted{extra_initial},"),
        ("final_res_norm=final_state.res_norm", "final_res_norm=final_state.weighted_norm"),
    )
    return newton_with_work(
        True, return_residual=True, extra_edits=edits,
        extra_bindings=(("weighted_norm", norm), ("choose_eta", choose), ("kappa", kappa), ("eta_upper", upper)),
    )
