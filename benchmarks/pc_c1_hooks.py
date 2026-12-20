"""Stage 0 hook arithmetic transcribed from the PC-C0 controller."""

from typing import NamedTuple

import jax.numpy as jnp


class Arm(NamedTuple):
    hold: bool = False
    memory: tuple[float, int, float] | None = None
    fixed: float = float("inf")


class HookState(NamedTuple):
    anchor: jnp.ndarray
    holds: jnp.ndarray
    previous_rejected: jnp.ndarray


def hook_state(dtype):
    return HookState(jnp.zeros((), dtype), jnp.int32(0), jnp.bool_(False))


def fixed_cap(sigma):
    return sigma / 27_700.0


def apply_caps(arm, dt, h, accepted, previous_rejected, anchor, holds, dt_min=1e-12):
    if arm.hold:
        dt = jnp.where(accepted & previous_rejected, jnp.minimum(dt, h), dt)
    if arm.memory is not None:
        beta, _, eta = arm.memory
        bound = jnp.where(accepted, jnp.minimum(beta * anchor, eta * h), beta * anchor)
        dt = jnp.where(holds > 0, jnp.minimum(dt, bound), dt)
    return jnp.maximum(dt_min, jnp.minimum(dt, arm.fixed))


def update_hook(arm, state, dt, h, accepted, solver_rejected, dt_min=1e-12):
    anchor, holds, previous_rejected = state
    if arm.memory is not None:
        _, hold_budget, _ = arm.memory
        anchor = jnp.where(solver_rejected, h, anchor)
        holds = jnp.where(solver_rejected, hold_budget, holds)
    next_dt = apply_caps(arm, dt, h, accepted, previous_rejected, anchor, holds, dt_min)
    next_state = HookState(anchor, jnp.maximum(holds - accepted, 0), jnp.logical_not(accepted))
    return next_dt, next_state
