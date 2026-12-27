"""Arm E, using the core controller and only the primary implicit solve."""

import inspect
from functools import lru_cache

import jax
import jax.numpy as jnp
from jax.experimental import io_callback
from jax.flatten_util import ravel_pytree

from benchmarks import pc_c1_observer as obs
from benchmarks.pc_c1_problem import TIMES
from moljax.core import stepping as st
from moljax.core.fft_solvers import extract_interior
from moljax.core.preconditioners import PrecondContext


def interior_vector(value, grid):
    return ravel_pytree(jax.tree.map(lambda x: extract_interior(x, grid), value))[0]


def estimates(candidate, predictor, residual, h, omega, bdf2, preconditioner, grid, params):
    weight = jnp.where(bdf2, omega / (1 + omega), 1.0)
    error = jax.tree.map(lambda y, p: weight * (y - p), candidate, predictor)
    defect = jax.tree.map(lambda e, r: e - jnp.where(bdf2, 1, 2) * r, error, residual)
    alpha = jnp.where(bdf2, (1 + 2 * omega) / (1 + omega), 2.0)
    if preconditioner is None:
        return error, defect, error, error
    return (error, defect, preconditioner.apply(error, PrecondContext(grid=grid, dt=h, params=params)),
            preconditioner.apply(error, PrecondContext(grid=grid, dt=h / alpha, params=params)))


def controller_input(raw, error, candidate, stats, grid):
    estimate_nonfinite = ~jnp.isfinite(raw) | ~jnp.all(jnp.isfinite(interior_vector(error, grid)))
    finite = st.is_finite(candidate) & ~estimate_nonfinite
    return jnp.where(finite, jnp.maximum(raw, 1e-10), jnp.inf), stats.converged & finite, estimate_nonfinite


def rejection(accepted, primary, nonfinite, raw, status):
    if accepted:
        return None
    if status != st.StatusCode.RUNNING:
        return "O-terminal"
    if not primary["converged"]:
        return "S"
    if primary["finite"]:
        if nonfinite:
            return "N"
        if raw > 1:
            return "E"
    return "O"


class EstimatorObserver(obs.Observer):
    def scalar(self, t, h, h_prev, stage, accept, ratio, raw, status,
               stats, work, finite, h_rho, trace, logged, guard_fallbacks=None):
        if self.pending is not None:
            self.pending["proposal"]["attempted_next"] = obs.number(h)
            self.sink(self.pending)
        stage, accept = int(stage), bool(accept)
        primary = {
            k: obs.number(v) for record in (stats, work) for k, v in record._asdict().items()
            if k not in ("detail", "predictor", "fallback")
        }
        primary.update(finite=bool(finite), rhs_setup=0 if stage == 2 else 2,
                       krylov_budget_exhausted=primary["exhausted_corrections"] > 0)
        primary.update(obs.solve_detail(primary, work.detail, self.max_newton_iters))
        if guard_fallbacks is not None:
            primary["guard_fallbacks"] = int(guard_fallbacks)
        d, fh, fm, nonfinite, fallback, e_norm, d_norm, r_int, prior, has_prior = logged
        proposal = dict(zip(("controller", "implicit_limiter", "clipped", "halved", "pre_hook", "hook"),
                            map(obs.number, trace), strict=True))
        if accept:
            proposal["halved"] = None
        proposal["attempted_next"] = None
        self.pending = {
            "id": self.attempts, "t": float(t), "h": obs.number(h), "h_prev": obs.number(h_prev),
            "stage": obs.METHODS[stage], "accepted": accept, "status": int(status), "terminal_status": None,
            "error_ratio": obs.number(ratio), "raw_error_ratio": obs.number(raw), "primary": primary,
            "auxiliary": None, "cause": rejection(accept, primary, bool(nonfinite), float(raw), int(status)),
            "h_rho": obs.number(h_rho) if accept else None,
            "estimate_guard_failed": bool(nonfinite) or not primary["finite"] or not primary["converged"],
            "proposal": proposal,
            "estimate": dict(
                ratio_e=obs.number(raw), ratio_d=obs.number(d), ratio_fh=obs.number(fh), ratio_fm=obs.number(fm),
                zero_estimate=float(raw) == 0, estimate_nonfinite=bool(nonfinite), start_fallback=bool(fallback),
                omega=float(h / h_prev) if stage == 2 else None,
                e_int_norm=obs.number(e_norm), d_int_norm=obs.number(d_norm),
                r_int=obs.number(r_int), r_int_prev=obs.number(prior) if bool(has_prior) else None,
            ),
        }
        self.attempts += 1
        return ()


@lru_cache(maxsize=12)
def primary_steps(solver=None, *, cn_start_at_previous=False):
    if solver is None:
        solver = obs.newton_with_work(True, return_residual=True)
    steps = []
    for step, predictor in ((st.cn_step, st._newton_start), (st.bdf2_step, st._bdf2_predictor)):
        binding = obs.raw_predictor(predictor)
        if step is st.cn_step and cn_start_at_previous:
            binding = previous_start
        steps.append(obs.clone(step, [
            ("result = newton_krylov_solve(", "result, work, residual = newton_krylov_solve("),
            (f"y_init = {predictor.__name__}(", f"y_init, raw, fallback = {predictor.__name__}("),
            ("return result.solution, result.stats",
             "return result.solution, result.stats, work._replace(predictor=raw, fallback=fallback), residual"),
        ], newton_krylov_solve=solver, **{predictor.__name__: binding}))
    return steps


def previous_start(model, y, t, h):
    _, raw, fallback = obs.raw_predictor(st._newton_start)(model, y, t, h)
    return y, raw, fallback


def build_driver(model, method, max_steps, save_every, pid, preconditioner, params, observer,
                 max_rejections=st._DEFAULT_MAX_REJECTIONS_PER_STEP, *, rho=None, instruments=True,
                 primary_inverse=None, steps=None, snapshot_full=False):
    if method not in (st.IntegratorType.CN, st.IntegratorType.BDF2) or (observer is not None and not instruments):
        raise ValueError("Arm E requires CN or BDF2, with instruments when recording attempts")
    cn, bdf = primary_steps() if steps is None else steps
    grid = model.grid
    startup_stage = int(method == st.IntegratorType.BDF2)

    def primary(state, h):
        inverse = primary_inverse.attempt(state.y) if primary_inverse is not None else None

        def cn_step():
            prepared = inverse.cn(h) if inverse is not None else preconditioner
            y, stats, work, residual = cn(model, state.y, state.t, h, prepared, params)
            return y, stats, work, residual, jnp.int32(startup_stage), getattr(prepared, "fallbacks", None)

        def bdf_step():
            prepared = inverse.bdf2(h, state.dt_prev) if inverse is not None else preconditioner
            y, stats, work, residual = bdf(
                model, state.y, state.y_prev, state.t, h, state.dt_prev, prepared, params
            )
            return y, stats, work, residual, jnp.int32(2), getattr(prepared, "fallbacks", None)

        if method == st.IntegratorType.CN:
            return cn_step()
        return jax.lax.cond(state.step_count == 0, cn_step, bdf_step)

    def observe(state, candidate, h, ratio, raw, accept, meta, new_state, proposal, derived):
        stats, work, residual, stage, nonfinite, fallback_counts = meta
        error, defect, fh, fm = derived
        r_int = jnp.linalg.norm(interior_vector(residual, grid))

        def norm(vector):
            return st.scaled_error_norm(vector, candidate, grid, pid.atol, pid.rtol)

        h_rho = (jax.lax.cond(accept, lambda: h * rho(state.y), lambda: jnp.zeros_like(h))
                 if rho else jnp.zeros_like(h))
        trace = (*proposal, new_state.dt, new_state.dt, new_state.dt)
        log = (norm(defect), norm(fh), norm(fm), nonfinite, work.fallback,
               jnp.linalg.norm(interior_vector(error, grid)), jnp.linalg.norm(interior_vector(defect, grid)),
               r_int, state.extra, state.step_count > 0)
        io_callback(observer.scalar, (), state.t, h, state.dt_prev, stage, accept, ratio, raw, new_state.status,
                    stats, work._replace(predictor=None, fallback=None), st.is_finite(candidate),
                    h_rho, trace, log, *(() if fallback_counts is None else (fallback_counts,)), ordered=True)
        targets = jnp.asarray(getattr(observer, "targets", TIMES))

        def snapshot():
            fields = candidate if snapshot_full else jax.tree.map(lambda v: extract_interior(v, grid), candidate)
            io_callback(observer.snapshot, (), state.t, new_state.t, fields, ordered=True)

        jax.lax.cond(accept & jnp.any((state.t < targets) & (new_state.t >= targets)), snapshot, lambda: None)
        return new_state._replace(extra=jnp.where(accept, r_int, state.extra))

    source = inspect.getsource(st._build_adaptive_driver)
    implicit = source[source.index("            def implicit_step():"):source.index("            # Compute error ratio")]
    edits = [
        (implicit, """            y_new, primary_stats, work, residual, stage, fallback_counts = primary(state, dt_clamped)
            y_new = _to_state_dtype(y_new, dtype)
            omega = dt_clamped / state.dt_prev
            derived = estimates(y_new, work.predictor, residual, dt_clamped, omega, stage == 2,
                                preconditioner, model.grid, model.params)
            err = derived[0]

"""),
        ("err_ratio = jnp.maximum(err_ratio, 1e-10)",
         "raw = err_ratio\n            err_ratio, converged, nonfinite = controller_input(raw, err, y_new, "
         "primary_stats, model.grid)\n            nk_stats = primary_stats._replace(converged=converged)"),
    ]
    proposal = st.propose_dt
    state_class = st.AdaptiveState
    if observer is not None:
        proposal = obs.traced_proposal()
        state_class = obs.StageState
        edits.extend([
        ("dt_new, new_controller = propose_dt(", "dt_new, new_controller, trace = propose_dt("),
        ("status=jnp.array(StatusCode.RUNNING, dtype=jnp.int32)\n        )",
         "status=jnp.array(StatusCode.RUNNING, dtype=jnp.int32), extra=jnp.array(0., dtype=dtype)\n        )"),
        ("status=state.status\n                )", "status=state.status, extra=state.extra\n                )"),
        ("status=new_status\n                )", "status=new_status, extra=state.extra\n                )"),
        ("            return new_state\n",
         "            return observe(state, y_new, dt_clamped, err_ratio, raw, accept,\n"
         "                           (primary_stats, work, residual, stage, nonfinite, fallback_counts),\n"
         "                           new_state, trace, derived)\n"),
        ])
    builder = obs.clone(st._build_adaptive_driver, edits, primary=primary, estimates=estimates, observe=observe,
                        controller_input=controller_input, propose_dt=proposal, AdaptiveState=state_class)
    return builder(model, method, max_steps, save_every, st.CFLParams(), pid, preconditioner, params, max_rejections)


def zero_followups(rows):
    """Report the next accepted proposal after each accepted zero estimate."""
    previous_zero, intervening = False, 0
    factors = []
    zeros = dict(attempted=0, accepted=0)
    for row in rows:
        zero = row["estimate"]["zero_estimate"]
        zeros["attempted"] += zero
        if not row["accepted"]:
            intervening += 1
            continue
        if previous_zero:
            factors.append({"t": row["t"], "ratio": row["proposal"]["controller"] / row["h"],
                            "intervening_rejections": intervening})
        zeros["accepted"] += zero
        previous_zero, intervening = zero, 0
    values = [item["ratio"] for item in factors]
    return {**zeros, "followups": factors, "factor_count": len(values),
            "below_one": sum(value < 1 for value in values), "minimum": min(values, default=None)}
