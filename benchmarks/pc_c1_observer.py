"""Stage 0 instrumentation, ported from the PC-M2 observer at 5a6d87b."""

from __future__ import annotations

import hashlib
import inspect
import random
from collections import namedtuple
from collections.abc import Callable
from functools import lru_cache, partial
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import io_callback

from benchmarks.pc_c1_hooks import hook_state, update_hook
from benchmarks.pc_c1_problem import TIMES
from moljax.core import newton_krylov as nk
from moljax.core import stepping as st
from moljax.core.fft_solvers import extract_interior

CORE_SHA256 = {
    nk: "70ee286b8a8175ebb3e02430cb3a616623f4d0a4444f6aa172de9e936d7c9575",
    st: "7257c39d6f4a153035fd2b57bbc6a7e223dd8dfe6ce36ef6c806cec530d3ae9d",
}
METHODS = ("cn", "bdf2_startup", "bdf2")


class SolveDetail(NamedTuple):
    residuals: jax.Array
    krylov_iterations: jax.Array
    jvps: jax.Array
    cycles: jax.Array
    relative_residual: jax.Array


class Work(NamedTuple):
    residual_evaluations: int
    jvps: int
    preconditioner_applies: int
    gmres_cycles: int
    exhausted_corrections: int
    first_krylov_iterations: int
    line_search_trials: int
    backtrack_calls: int
    stagnated: bool
    detail: SolveDetail | None = None
    predictor: dict | None = None
    fallback: jax.Array | None = None


GrowingWork = namedtuple(
    "GrowingWork", (*Work._fields, "grown_cycles", "grown_iterations"),
    defaults=(None, None, None, 0, 0),
)


@lru_cache(maxsize=1)
def check_core():
    for module, digest in CORE_SHA256.items():
        if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"PC-M2 requires the audited {module.__name__} source")


def clone(function, replacements=(), **bindings):
    """Reuse the pinned arithmetic and fail closed on missing edit anchors."""
    check_core()
    source = inspect.getsource(function)
    for old, new in replacements:
        if source.count(old) != 1:
            raise ValueError(f"{function.__name__}: non-unique edit anchor {old!r}")
        source = source.replace(old, new)
    namespace = function.__globals__ | bindings
    exec(compile(source, f"<PC-C1 {function.__name__}>", "exec"), namespace)
    return namespace[function.__name__]


@lru_cache(maxsize=1)
def gmres_with_work():
    return clone(
        nk._gmres_solve,
        [
            ("tol_abs = tol * jnp.linalg.norm(rhs)",
             "rhs_norm = jnp.linalg.norm(rhs)\n    tol_abs = tol * rhs_norm"),
            ("x, _, _, iters, _ = lax.while_loop", "x, _, res, iters, cycles = lax.while_loop"),
            (
                "return x, iters",
                """products = iters + 1 + cycles
    applies = products + 1 if M is not None else jnp.zeros_like(products)
    relative = jnp.where(rhs_norm > 0, res / rhs_norm, jnp.where(res == 0, 0.0, jnp.inf))
    return x, iters, products, applies, cycles, (cycles == maxiter) & (res > tol_abs), relative""",
            ),
        ],
    )


def initial_detail(limit, r0):
    integers = jnp.zeros((limit,), dtype=jnp.int32)
    return SolveDetail(
        jnp.zeros((limit + 1,), dtype=r0.dtype).at[0].set(r0),
        integers, integers, integers, jnp.zeros((limit,), dtype=r0.dtype),
    )


def update_detail(detail, i, r, iterations, jvps, cycles, relative):
    return SolveDetail(
        detail.residuals.at[i + 1].set(r),
        detail.krylov_iterations.at[i].set(iterations),
        detail.jvps.at[i].set(jvps),
        detail.cycles.at[i].set(cycles),
        detail.relative_residual.at[i].set(relative),
    )


@lru_cache(maxsize=5)
def newton_with_work(
    instruments, *, return_residual=False, growth_solver=None, extra_edits=(), extra_bindings=(),
):
    """Reuse the executed Newton arithmetic and capture its counters."""
    relative = "relative" if growth_solver is None else "jnp.full_like(r_final, jnp.nan)"
    detail_update = (
        f"update_detail(state.work.detail, state.iter_count, r_final, lin_iters, jvps, cycles, {relative})"
        if instruments else "None"
    )
    detail_init = "initial_detail(nk_params.max_newton_iters, r0_norm)" if instruments else "None"
    solver_results = (
        "relative" if growth_solver is None else "grown, grown_iters"
    )
    growth_update = ""
    growth_init = ""
    if growth_solver is not None:
        growth_update = (
            ", grown_cycles=state.work.grown_cycles + grown,\n"
            "                grown_iterations=state.work.grown_iterations + grown_iters"
        )
        growth_init = ", grown_cycles=jnp.int32(0), grown_iterations=jnp.int32(0)"
    edits = [
        ("        stagnated: jnp.ndarray", "        stagnated: jnp.ndarray\n        work: Work"),
        ("dx_flat, lin_iters = _gmres_solve",
         f"dx_flat, lin_iters, jvps, applies, cycles, exhausted, {solver_results} = _gmres_solve"),
        ("return lax.cond(accepted, lambda: carry, try_candidate), None",
         "return lax.cond(accepted, lambda: carry, try_candidate), jnp.logical_not(accepted)"),
        ("        if nk_params.max_backtrack == 0:",
         "        trials = jnp.array(0, jnp.int32)\n        if nk_params.max_backtrack == 0:"),
        ("r_bt_norm, accepted, best_x_flat, best_r_norm), _ = lax.scan",
         "r_bt_norm, accepted, best_x_flat, best_r_norm), tried = lax.scan"),
        ("            x_final_flat = lax.cond(accepted,",
         "            trials = jnp.sum(tried, dtype=jnp.int32)\n            x_final_flat = lax.cond(accepted,"),
        (
            "            stagnated=stagnated\n",
            f"""            stagnated=stagnated,
            work=Work(
                state.work.residual_evaluations + 1 + (trials if nk_params.max_backtrack else 1),
                state.work.jvps + jvps,
                state.work.preconditioner_applies + applies,
                state.work.gmres_cycles + cycles,
                state.work.exhausted_corrections + exhausted.astype(jnp.int32),
                jnp.where(state.iter_count == 0, lin_iters, state.work.first_krylov_iterations),
                state.work.line_search_trials + trials,
                state.work.backtrack_calls + (trials > 1).astype(jnp.int32),
                stagnated,
                detail={detail_update}{growth_update},
            )
""",
        ),
        (
            "        stagnated=jnp.array(False)\n",
            f"""        stagnated=jnp.array(False),
        work=Work(jnp.array(1, jnp.int32), *(jnp.array(0, jnp.int32) for _ in range(7)),
                  jnp.array(False), detail={detail_init}{growth_init})
""",
        ),
        ("return NKResult(solution=solution, stats=stats)",
         "return NKResult(solution=solution, stats=stats), final_state.work"),
    ]
    if return_residual:
        edits.extend(residual_carry_edits())
    edits.extend(extra_edits)
    solver = gmres_with_work() if growth_solver is None else partial(growth_solver, counted=True)
    work_type = Work if growth_solver is None else GrowingWork
    return clone(
        nk.newton_krylov_solve, edits, _gmres_solve=solver, Work=work_type,
        initial_detail=initial_detail, update_detail=update_detail, **dict(extra_bindings),
    )


def residual_carry_edits():
    """Track the residual of the very iterate whose norm Newton selects."""
    return [
        ("        work: Work", "        work: Work\n        residual_flat: jnp.ndarray"),
        ("best_x_flat, best_r_norm = carry", "best_x_flat, best_r_norm, accepted_r, best_r = carry"),
        (
            "return (new_alpha, new_x_flat, new_r_norm, new_accepted, new_best_x_flat, new_best_r_norm)",
            "return (new_alpha, new_x_flat, new_r_norm, new_accepted, new_best_x_flat, new_best_r_norm, "
            "jnp.where(accept, r_new_flat, accepted_r), jnp.where(is_better, r_new_flat, best_r))",
        ),
        ("state.x_flat, r_norm)\n", "state.x_flat, r_norm, r_flat, r_flat)\n"),
        ("best_x_flat, best_r_norm), tried = lax.scan",
         "best_x_flat, best_r_norm, accepted_r, best_r), tried = lax.scan"),
        ("r_final = lax.cond(accepted, lambda: r_bt_norm, lambda: best_r_norm)",
         "r_final = lax.cond(accepted, lambda: r_bt_norm, lambda: best_r_norm)\n"
         "            r_final_flat = lax.cond(accepted, lambda: accepted_r, lambda: best_r)"),
        ("            work=Work(", "            residual_flat=r_final_flat,\n            work=Work("),
        ("        work=Work(jnp.array", "        residual_flat=r0_flat,\n        work=Work(jnp.array"),
        ("return NKResult(solution=solution, stats=stats), final_state.work",
         "return NKResult(solution=solution, stats=stats), final_state.work, unravel(final_state.residual_flat)"),
    ]


@lru_cache(maxsize=2)
def raw_predictor(predictor):
    return clone(predictor, [(
        "return lax.cond(_predictor_is_valid(model, y_pred, y), lambda: y_pred, lambda: y)",
        "valid = _predictor_is_valid(model, y_pred, y)\n"
        "    return lax.cond(valid, lambda: y_pred, lambda: y), y_pred, ~valid",
    )])


def step_with_work(step, solver, instruments):
    result = "return result.solution, result.stats, work"
    edits = [("result = newton_krylov_solve(", "result, work = newton_krylov_solve(")]
    bindings = {"newton_krylov_solve": solver}
    if instruments:
        predictor = st._bdf2_predictor if step is st.bdf2_step else st._newton_start
        bindings[predictor.__name__] = raw_predictor(predictor)
        edits.append((f"y_init = {predictor.__name__}(", f"y_init, raw, fallback = {predictor.__name__}("))
        result += "._replace(predictor=raw, fallback=fallback)"
    edits.append(("return result.solution, result.stats", result))
    return clone(step, edits, **bindings)


@lru_cache(maxsize=4)
def observed_steps(instruments, *, growth_solver=None):
    solver = newton_with_work(instruments, growth_solver=growth_solver)
    return tuple(step_with_work(f, solver, instruments) for f in (st.be_step, st.cn_step, st.bdf2_step))


def digest(state):
    h = hashlib.sha256()
    for key in sorted(state):
        h.update(np.asarray(state[key]).tobytes())
    return h.hexdigest()


def number(x):
    value = np.asarray(x).item()
    if isinstance(value, float) and not np.isfinite(value):
        return "NaN" if np.isnan(value) else "Infinity" if value > 0 else "-Infinity"
    return value


def rejection(accepted, error, primary, auxiliary, status=st.StatusCode.RUNNING):
    if accepted:
        return None
    if status != st.StatusCode.RUNNING:
        return "O-terminal"
    if not primary["converged"] or not auxiliary["converged"] or not auxiliary["finite"]:
        return "S"
    if primary["finite"] and np.isfinite(error) and error > 1:
        return "E"
    return "O"


class Observer:
    """One scalar callback per attempt. Only admitted reservoir/S states cross devices."""

    def __init__(
        self, sink: Callable, *, seed=42, sample_size=100, save_snapshot=None, max_newton_iters=10, targets=TIMES,
    ):
        if not 0 <= sample_size <= 100:
            raise ValueError("sampling cap must be in [0, 100]")
        self.sink = sink
        self.targets = tuple(targets)
        self.save_snapshot = save_snapshot
        self.max_newton_iters = max_newton_iters
        self.snapshots = set()
        self.limit = sample_size
        self.seeds = {"R_A": seed, "R_S": seed + 1}
        self.rng = {k: random.Random(v) for k, v in self.seeds.items()}
        self.attempts = 0
        self.reservoirs = {k: [] for k in self.seeds}
        self.seen = dict.fromkeys(self.seeds, 0)
        self.samples = {}
        self.pending = None

    def scalar(
        self,
        t,
        h,
        h_prev,
        stage,
        accept,
        ratio,
        raw_ratio,
        status,
        p_stats,
        p_work,
        p_finite,
        a_stats,
        a_work,
        a_finite,
        h_rho=None,
        extra=None,
    ):
        if self.pending is not None:
            if "proposal" in self.pending:
                self.pending["proposal"]["attempted_next"] = number(h)
            self.sink(self.pending)
        stage = int(stage)

        def solve(stats, work, finite, setup):
            data = {
                k: number(v)
                for record in (stats, work) for k, v in record._asdict().items()
                if k not in ("detail", "predictor", "fallback")
            }
            data.update(finite=bool(finite), rhs_setup=setup)
            data["krylov_budget_exhausted"] = data["exhausted_corrections"] > 0
            return data

        p = solve(p_stats, p_work, p_finite, 0 if stage == 2 else 2)
        a = solve(a_stats, a_work, a_finite, 1)
        idx = self.attempts
        self.attempts += 1
        self.pending = {
            "id": idx,
            "t": float(t),
            "h": number(h),
            "h_prev": number(h_prev),
            "stage": METHODS[stage],
            "accepted": bool(accept),
            "status": int(status),
            "terminal_status": None,
            "error_ratio": number(ratio),
            "raw_error_ratio": number(raw_ratio),
            "primary": p,
            "auxiliary": a,
            "cause": rejection(bool(accept), float(ratio), p, a, int(status)),
            "h_rho": number(h_rho) if accept else None,
        }
        if extra is not None:
            guard_failed, trace, shadow, p_detail, a_detail = extra
            has_shadow, raw, fallback, ab2_defined, ab2, increment = shadow
            self.pending["estimate_guard_failed"] = bool(guard_failed)
            self.pending["proposal"] = dict(zip(
                ("controller", "implicit_limiter", "clipped", "halved", "pre_hook", "hook"),
                map(number, trace), strict=True,
            ))
            if accept:
                self.pending["proposal"]["halved"] = None
            self.pending["proposal"]["attempted_next"] = None
            self.pending["shadow"] = {
                "ee_raw": number(raw) if has_shadow and stage != 2 else None,
                "ee_guard_fallback": bool(fallback) if has_shadow and stage != 2 else None,
                "ab2": number(ab2) if has_shadow and stage == 0 and ab2_defined else None,
                "bdf2_pred": number(raw) if has_shadow and stage == 2 else None,
                "pred_guard_fallback": bool(fallback) if has_shadow and stage == 2 else None,
                "incr": number(increment) if has_shadow else None,
            }
            p.update(solve_detail(p, p_detail, self.max_newton_iters))
            a.update(solve_detail(a, a_detail, self.max_newton_iters))

        key = "R_A" if accept else "R_S" if self.pending["cause"] == "S" else None
        retain = False
        if key is not None and self.limit:
            n = self.seen[key]
            self.seen[key] += 1
            slot = n if n < self.limit else self.rng[key].randrange(n + 1)
            if slot < self.limit:
                retain = True
                reservoir = self.reservoirs[key]
                if n < self.limit:
                    reservoir.append(idx)
                else:
                    self.samples.pop(reservoir[slot])
                    reservoir[slot] = idx
        if retain:
            self.pending["primary_stats_sha256"] = digest(p_stats._asdict())
            self.pending["auxiliary_stats_sha256"] = digest(a_stats._asdict())
        return np.bool_(retain)

    def snapshot(self, start, end, state):
        for target in self.targets:
            if target not in self.snapshots and float(start) < target <= float(end):
                if self.save_snapshot is not None:
                    self.save_snapshot(target, float(end), state)
                self.snapshots.add(target)

    def store(self, start, previous, primary, auxiliary):
        row = dict(self.pending)
        self.samples[row["id"]] = {
            "record": row,
            "start": {k: np.array(v, copy=True) for k, v in start.items()},
            "previous": (
                {k: np.array(v, copy=True) for k, v in previous.items()}
                if row["stage"] != "cn"
                else None
            ),
            "primary_sha256": digest(primary),
            "auxiliary_sha256": digest(auxiliary),
        }
        return ()

    def finish(self, status):
        if self.pending is not None:
            self.pending["terminal_status"] = int(status)
            idx = self.pending["id"]
            if not self.pending["accepted"] and int(status) != st.StatusCode.SUCCESS:
                if self.pending["cause"] != "O-terminal":
                    raise RuntimeError("Terminal rejection must be classified before sampling")
            if idx in self.samples:
                self.samples[idx]["record"]["terminal_status"] = int(status)
            self.sink(self.pending)
            self.pending = None


def solve_detail(solve, detail, limit):
    count = solve["newton_iters"]
    if solve["converged"]:
        termination = "converged"
    elif not solve["finite"] or isinstance(solve["final_res_norm"], str):
        termination = "non-finite"
    elif solve["stagnated"]:
        termination = "stagnation"
    elif count == limit:
        termination = "Newton limit"
    else:
        termination = "other"
    return {
        "termination_cause": termination,
        "newton_residual_norms": [number(x) for x in detail.residuals[:count + 1]],
        "corrections": [
            {
                "krylov_iterations": number(detail.krylov_iterations[i]),
                "cycles": number(detail.cycles[i]),
                "jvps": number(detail.jvps[i]),
                "final_relative_residual": number(detail.relative_residual[i]),
            }
            for i in range(count)
        ],
    }


def projection(row):
    """Preserve exactly the keys and nested solve fields emitted by PC-M2."""
    extra = {"estimate_guard_failed", "proposal", "shadow"}
    solve_extra = {"termination_cause", "newton_residual_norms", "corrections"}
    return {
        key: {k: v for k, v in value.items() if k not in solve_extra}
        if key in ("primary", "auxiliary") else value
        for key, value in row.items() if key not in extra
    }


def tr_derivative(y, previous, deriv, h):
    return jax.tree.map(lambda a, b, d: (2.0 / h) * (a - b) - d, y, previous, deriv)


def ab2_predictor(y, deriv, previous, h, h_previous):
    ratio = h / h_previous
    return jax.tree.map(
        lambda a, d, p: a + (h / 2.0) * ((2.0 + ratio) * d - ratio * p), y, deriv, previous,
    )


def shadow_values(model, pid, method, state, h, primary, stats, work):
    def norm(a, b):
        return st.scaled_error_norm(st.tree_sub(a, b), primary, model.grid, pid.atol, pid.rtol)

    ab2 = jnp.zeros_like(h)
    ab2_defined = jnp.bool_(False)
    if method == st.IntegratorType.CN:
        ab2_defined = state.step_count > 0
        pred = ab2_predictor(state.y, state.extra[1], state.extra[0], h, state.dt_prev)
        ab2 = norm(primary, pred)
    return (
        stats.converged, norm(primary, work.predictor), work.fallback,
        ab2_defined, ab2, norm(primary, state.y),
    )


@lru_cache(maxsize=1)
def traced_proposal():
    return clone(st.propose_dt, [(
        "return dt_final, new_controller_state",
        "return dt_final, new_controller_state, (dt_adaptive, dt_robust, dt_final)",
    )])


class StageState(NamedTuple):
    t: object
    y: object
    dt: object
    y_prev: object
    dt_prev: object
    step_count: object
    controller: object
    t_history: object
    y_history: object
    dt_history: object
    write_idx: object
    n_accepted: object
    n_rejected: object
    status: object
    extra: object


def build_driver(
    model, method, max_steps, save_every, pid, preconditioner, params, observer,
    max_rejections=st._DEFAULT_MAX_REJECTIONS_PER_STEP, *, rho=None, instruments=True, arm=None,
):
    if method not in (st.IntegratorType.CN, st.IntegratorType.BDF2):
        raise ValueError("PC-C1 observes only CN and BDF2")
    be, cn, bdf2 = observed_steps(instruments)
    track_derivative = instruments and method == st.IntegratorType.CN

    def initialize(y, t, dtype):
        deriv = model.rhs(y, t) if track_derivative else None
        return deriv, deriv, hook_state(dtype)

    def advance(state, new_state, h, accept, meta):
        p_stats, _, p, a_stats, _, a = meta
        prev, current, hooks = state.extra
        if track_derivative:
            prev, current = jax.lax.cond(
                accept, lambda: (current, tr_derivative(p, state.y, current, h)),
                lambda: (prev, current),
            )
        dt = new_state.dt
        if arm is not None:
            rejected = ~accept & ~st._error_estimate_converged((p_stats, p), (a_stats, a))
            dt, hooks = update_hook(arm, hooks, dt, h, accept, rejected, pid.dt_min)
        return new_state._replace(dt=dt, extra=(prev, current, hooks))

    def observe(state, candidate, h, ratio, raw, accept, meta, new_state, trace, pre_hook):
        p_stats, p_work, p, a_stats, a_work, a = meta
        stage = (
            jnp.array(0) if method == st.IntegratorType.CN else
            jnp.where(state.step_count == 0, 1, 2)
        )
        h_rho = (
            jax.lax.cond(accept, lambda: h * rho(state.y), lambda: jnp.zeros_like(h))
            if rho else jnp.zeros_like(h)
        )
        extra = None
        if instruments:
            failed_guard = ~st._error_estimate_converged((p_stats, p), (a_stats, a))
            extra = (
                failed_guard, (*trace, pre_hook, pre_hook, new_state.dt),
                shadow_values(model, pid, method, state, h, p, p_stats, p_work),
                p_work.detail, a_work.detail,
            )
        keep = io_callback(
            observer.scalar, jax.ShapeDtypeStruct((), jnp.bool_),
            state.t, h, state.dt_prev, stage, accept, ratio, raw, new_state.status,
            p_stats, p_work._replace(detail=None, predictor=None, fallback=None), st.is_finite(p),
            a_stats, a_work._replace(detail=None, predictor=None, fallback=None), st.is_finite(a),
            h_rho, extra, ordered=True,
        )

        def copy():
            io_callback(observer.store, (), state.y, state.y_prev, p, a, ordered=True)

        jax.lax.cond(keep, copy, lambda: None)
        if instruments:
            targets = jnp.asarray(getattr(observer, "targets", TIMES))
            crosses = accept & jnp.any((state.t < targets) & (new_state.t >= targets))

            def snapshot():
                fields = {k: extract_interior(v, model.grid) for k, v in candidate.items()}
                io_callback(observer.snapshot, (), state.t, new_state.t, fields, ordered=True)

            jax.lax.cond(crosses, snapshot, lambda: None)

    edits = _DRIVER_EDITS + [
        ("status=jnp.array(StatusCode.RUNNING, dtype=jnp.int32)\n        )",
         "status=jnp.array(StatusCode.RUNNING, dtype=jnp.int32), extra=initialize(y0, t0, dtype)\n        )"),
        ("status=state.status\n                )", "status=state.status, extra=state.extra\n                )"),
        ("status=new_status\n                )", "status=new_status, extra=state.extra\n                )"),
        (
            "            return new_state\n",
            "            pre_hook = new_state.dt\n"
            "            new_state = advance(state, new_state, dt_clamped, accept, meta)\n"
            "            observe(state, y_new, dt_clamped, err_ratio, raw_ratio, accept, meta, new_state, "
            + ("trace" if instruments else "None") + ", pre_hook)\n"
            "            return new_state\n",
        ),
    ]
    proposal = st.propose_dt
    if instruments:
        edits.append(("dt_new, new_controller = propose_dt(", "dt_new, new_controller, trace = propose_dt("))
        proposal = traced_proposal()
    builder = clone(
        st._build_adaptive_driver, edits, be_step=be, cn_step=cn, bdf2_step=bdf2,
        observe=observe, propose_dt=proposal, AdaptiveState=StageState, initialize=initialize, advance=advance,
    )
    return builder(
        model, method, max_steps, save_every, st.CFLParams(), pid, preconditioner, params, max_rejections,
    )


# The BE line occurs in all three implicit branches. Replace each whole branch's
# assignment in a single audited edit before adding its extra return values.
def _driver_edits():
    source = inspect.getsource(st._build_adaptive_driver)
    old = source[
        source.index("                def be_only():") : source.index(
            "                # Select based on method"
        )
    ]
    assert old.count("y_be, stats_be = be_step(") == 3
    new = old.replace("y_be, stats_be = be_step(", "y_be, stats_be, be_work = be_step(")
    for y, stats, step in (
        ("y_cn", "stats_cn", "cn"),
        ("y_cn", "stats", "cn"),
        ("y_bdf2", "stats", "bdf2"),
    ):
        new = new.replace(f"{y}, {stats} = {step}_step(", f"{y}, {stats}, work = {step}_step(")
    new = new.replace(
        "                    stats_result = stats_result._replace(",
        "                    meta = (stats_cn, work, y_cn, stats_be, be_work, y_be)\n"
        "                    stats_result = stats_result._replace(",
    )
    for y in ("y_cn", "y_bdf2"):
        anchor = f"                    return {y}, err, stats"
        a = new.index(anchor)
        b = new.rindex("                    stats = stats._replace(", 0, a)
        new = (
            new[:b]
            + f"                    meta = (stats, work, {y}, stats_be, be_work, y_be)\n"
            + new[b:]
        )
        new = new.replace(anchor, anchor + ", meta")
    new = new.replace(
        "return y_result, err, stats_result", "return y_result, err, stats_result, meta"
    )
    return [
        (old, new),
        ("y_new, err, stats = lax.cond(", "y_new, err, stats, meta = lax.cond("),
        ("_converged_stats_dtype(stats, dtype))", "_converged_stats_dtype(stats, dtype), meta)"),
        (
            "y_new, err, nk_stats = lax.cond(method < 3, explicit_step, implicit_step)",
            "y_new, err, nk_stats, meta = implicit_step()",
        ),
        (
            "err_ratio = jnp.maximum(err_ratio, 1e-10)",
            "raw_ratio = err_ratio\n            err_ratio = jnp.maximum(err_ratio, 1e-10)",
        ),
    ]


_DRIVER_EDITS = _driver_edits()


def reaction_radius(problem, state):
    """Spectral radius of the two-species mean reaction block."""
    a, b, c, d = jnp.mean(problem.blocks(problem.stack(state)), axis=(0, 1)).reshape(4)
    center = (a + d) / 2
    disc = ((a - d) / 2) ** 2 + b * c
    return jnp.where(
        disc >= 0,
        jnp.abs(center) + jnp.sqrt(jnp.maximum(disc, 0)),
        jnp.sqrt(jnp.maximum(center**2 - disc, 0)),
    )
