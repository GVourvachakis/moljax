"""Experimental instrumentation of the pinned CN/BDF2 loop. No core edits."""

from __future__ import annotations

import hashlib
import inspect
import random
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import io_callback

from moljax.core import newton_krylov as nk
from moljax.core import stepping as st

CORE_SHA256 = {
    nk: "938e230f5d3561ef4229be4d458dc8c98bf4b7e961c673c02f8cf6b449b246dc",
    st: "860a9084b5d8f36d5b515e14ee52a44123eabd092f98217cd06672e409de7546",
}
METHODS = ("cn", "bdf2_startup", "bdf2")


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
    exec(compile(source, f"<PC-M2 {function.__name__}>", "exec"), namespace)
    return namespace[function.__name__]


@lru_cache(maxsize=1)
def gmres_with_work():
    return clone(
        nk._gmres_solve,
        [
            ("x, _, _, iters, _ = lax.while_loop", "x, _, res, iters, cycles = lax.while_loop"),
            (
                "return x, iters",
                """products = iters + 1 + cycles
    applies = products + 1 if M is not None else jnp.zeros_like(products)
    return x, iters, products, applies, cycles, (cycles == maxiter) & (res > tol_abs)""",
            ),
        ],
    )


@lru_cache(maxsize=2)
def newton_with_work(exact=False):
    """Return original NKResult plus integer counts from the executed loops."""
    edits = [
        ("        stagnated: jnp.ndarray", "        stagnated: jnp.ndarray\n        work: Work"),
        (
            "dx_flat, lin_iters = _gmres_solve",
            "dx_flat, lin_iters, jvps, applies, cycles, exhausted = _gmres_solve",
        ),
        (
            "return lax.cond(accepted, lambda: carry, try_candidate), None",
            "return lax.cond(accepted, lambda: carry, try_candidate), jnp.logical_not(accepted)",
        ),
        (
            "        if nk_params.max_backtrack == 0:",
            "        trials = jnp.array(0, jnp.int32)\n        if nk_params.max_backtrack == 0:",
        ),
        (
            "r_bt_norm, accepted, best_x_flat, best_r_norm), _ = lax.scan",
            "r_bt_norm, accepted, best_x_flat, best_r_norm), tried = lax.scan",
        ),
        (
            "            x_final_flat = lax.cond(accepted,",
            "            trials = jnp.sum(tried, dtype=jnp.int32)\n            x_final_flat = lax.cond(accepted,",
        ),
        (
            "            stagnated=stagnated\n",
            """            stagnated=stagnated,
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
            )
""",
        ),
        (
            "        stagnated=jnp.array(False)\n",
            """        stagnated=jnp.array(False),
        work=Work(jnp.array(1, jnp.int32), *(jnp.array(0, jnp.int32) for _ in range(7)), jnp.array(False))
""",
        ),
        (
            "return NKResult(solution=solution, stats=stats)",
            "return NKResult(solution=solution, stats=stats), final_state.work",
        ),
    ]
    if exact:
        # The oracle replaces only the Newton correction, not the residual or line search.
        source = inspect.getsource(nk.newton_krylov_solve)
        a = source.index("        dx_flat, lin_iters =")
        b = source.index("        # Line search / damping", a)
        edits[1] = (
            source[a:b],
            """        dx_flat = linear_solver(state.x_flat, -r_flat)
        lin_iters = jvps = applies = cycles = jnp.array(0, jnp.int32)
        exhausted = jnp.array(False)

""",
        )
        edits.append(
            (
                "    precond_scale: float = 1.0",
                "    precond_scale: float = 1.0,\n    linear_solver=None",
            )
        )
    return clone(nk.newton_krylov_solve, edits, _gmres_solve=gmres_with_work(), Work=Work)


def step_with_work(step, solver):
    return clone(
        step,
        [
            ("result = newton_krylov_solve(", "result, work = newton_krylov_solve("),
            ("return result.solution, result.stats", "return result.solution, result.stats, work"),
        ],
        newton_krylov_solve=solver,
    )


@lru_cache(maxsize=1)
def observed_steps():
    solver = newton_with_work()
    return tuple(step_with_work(f, solver) for f in (st.be_step, st.cn_step, st.bdf2_step))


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

    def __init__(self, sink: Callable, *, seed=42, sample_size=100):
        if not 0 <= sample_size <= 100:
            raise ValueError("sampling cap must be in [0, 100]")
        self.sink = sink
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
    ):
        if self.pending is not None:
            self.sink(self.pending)
        stage = int(stage)

        def solve(stats, work, finite, setup):
            data = {k: number(v) for record in (stats, work) for k, v in record._asdict().items()}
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


def build_driver(
    model,
    method,
    max_steps,
    save_every,
    pid,
    preconditioner,
    params,
    observer,
    max_rejections=st._DEFAULT_MAX_REJECTIONS_PER_STEP,
    *,
    rho=None,
):
    if method not in (st.IntegratorType.CN, st.IntegratorType.BDF2):
        raise ValueError("PC-M2 observes only CN and BDF2")
    be, cn, bdf2 = observed_steps()

    def observe(state, candidate, h, ratio, raw, accept, meta, status):
        del candidate
        p_stats, p_work, p, a_stats, a_work, a = meta
        stage = (
            jnp.array(0)
            if method == st.IntegratorType.CN
            else jnp.where(state.step_count == 0, 1, 2)
        )
        h_rho = (
            jax.lax.cond(accept, lambda: h * rho(state.y), lambda: jnp.zeros_like(h))
            if rho
            else jnp.zeros_like(h)
        )
        keep = io_callback(
            observer.scalar,
            jax.ShapeDtypeStruct((), jnp.bool_),
            state.t,
            h,
            state.dt_prev,
            stage,
            accept,
            ratio,
            raw,
            status,
            p_stats,
            p_work,
            st.is_finite(p),
            a_stats,
            a_work,
            st.is_finite(a),
            h_rho,
            ordered=True,
        )

        def copy():
            io_callback(observer.store, (), state.y, state.y_prev, p, a, ordered=True)

        jax.lax.cond(keep, copy, lambda: None)

    builder = clone(
        st._build_adaptive_driver,
        _DRIVER_EDITS,
        be_step=be,
        cn_step=cn,
        bdf2_step=bdf2,
        observe=observe,
    )
    return builder(
        model,
        method,
        max_steps,
        save_every,
        st.CFLParams(),
        pid,
        preconditioner,
        params,
        max_rejections,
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
        (
            "            return new_state\n",
            "            observe(state, y_new, dt_clamped, err_ratio, raw_ratio, accept, meta, new_state.status)\n"
            "            return new_state\n",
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


def _trace_loop(cond, body, initial, t_end, cap):
    def accept_one(carry):
        old, times, steps = carry
        new = body(old)
        h = jnp.minimum(old.dt, (t_end - old.t).astype(old.dt.dtype))
        accepted = new.n_accepted > old.n_accepted
        index = jnp.where(accepted, old.n_accepted, cap)
        return new, times.at[index].set(new.t), steps.at[index].set(h)

    return jax.lax.while_loop(
        lambda c: cond(c[0]),
        accept_one,
        (initial, jnp.zeros((cap,), initial.t.dtype), jnp.zeros((cap,), initial.dt.dtype)),
    )


def baseline_driver(model, method, max_steps, save_every, pid, preconditioner, params):
    """Scalar-only timing baseline. The pinned core loop has no host callbacks."""
    builder = clone(
        st._build_adaptive_driver,
        [
            (
                "final_state = lax.while_loop(cond_fn, body_fn, init_state)",
                "final_state, times, steps = trace_loop(cond_fn, body_fn, init_state, t_end, max_steps)",
            ),
            ("status=final_status\n        )", "status=final_status\n        ), times, steps"),
        ],
        trace_loop=_trace_loop,
    )
    return builder(
        model,
        method,
        max_steps,
        save_every,
        st.CFLParams(),
        pid,
        preconditioner,
        params,
        st._DEFAULT_MAX_REJECTIONS_PER_STEP,
    )
