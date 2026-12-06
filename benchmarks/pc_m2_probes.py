"""Unregistered probe and work-model instruments for PC-M2."""

from __future__ import annotations

import hashlib
import importlib.util
import math
import random
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from benchmarks import pc_m2_observer as obs
from benchmarks import pc_mean_field_analysis as mf
from benchmarks.pc_m2_replay import first_system
from moljax.conditioning import LinearizedOperator, numerical_range
from moljax.core.preconditioners import PrecondContext

TOL = 1e-6
TARGET_CAP = 400
PR18_SHA = "20abed79fe7281891cad8c5662c8a8dd44385527b1f74b5a430d1a778c0de6d5"
COST_KEYS = ("residual_evaluations", "jvps", "preconditioner_applies")


def load_pr18(path):
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != PR18_SHA:
        raise ValueError("estimator differs from the pinned PR #18 blob")
    spec = importlib.util.spec_from_file_location("pc_m2_pr18_estimator", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def bound_count(rate, prefactor=1.0, tol=TOL):
    """Integer k for prefactor * rate**k <= tol, or None for abstention."""
    if not math.isfinite(rate) or not 0 <= rate < 1:
        return None
    if rate == 0:
        return 1
    return max(0, math.ceil((math.log(tol) - math.log(prefactor)) / math.log(rate)))


def linear_system(problem, sample):
    residual, x0, alpha, beta = first_system(problem, sample)
    flat, unravel = ravel_pytree(x0)

    def evaluate(x):
        return ravel_pytree(residual(unravel(x)))[0]

    def product(x, v):
        return jax.jvp(evaluate, (x,), (v,))[1]

    # Match the core preconditioner for this raw residual, including BDF2's scale.
    ctx = PrecondContext(grid=problem.grid, dt=beta / alpha, params=problem.model.params)

    def inverse(v):
        fields = problem.preconditioner.apply(unravel(v), ctx)
        return (1.0 / alpha) * ravel_pytree(fields)[0]

    return evaluate, product, inverse, flat, x0, beta / alpha


def delta_fft(problem, system, fields, gh):
    """Padded residual bound. Boundary rows duplicate pointwise reaction blocks."""
    interior = np.asarray(problem.stack(fields))
    n = interior.shape[0]
    nodes = np.pad(
        np.arange(n * n).reshape(n, n),
        problem.grid.n_ghost,
        mode="wrap" if problem.kind == "periodic" else "edge",
    )
    mult = np.bincount(nodes.ravel())
    blocks = mf.reaction_blocks(system, interior).reshape(-1, 2, 2)
    if not np.all(np.isfinite(blocks)) or not math.isfinite(float(gh)) or float(gh) < 0:
        return None
    if np.any(np.asarray(problem.diffusion) < 0):
        return None
    return float(gh) * float(np.max(np.sqrt(mult) * mf.norm2(blocks)))


def probes(problem, system, sample, estimator, *, side="left"):
    """Time one state. The target always uses the core left-preconditioned residual."""
    if side not in ("left", "right"):
        raise ValueError("unknown diagnostic side")
    started = perf_counter()
    evaluate, jvp, inverse, flat, fields, gh = linear_system(problem, sample)
    jax.block_until_ready(flat)
    linear_system_seconds = perf_counter() - started

    def product(v):
        return jvp(flat, v)

    clock = perf_counter()
    d = delta_fft(problem, system, fields, gh)
    delta = {
        "delta": d,
        "k": bound_count(d) if d is not None else None,
        "seconds": perf_counter() - clock,
    }

    def action(v):
        return product(inverse(v)) if side == "right" else inverse(product(v))

    clock = perf_counter()
    _, adjoint = jax.vjp(action, jnp.zeros_like(flat))

    def complexify(fn):
        return jax.jit(lambda z: fn(z.real) + 1j * fn(z.imag))

    op = LinearizedOperator(complexify(action), complexify(lambda z: adjoint(z)[0]), flat.size)
    setup = perf_counter() - clock
    clock = perf_counter()
    f = numerical_range(*op, n_angles=32, n_restarts=2, max_iters=80)
    flags = f.supports_consistent and f.corroboration_attempted
    fk = bound_count(f.disk_rate, f.cp_prefactor) if flags and not f.origin_enclosed else None
    fov = {
        "k": fk,
        "rate": obs.number(f.disk_rate),
        "prefactor": f.cp_prefactor,
        "consistent": bool(flags),
        "origin_enclosed": bool(f.origin_enclosed),
        "seconds": perf_counter() - clock,
        "setup_seconds": setup,
    }

    clock = perf_counter()
    scale, _, _ = estimator.estimate_operator_norm(op)
    points, _, _ = estimator.matrix_free_ritz_values(op)
    q = estimator.assess_targeted_pseudospectral_connectivity(
        op,
        points,
        spectrum_source="matrix-free Ritz values",
        spectrum_complete=False,
        exact_spectrum_points=False,
        operator_norm_scale=scale,
        anchor_count=len(points),
        maximum_sigma_min_evaluations=48,
    )
    # PR #18 returns no closed contour and no rate, so no k can be read from it.
    pseudo = {
        "k": None,
        "reason": q.rate_bound_reason,
        "verdict": q.verdict,
        "evals": q.sigma_min_evaluations,
        "seconds": perf_counter() - clock,
        "origin_estimate": obs.number(q.epsilon_zero_estimate),
        "path_upper": obs.number(q.eps_connect_path_upper),
        "budget_exhausted": q.evaluation_budget_exhausted,
    }

    @jax.jit
    def target():
        rhs = -evaluate(flat)
        cap = min(flat.size, TARGET_CAP)
        answer, count, _, _, cycles, exhausted = obs.gmres_with_work()(
            product, rhs, jnp.zeros_like(rhs), tol=TOL, max_iters=cap, restart=cap, M=inverse
        )
        norm = jnp.linalg.norm(inverse(rhs))
        residual = jnp.linalg.norm(inverse(rhs - product(answer)))
        return norm, residual, count, cycles, exhausted, cap

    clock = perf_counter()
    norm, res, iters, cycles, exhausted, cap = jax.device_get(target())
    finite = bool(np.isfinite(norm) and np.isfinite(res))
    target_status = (
        "defective"
        if not finite
        else "zero_rhs"
        if norm == 0
        else "valid"
        if res <= TOL * norm
        else "censored"
        if iters == TARGET_CAP
        else "defective"
    )
    trial = {
        "status": target_status,
        "iterations": int(iters),
        "cycles": int(cycles),
        "cap": int(cap),
        "relative_left_residual": obs.number(res / norm) if norm else None,
        "rhs_zero": bool(norm == 0),
        "converged": bool(res <= TOL * norm),
        "budget_exhausted": bool(exhausted),
        "seconds": perf_counter() - clock,
    }
    return {
        "diagnostic_side": side,
        "linear_system_seconds": linear_system_seconds,
        "delta_fft": delta,
        "fov": fov,
        "pseudospectrum": pseudo,
        "target": trial,
        "restarted_first_correction_iterations": (
            sample["record"]["primary"]["first_krylov_iterations"]
            if sample["record"]["primary"]["newton_iters"]
            else None
        ),
    }


def order(seed):
    rng = random.Random(seed)
    for _ in range(50):
        group = list(COST_KEYS)
        rng.shuffle(group)
        yield group


def unit_cost_session(problem, sample, seed):
    """One explicit session. Deliberately not invoked by the smoke workflow."""
    evaluate, product, inverse, x, _, _ = linear_system(problem, sample)
    v = jnp.asarray(np.random.default_rng(seed).standard_normal(x.shape), dtype=x.dtype)
    # Pass x dynamically. Jitting a zero-argument residual would allow constant folding.
    functions = dict(zip(COST_KEYS, map(jax.jit, (evaluate, product, inverse)), strict=True))
    args = ((x,), (x, v), (v,))
    samples = {k: [] for k in COST_KEYS}
    for k, arg in zip(COST_KEYS, args, strict=True):
        jax.block_until_ready(functions[k](*arg))
    steps = list(order(seed))
    for group in steps:
        for key in group:
            tick = perf_counter()
            jax.block_until_ready(functions[key](*args[COST_KEYS.index(key)]))
            samples[key].append(perf_counter() - tick)
    return {
        "seed": seed,
        "order": steps,
        "seconds": samples,
        "medians": {k: median(data) for k, data in samples.items()},
    }


def combined_costs(first, second):
    if first["seed"] == second["seed"]:
        raise ValueError("sessions need distinct seeds")
    return {k: (first["medians"][k] + second["medians"][k]) / 2 for k in COST_KEYS}


def work(records, unit):
    w = k = 0.0
    totals = dict.fromkeys(COST_KEYS, 0)
    for row in records:
        for solve in (row["primary"], row["auxiliary"]):
            costs = {key: solve[key] * unit[key] for key in COST_KEYS}
            for key in COST_KEYS:
                totals[key] += solve[key]
            w += sum(costs.values())
            k += costs["jvps"] + costs["preconditioner_applies"]
    return {"W": w, "krylov_cost": k, "krylov_share": k / w if w else None, "counts": totals}


def g_cost(records, unit, uninstrumented_warm_seconds):
    if not math.isfinite(uninstrumented_warm_seconds) or uninstrumented_warm_seconds <= 0:
        raise ValueError("need a positive warm wall time")
    measured = work(records, unit)
    ratio = measured["W"] / uninstrumented_warm_seconds
    return measured | {
        "warm_seconds": uninstrumented_warm_seconds,
        "ratio": ratio,
        "pass": 0.75 <= ratio <= 1.25,
    }


def g_cost_warm(trajectory, records, unit, expected_digest, *, warmup):
    """Warm the same driver (short endpoint allowed), then check the full run."""
    jax.block_until_ready(warmup())
    start = perf_counter()
    result = jax.block_until_ready(trajectory())
    elapsed = perf_counter() - start
    accepted = sum(row["accepted"] for row in records)
    if (
        int(result.status) != 0
        or int(result.n_accepted) != accepted
        or int(result.n_rejected) != len(records) - accepted
        or obs.digest(result.y_final) != expected_digest
    ):
        raise ValueError("G-cost core run differs from the completed observed trajectory")
    return g_cost(records, unit, elapsed)
