"""Descriptive Stage C residual agreement and interleaved cycle benchmarks."""

import argparse
import functools
from pathlib import Path
from statistics import median
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks import pc_m2_observer as obs
from benchmarks import pc_m2_plan as plan
from benchmarks import pc_m2_probes as probes
from benchmarks import pc_m2_summary as summary
from benchmarks import pc_m2_worker as worker
from benchmarks import pc_m3_stage_a as stage_a
from benchmarks import pc_m3_stage_b as stage_b
from benchmarks import pc_m3_stage_c as stage_c
from benchmarks.pc_m3_bucketed_gmres import bucketed_cycle
from benchmarks.pc_m3_complete_gmres import complete_cycle
from moljax.core import newton_krylov as nk

SEED = 20261211
PERTURBATION = 1e-15


def sensor(cycle, action, rhs, zero, m, tol):
    iterate, count, trace = cycle(action, rhs, zero, m, tol)
    return iterate, count, trace


def metrics_runner(action, rhs, zero, m, tol, perturbed, clean, poison, core_hist, old_hist):
    core_x, core_k = nk._gmres_cycle(action, rhs, zero, m, tol)
    old_x, old_k = bucketed_cycle(action, rhs, zero, m, tol)
    pert_x, pert_k = nk._gmres_cycle(action, perturbed, zero, m, tol)
    _, core_trace_k, hc = sensor(core_hist, action, rhs, zero, m, tol)
    _, old_trace_k, hv = sensor(old_hist, action, rhs, zero, m, tol)
    _, pert_trace_k, hp = sensor(core_hist, action, perturbed, zero, m, tol)
    new_x, new_k, _, _ = complete_cycle(action, rhs, zero, m, tol, clean)
    nan_x, nan_k, _, hn = complete_cycle(action, rhs, zero, m, tol, poison, track_history=True)
    norm_x = jnp.linalg.norm(core_x)
    denom = jnp.where(norm_x > 0, norm_x, 1)
    errors = tuple(jnp.linalg.norm(x - core_x) / denom for x in (old_x, new_x, pert_x))
    poison_ok = jnp.all(jnp.isfinite(nan_x)) & jnp.all(nan_x == new_x) & (nan_k == new_k)
    return (
        (core_k, old_k, new_k, pert_k),
        (core_trace_k, old_trace_k, nan_k, pert_trace_k),
        (hc, hv, hn, hp),
        errors,
        poison_ok,
    )


def history_distance(reference, other):
    common = min(len(reference), len(other))
    old = np.asarray(reference[:common])
    new = np.asarray(other[:common])
    denom = np.maximum(np.abs(old), np.finfo(old.dtype).tiny)
    return float(np.max(np.abs(new - old) / denom))


def report_comparison(raw):
    counts, traced, histories, errors, poison_ok = jax.device_get(raw)
    assert tuple(map(int, counts)) == tuple(map(int, traced)), "history changed the iteration count"
    core_k, old_k, new_k, pert_k = map(int, counts)
    # The core clone stores magnitudes in the dtype of the Givens state.
    # For complex solves those magnitudes have identically zero imaginary parts.
    assert all(not np.any(np.imag(h)) for h in histories)
    core, old, new, pert = [
        np.real(h[: k + 1]).tolist() for h, k in zip(histories, counts, strict=True)
    ]
    old_err, new_err, pert_err = map(float, errors)
    noise = history_distance(core, pert)
    history_limit = max(1e-10, 10 * noise)
    iterate_limit = 10 * pert_err

    def checked(k, history, iterate):
        drift = history_distance(core, history)
        return {
            "iterations": k,
            "history": history,
            "history_relative_max": drift,
            "iterate_relative_l2": iterate,
            "final_over_initial": history[-1] / history[0],
            "count_matches": k == core_k,
            "history_pass": drift <= history_limit,
            "iterate_pass": iterate <= iterate_limit,
            "pass": k == core_k and drift <= history_limit and iterate <= iterate_limit,
        }

    return {
        "core": {"iterations": core_k, "history": core, "final_over_initial": core[-1] / core[0]},
        "perturbed": {
            "iterations": pert_k,
            "history": pert,
            "history_relative_max": noise,
            "iterate_relative_l2": pert_err,
            "final_over_initial": pert[-1] / pert[0],
        },
        "history_limit": history_limit,
        "iterate_limit": iterate_limit,
        "original_prototype": checked(old_k, old, old_err),
        "complete_variant": checked(new_k, new, new_err),
        "nan_poison": bool(poison_ok and np.isfinite(np.asarray(new)).all()),
    }


def perturb(rng, n):
    return rng.uniform(-PERTURBATION, PERTURBATION, size=n)


def three_fixtures():
    rng = np.random.default_rng(SEED)
    core_hist, old_hist = stage_b.history_cycle(), stage_c.history_variant()
    rows = []
    for name in ("real_nonnormal", "complex_nonnormal", "diagonal"):
        if name == "diagonal":
            n, m, tol = 11, 10, 0.0
            matrix = jnp.diag(jnp.arange(1.0, 12.0))
            rhs = jnp.arange(1.0, 12.0)
        else:
            n, m, tol = 16, 16, 1e-10
            matrix = jnp.diag(jnp.linspace(1.0, 4.0, n)) + jnp.diag(jnp.full(n - 1, 0.6), 1)
            rhs = jnp.linspace(1.0, 2.0, n)
            if name == "complex_nonnormal":
                matrix = matrix + 0.3j * jnp.eye(n)
                rhs = rhs + 1j * rhs[::-1]
        clean = jnp.zeros((m + 1, n), rhs.dtype)
        poison = jnp.full((m + 1, n), jnp.nan, rhs.dtype)

        @jax.jit
        def compare(matrix, rhs, pert, clean, poison):
            return metrics_runner(
                lambda v: matrix @ v,
                rhs,
                jnp.zeros_like(rhs),
                m,
                tol,
                rhs * (1 + pert),
                clean,
                poison,
                core_hist,
                old_hist,
            )

        record = report_comparison(compare(matrix, rhs, perturb(rng, n), clean, poison))
        rows.append({"fixture": name, "m": m, "tol_abs": tol, **record})
    return rows


def real_agreement(history):
    rng = np.random.default_rng(SEED)
    core_hist, old_hist = stage_b.history_cycle(), stage_c.history_variant()
    rows = []
    for tag, lookup, samples in stage_c.fixtures(history):
        problem, _, _ = worker.setup(plan.configs()[tag])

        @functools.lru_cache(maxsize=6)
        def comparison(stage, m):
            @jax.jit
            def check(start, previous, t, h, h_prev, delta, clean, poison):
                sample = {
                    "start": start,
                    "previous": previous,
                    "record": {"stage": stage, "t": t, "h": h, "h_prev": h_prev},
                }
                evaluate, product, inverse, x, _, _ = probes.linear_system(problem, sample)
                rhs = inverse(-evaluate(x))
                tol = nk.NKParams().krylov_tol * jnp.linalg.norm(rhs)

                def action(v):
                    return inverse(product(x, v))

                return (
                    tol,
                    metrics_runner(
                        action,
                        rhs,
                        jnp.zeros_like(rhs),
                        m,
                        tol,
                        rhs * (1 + delta),
                        clean,
                        poison,
                        core_hist,
                        old_hist,
                    ),
                )

            return check

        n = sum(value.size for value in samples[0]["start"].values())
        workspaces = {m: (jnp.zeros((m + 1, n)), jnp.full((m + 1, n), jnp.nan)) for m in (20, 50)}
        for sample in samples:
            record = sample["record"]
            if lookup[record["id"]] != "R_S":
                continue
            start = sample["start"]
            previous = start if sample["previous"] is None else sample["previous"]
            for m in (20, 50):
                tol, raw = comparison(record["stage"], m)(
                    start,
                    previous,
                    record["t"],
                    record["h"],
                    record["h_prev"],
                    perturb(rng, n),
                    *workspaces[m],
                )
                rows.append(
                    dict(
                        config=tag,
                        attempt=record["id"],
                        m=m,
                        tol_abs=float(tol),
                        **report_comparison(raw),
                    )
                )
        comparison.cache_clear()
        jax.clear_caches()
    assert len(rows) == 80
    return rows


def cycle_timing(history, n):
    baseline = summary.load(stage_c.DIR / "pc_m3_stage_b.json")["M"][str(n)]
    tag = baseline["case"]
    folder = history / str(stage_a.SOURCE_RUN) / f"pc-m2-trajectory-{tag}"
    summary.verify(folder)
    meta = summary.load(folder / "trajectory.json")
    assert meta["id"] == tag and meta["source"] == plan.code()
    assert min(meta["reservoirs"]["R_A"]) == baseline["attempt"]
    (sample,) = worker.unpack(folder, [baseline["attempt"]])
    p, _, _ = worker.setup(plan.configs()[tag])
    evaluate, product, inverse, x, _, _ = probes.linear_system(p, sample)
    rhs = inverse(-evaluate(x))
    zero = jnp.zeros_like(rhs)

    def action(v):
        return inverse(product(x, v))

    native = {"core": nk._gmres_cycle, "original_prototype": bucketed_cycle}
    traces = {"core": stage_b.history_cycle(), "original_prototype": stage_c.history_variant()}
    rows = []

    @functools.cache
    def functions(arm, m):
        if arm == "complete_variant":

            @functools.partial(jax.jit, donate_argnums=(3,))
            def executable(rhs, zero, tol, basis):
                x, k, basis, _ = complete_cycle(action, rhs, zero, m, tol, basis)
                return x, k, basis

            @jax.jit
            def traced(rhs, zero, tol, basis):
                x, k, _, h = complete_cycle(action, rhs, zero, m, tol, basis, track_history=True)
                return x, k, h
        else:

            def native_fn(rhs, zero, tol, basis):
                x, k = native[arm](action, rhs, zero, m, tol)
                return x, k, basis

            def traced_fn(rhs, zero, tol, basis):
                return traces[arm](action, rhs, zero, m, tol)

            executable, traced = jax.jit(native_fn), jax.jit(traced_fn)
        return executable, traced

    cases = [
        (
            "M",
            r["k"],
            r["tolerance"],
            {"core": r["m"], "original_prototype": r["m"], "complete_variant": r["m"]},
        )
        for r in baseline["records"]
    ]
    cases += [
        (
            "control_overhead",
            k,
            stage_b.fixed_tolerance(baseline["forcing_history"], k),
            {"core": 20, "complete_variant": 50},
        )
        for k in (3, 5, 20)
    ]
    bases = {
        m: jax.block_until_ready(jnp.zeros((m + 1, rhs.size), dtype=rhs.dtype))
        for m in {arms["complete_variant"] for _, _, _, arms in cases}
    }
    for group, k, tol, arms in cases:
        row = {
            "group": group,
            "N": n,
            "k": k,
            "tol_abs": tol,
            "case": tag,
            "attempt": baseline["attempt"],
            "cells": {},
        }
        cells = row["cells"]
        if tol is None:
            rows.append(row | {"status": "not_assessable"})
            continue
        for arm, m in arms.items():
            run, trace = functions(arm, m)
            basis = bases[m] if arm == "complete_variant" else None
            _, k_trace, hist = jax.block_until_ready(trace(rhs, zero, tol, basis))
            address = basis.unsafe_buffer_pointer() if arm == "complete_variant" else None
            _, k_native, returned = jax.block_until_ready(run(rhs, zero, tol, basis))
            if arm == "complete_variant":
                bases[m] = returned
            cells[arm] = {
                "m": m,
                "iterations": int(k_native),
                "trace_iterations": int(k_trace),
                "residual": float(hist[int(k_trace)]),
            }
            if address is not None:
                cells[arm]["workspace_reused"] = returned.unsafe_buffer_pointer() == address
        if any(
            c["iterations"] != k or c["trace_iterations"] != k or c["residual"] > tol
            for c in cells.values()
        ):
            rows.append(row | {"status": "not_assessable"})
            continue
        durations = {arm: [] for arm in arms}
        order = list(arms)
        for rep in range(50):
            shift = rep % len(order)
            for arm in order[shift:] + order[:shift]:
                m = arms[arm]
                run, _ = functions(arm, m)
                basis = bases[m] if arm == "complete_variant" else None
                start = perf_counter()
                _, count, returned = jax.block_until_ready(run(rhs, zero, tol, basis))
                durations[arm].append(perf_counter() - start)
                if arm == "complete_variant":
                    bases[m] = returned
                assert int(count) == k
        for arm, times in durations.items():
            cells[arm].update(
                samples=times,
                median=median(times),
                iqr=float(np.diff(np.quantile(times, [0.25, 0.75]))[0]),
            )
        rows.append(row | {"status": "complete"})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("agreement", "micro"))
    parser.add_argument("history", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    obs.check_core()
    if args.step == "agreement":
        data = {
            "seed": SEED,
            "perturbation_half_width": PERTURBATION,
            "history_metric": "maximum pointwise relative difference in projected residual norms",
            "iterate_metric": "L2 difference divided by the unperturbed core iterate norm",
            "fixtures": three_fixtures(),
            "real_cycles": real_agreement(args.history),
        }
    else:
        data = {"timing_cpu": "laptop CPU (AMD Ryzen 7 5800H)", "repetitions": 50, "rows": []}
        for n in (64, 128):
            data["rows"].extend(cycle_timing(args.history, n))
            stage_b.dump(args.output, data)
            jax.clear_caches()
    stage_b.dump(args.output, data)


if __name__ == "__main__":
    main()
