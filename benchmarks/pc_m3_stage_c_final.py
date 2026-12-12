"""Permutation-calibrated GMRES agreement and whole-solve timing for Stage C."""

import argparse
from functools import lru_cache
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
from benchmarks.pc_m3_complete_gmres import complete_cycle, gmres_solve
from benchmarks.pc_m3_stage_c_refinement import history_distance
from moljax.core import newton_krylov as nk

PERM_SEED = 20261212
TOL = nk.NKParams().krylov_tol
CYCLES = ("core", "permuted", "complete", "final")
SOLVERS = ("core_20", "core_50", "final_20", "final_50")
ALLOCATION = "After forming the initial left residual, before the GMRES restart loop"


def cycle_run(matvec, inverse, b, permutation, workspace, m, tol_abs, core_history):
    rhs = inverse(b)
    zero = jnp.zeros_like(rhs)

    def action(v):
        return inverse(matvec(v))

    invp = jnp.argsort(permutation)

    def permuted_action(v):
        # Conjugates both the operator and its left preconditioner by the
        # same permutation. Each is evaluated in the original coordinates.
        return action(v[invp])[permutation]

    core_x, core_k = nk._gmres_cycle(action, rhs, zero, m, tol_abs)
    p_x, p_k = nk._gmres_cycle(permuted_action, rhs[permutation], zero, m, tol_abs)
    _, core_trace_k, core_h = core_history(action, rhs, zero, m, tol_abs)
    _, p_trace_k, p_h = core_history(permuted_action, rhs[permutation], zero, m, tol_abs)
    c_x, c_k, _, c_h = complete_cycle(action, rhs, zero, m, tol_abs, workspace, track_history=True)
    f_x, f_k, _, f_h = complete_cycle(
        action,
        rhs,
        zero,
        m,
        tol_abs,
        workspace,
        track_history=True,
        fine_buckets=True,
    )
    nan_x, nan_k, _, _ = complete_cycle(
        action,
        rhs,
        zero,
        m,
        tol_abs,
        jnp.full_like(workspace, jnp.nan),
        fine_buckets=True,
    )
    rhs_norm = jnp.linalg.norm(rhs)
    x_norm = jnp.linalg.norm(core_x)
    xs = (core_x, p_x[invp], c_x, f_x)
    return (
        (core_k, p_k, c_k, f_k),
        (core_h, p_h, c_h, f_h),
        tuple(jnp.linalg.norm(x - core_x) / jnp.where(x_norm > 0, x_norm, 1) for x in xs),
        tuple(jnp.linalg.norm(inverse(b - matvec(x))) / rhs_norm for x in xs),
        tol_abs / rhs_norm,
        (core_trace_k == core_k) & (p_trace_k == p_k),
        jnp.all(jnp.isfinite(nan_x)) & jnp.all(nan_x == f_x) & (nan_k == f_k),
    )


def comparison(raw, prior):
    counts, traces, iterates, residuals, tol, trace_counts, poison = jax.device_get(raw)
    if not trace_counts:
        raise ValueError("a history trace changed the iteration count")
    assert all(not np.any(np.imag(h)) for h in traces)
    history = [np.real(h[: int(k) + 1]).tolist() for h, k in zip(traces, counts, strict=True)]
    sensitivity_b_x = prior["perturbed"]["iterate_relative_l2"]
    sensitivity_b_h = prior["perturbed"]["history_relative_max"]
    sensitivity_p_x = float(iterates[1])
    sensitivity_p_h = history_distance(history[0], history[1])
    threshold_x = 10 * max(sensitivity_b_x, sensitivity_p_x)
    threshold_h = max(1e-10, 10 * max(sensitivity_b_h, sensitivity_p_h))
    tol = float(tol)
    passes_core = residuals[0] <= tol
    entries = {}
    for i, label in enumerate(CYCLES):
        k, x, h, r = (
            int(counts[i]),
            float(iterates[i]),
            history_distance(history[0], history[i]),
            float(residuals[i]),
        )
        checks = {
            "count": k == int(counts[0]),
            "history": h <= threshold_h,
            "iterate": x <= threshold_x,
            "residual": bool(not passes_core or r <= tol),
        }
        comparisons = ((x, threshold_x), (h, threshold_h))
        if passes_core:
            comparisons += ((r, tol),)
        entries[label] = {
            "iterations": k,
            "projected_history": history[i],
            "iterate_relative_l2": x,
            "history_relative_max": h,
            "true_relative_residual": r,
            "tests": checks,
            "passed": all(checks.values()),
            "within_factor_two": any(
                limit > 0 and 0.5 <= value / limit <= 2 for value, limit in comparisons
            ),
        }
    return dict(
        s_b={"x": sensitivity_b_x, "h": sensitivity_b_h},
        s_P={"x": sensitivity_p_x, "h": sensitivity_p_h},
        limit={"iterate": threshold_x, "history": threshold_h, "true_rel_tol": tol},
        core_met_true_tolerance=bool(passes_core),
        nan_poison=bool(poison),
        prior_core_count_matches=int(counts[0]) == prior["core"]["iterations"],
        prior_core_history_drift=history_distance(prior["core"]["history"], history[0]),
        **entries,
    )


def fixture_cycle(m, tol_abs, core_history):
    @jax.jit
    def run(matrix, b, perm, workspace):
        return cycle_run(
            lambda v: matrix @ v,
            lambda v: v,
            b,
            perm,
            workspace,
            m,
            tol_abs,
            core_history,
        )

    return run


def fixture_rows(prior_file):
    rng = np.random.default_rng(PERM_SEED)
    core_history = stage_b.history_cycle()
    values = []
    for row in prior_file["fixtures"]:
        name = row["fixture"]
        m, tol_abs = row["m"], row["tol_abs"]
        n = 11 if name == "diagonal" else 16
        if name == "diagonal":
            matrix = jnp.diag(jnp.arange(1.0, 12.0))
            b = jnp.arange(1.0, 12.0)
        else:
            matrix = jnp.diag(jnp.linspace(1.0, 4.0, n)) + jnp.diag(jnp.full(n - 1, 0.6), 1)
            b = jnp.linspace(1.0, 2.0, n)
            if name == "complex_nonnormal":
                matrix = matrix + 0.3j * jnp.eye(n)
                b = b + 1j * b[::-1]

        run = fixture_cycle(m, tol_abs, core_history)

        values.append(
            dict(
                fixture=name,
                m=m,
                **comparison(
                    run(matrix, b, rng.permutation(n), jnp.zeros((m + 1, n), b.dtype)),
                    row,
                ),
            )
        )
    return values


def saved_cycle(problem, core_history):
    @lru_cache(maxsize=6)
    def for_stage(stage, m):
        @jax.jit
        def run(start, previous, t, h, h_prev, perm, workspace):
            sample = {
                "start": start,
                "previous": previous,
                "record": {"stage": stage, "t": t, "h": h, "h_prev": h_prev},
            }
            evaluate, jvp, inverse, x, _, _ = probes.linear_system(problem, sample)
            b = -evaluate(x)
            return cycle_run(
                lambda v: jvp(x, v),
                inverse,
                b,
                perm,
                workspace,
                m,
                TOL * jnp.linalg.norm(inverse(b)),
                core_history,
            )

        return run

    return for_stage


def saved_rows(history, prior_file):
    rng = np.random.default_rng(PERM_SEED)
    core_history = stage_b.history_cycle()
    before = {(r["config"], r["attempt"], r["m"]): r for r in prior_file["real_cycles"]}
    values = []
    for tag, lookup, samples in stage_c.fixtures(history):
        problem, _, _ = worker.setup(plan.configs()[tag])

        for_stage = saved_cycle(problem, core_history)

        n = sum(arr.size for arr in samples[0]["start"].values())
        workspaces = {m: jnp.zeros((m + 1, n)) for m in (20, 50)}
        for sample in samples:
            r = sample["record"]
            identifier = r["id"]
            if lookup[identifier] != "R_S":
                continue
            start = sample["start"]
            previous = start if sample["previous"] is None else sample["previous"]
            for m in (20, 50):
                raw = for_stage(r["stage"], m)(
                    start,
                    previous,
                    r["t"],
                    r["h"],
                    r["h_prev"],
                    rng.permutation(n),
                    workspaces[m],
                )
                values.append(
                    dict(
                        config=tag,
                        attempt=identifier,
                        m=m,
                        **comparison(raw, before[tag, identifier, m]),
                    )
                )
        for_stage.cache_clear()
        jax.clear_caches()
    assert len(values) == 80
    return values


def solve_inputs(history):
    for tag in (*stage_b.CONTROLS, stage_b.TIMED[0]):
        folder = history / str(stage_a.SOURCE_RUN) / f"pc-m2-trajectory-{tag}"
        summary.verify(folder)
        meta = summary.load(folder / "trajectory.json")
        assert meta["id"] == tag and meta["source"] == plan.code()
        if tag == stage_b.TIMED[0]:
            selected = summary.load(stage_c.DIR / "stage_a.json")["selected"][tag]
        else:
            selected = {"R_A": meta["reservoirs"]["R_A"]}
        cohort = {i: k for k, ids in selected.items() for i in sorted(ids)[:5]}
        rows = list(worker.unpack(folder, cohort))
        assert {r["record"]["id"] for r in rows} == set(cohort)
        yield tag, cohort, rows


def solve_kernels(problem):
    @lru_cache(maxsize=2)
    def assemble(stage):
        @jax.jit
        def prepare(start, previous, t, h, h_prev):
            sample = {
                "start": start,
                "previous": previous,
                "record": {"stage": stage, "t": t, "h": h, "h_prev": h_prev},
            }
            evaluate, _, _, point, _, _ = probes.linear_system(problem, sample)
            return point, -evaluate(point)

        return prepare

    @lru_cache(maxsize=8)
    def solver(stage, label):
        restart = int(label[-2:])
        run_gmres = nk._gmres_solve if label.startswith("core") else gmres_solve

        @jax.jit
        def run(start, previous, t, h, h_prev, point, b):
            sample = {
                "start": start,
                "previous": previous,
                "record": {"stage": stage, "t": t, "h": h, "h_prev": h_prev},
            }
            _, jvp, inverse, _, _, _ = probes.linear_system(problem, sample)
            return run_gmres(
                lambda v: jvp(point, v),
                b,
                jnp.zeros_like(b),
                TOL,
                50,
                restart,
                inverse,
            )

        return run

    return assemble, solver


def solve_timing(history, output):
    results = []
    for tag, cohort, samples in solve_inputs(history):
        problem, _, _ = worker.setup(plan.configs()[tag])

        assemble, solver = solve_kernels(problem)

        for sample in samples:
            r = sample["record"]
            start = sample["start"]
            previous = start if sample["previous"] is None else sample["previous"]
            args = (start, previous, r["t"], r["h"], r["h_prev"])
            point, b = jax.block_until_ready(assemble(r["stage"])(*args))
            args = (*args, point, b)
            executables = {}
            counts = {}
            for arm in SOLVERS:
                executables[arm] = solver(r["stage"], arm)
                _, k = jax.block_until_ready(executables[arm](*args))
                counts[arm] = int(k)
            wall = {x: [] for x in SOLVERS}
            for repeat in range(50):
                shift = repeat % len(SOLVERS)
                for arm in (*SOLVERS[shift:], *SOLVERS[:shift]):
                    begin = perf_counter()
                    _, k = jax.block_until_ready(executables[arm](*args))
                    wall[arm].append(perf_counter() - begin)
                    assert int(k) == counts[arm]
            results.append(
                {
                    "config": tag,
                    "cohort": cohort[r["id"]],
                    "attempt": r["id"],
                    "solvers": {
                        arm: {
                            "iterations": counts[arm],
                            "median": median(times),
                            "iqr": float(np.diff(np.quantile(times, [0.25, 0.75]))[0]),
                            "samples": times,
                        }
                        for arm, times in wall.items()
                    },
                }
            )
        solver.cache_clear()
        assemble.cache_clear()
        jax.clear_caches()
        stage_b.dump(
            output,
            {
                "cpu": "laptop CPU (AMD Ryzen 7 5800H)",
                "allocation": ALLOCATION,
                "selection": "Five lowest saved attempt IDs in each requested cohort",
                "rows": results,
                "repetitions": 50,
            },
        )
    assert len(results) == 25


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("agreement", "solve"))
    parser.add_argument("history", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    obs.check_core()
    if arguments.step == "solve":
        solve_timing(arguments.history, arguments.output)
        return
    archive = summary.load(stage_c.DIR / "stage_c_refinement.json")["agreement"]
    fixtures = fixture_rows(archive)
    real = saved_rows(arguments.history, archive)
    stage_b.dump(
        arguments.output,
        {
            "seed": PERM_SEED,
            "allocation": ALLOCATION,
            "fixtures": fixtures,
            "real_cycles": real,
            "gate_pass": all(r["final"]["passed"] and r["nan_poison"] for r in real + fixtures),
        },
    )


if __name__ == "__main__":
    main()
