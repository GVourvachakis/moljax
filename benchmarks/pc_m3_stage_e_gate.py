"""Audit the preregistration Stage E gate on the fixed Stage C systems."""

import argparse
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks import pc_m2_probes as probes
from benchmarks import pc_m2_smoke as smoke
from benchmarks import pc_m2_worker as worker
from benchmarks import pc_m3_stage_b as base
from benchmarks import pc_m3_stage_c as stage_c
from benchmarks.pc_m3_grow_gmres import grow_cycle
from benchmarks.pc_m3_stage_c_refinement import history_distance
from moljax.core import newton_krylov as nk

SEED = 20261212
FIRST = 20
BUDGET = 50
TOL = nk.NKParams().krylov_tol


def cycle_outputs(matvec, inverse, b, tol_abs, permutation, perturbation, traced_core):
    rhs = inverse(b)
    x0 = jnp.zeros_like(rhs)

    def left(v):
        return inverse(matvec(v))

    invp = jnp.argsort(permutation)

    def permuted(v):
        return left(v[invp])[permutation]

    short, short_k = nk._gmres_cycle(left, rhs, x0, FIRST, tol_abs)
    reference, reference_k = nk._gmres_cycle(left, rhs, x0, BUDGET, tol_abs)
    x, k, grown, _ = grow_cycle(left, rhs, x0, FIRST, BUDGET, tol_abs, BUDGET)
    _, short_trace_k, short_h = traced_core(left, rhs, x0, FIRST, tol_abs)
    _, reference_trace_k, reference_h = traced_core(left, rhs, x0, BUDGET, tol_abs)
    _, e_trace_k, _, e_h = grow_cycle(
        left, rhs, x0, FIRST, BUDGET, tol_abs, BUDGET, track_history=True
    )
    pb = rhs * (1.0 + perturbation)
    x_b, k_b, h_b = traced_core(left, pb, x0, BUDGET, tol_abs)
    x_p, k_p, h_p = traced_core(permuted, rhs[permutation], x0, BUDGET, tol_abs)
    denom = jnp.linalg.norm(reference)
    denom = jnp.where(denom > 0, denom, 1.0)
    sensitivities = (
        jnp.linalg.norm(x_b - reference) / denom,
        jnp.linalg.norm(x_p[invp] - reference) / denom,
    )
    rhs_norm = jnp.linalg.norm(rhs)
    scale = jnp.where(rhs_norm > 0, rhs_norm, 1.0)

    def true_relative_residual(value):
        return jnp.linalg.norm(inverse(b - matvec(value))) / scale

    return (
        (short, reference, x),
        (short_k, reference_k, k, grown, k_b, k_p),
        (short_trace_k, reference_trace_k, e_trace_k),
        (short_h, reference_h, e_h, h_b, h_p),
        sensitivities,
        tuple(true_relative_residual(value) for value in (short, reference, x)),
        (tol_abs, tol_abs / scale),
    )


def compare(raw, archived=None):
    vectors, counts, trace_counts, histories, x_sensors, residuals, tolerances = jax.device_get(raw)
    short_k, core_k, e_k, grown, b_k, p_k = map(int, counts)
    traces_match = tuple(map(int, trace_counts)) == (short_k, core_k, e_k)
    short, core, trial = vectors
    short_h, core_h, e_h, h_b, h_p = (
        np.real(h[: k + 1])
        for h, k in zip(histories, (short_k, core_k, e_k, b_k, p_k), strict=True)
    )
    x_base_b, x_base_p = map(float, x_sensors)
    h_base_b = history_distance(core_h, h_b)
    h_base_p = history_distance(core_h, h_p)
    from_archive = (
        archived is not None
        and core_k == archived["core"]["iterations"]
        and np.array_equal(core_h, archived["core"]["projected_history"])
    )
    if from_archive:
        x_base_b, h_base_b = archived["s_b"]["x"], archived["s_b"]["h"]
        x_base_p, h_base_p = archived["s_P"]["x"], archived["s_P"]["h"]
    x_limit = 10 * max(x_base_b, x_base_p)
    h_limit = max(1e-10, 10 * max(h_base_b, h_base_p))
    abs_tol, rel_tol = map(float, tolerances)
    short_r, core_r, trial_r = map(float, residuals)
    early = short_h[-1] <= abs_tol
    short_bitwise = smoke.bitwise(short, trial) and short_k == e_k
    reference = short if early else core
    denom = float(np.linalg.norm(reference)) or 1.0
    x_diff = float(np.linalg.norm(trial - reference)) / denom
    h_diff = history_distance(short_h if early else core_h, e_h)
    if early:
        checks = {"bitwise_short": short_bitwise, "ungrown": grown == 0}
    else:
        checks = {
            "count": e_k == core_k,
            "history": h_diff <= h_limit,
            "iterate": x_diff <= x_limit,
            "residual": core_r > rel_tol or trial_r <= rel_tol,
            "grown": grown == 1,
        }
    checks["trace_counts"] = traces_match
    return {
        "reference": "core20_bitwise" if early else "core50_agreement",
        "core20_k": short_k,
        "core50_k": core_k,
        "E_k": e_k,
        "grown": grown,
        "baseline_source": "Stage C core-50 match" if from_archive else "recomputed core-50",
        "s_b": {"x": x_base_b, "h": h_base_b},
        "s_P": {"x": x_base_p, "h": h_base_p},
        "limits": {"x": x_limit, "h": h_limit, "true_residual": rel_tol},
        "E_vs_reference": {"x": x_diff, "h": h_diff},
        "true_residual": {"core20": short_r, "core50": core_r, "E": trial_r},
        "core20_projected_residual": float(short_h[-1]),
        "checks": {key: bool(value) for key, value in checks.items()},
        "pass": all(checks.values()),
    }


def fixture_raw(matrix, b, tol_abs, rng):
    traced_core = base.history_cycle()
    n = b.size

    @jax.jit
    def run(matrix, b, tol, p, noise):
        return cycle_outputs(lambda v: matrix @ v, lambda v: v, b, tol, p, noise, traced_core)

    return run(matrix, b, tol_abs, rng.permutation(n), rng.uniform(-1e-15, 1e-15, n))


def fixtures():
    prior = base.read(stage_c.DIR / "stage_c_refinement.json")["agreement"]["fixtures"]
    rng = np.random.default_rng(SEED)
    values = []
    for row in prior:
        name = row["fixture"]
        if name == "diagonal":
            matrix = jnp.diag(jnp.arange(1.0, 12.0))
            b = jnp.arange(1.0, 12.0)
        else:
            n = 16
            matrix = jnp.diag(jnp.linspace(1.0, 4.0, n)) + jnp.diag(jnp.full(n - 1, 0.6), 1)
            b = jnp.linspace(1.0, 2.0, n)
            if name == "complex_nonnormal":
                matrix = matrix + 0.3j * jnp.eye(n)
                b = b + 1j * b[::-1]
        values.append({"fixture": name} | compare(fixture_raw(matrix, b, row["tol_abs"], rng)))
    return values


def saved_system(problem, traced_core):
    @lru_cache(maxsize=3)
    def kernel(stage):
        @jax.jit
        def run(start, previous, t, h, h_prev, permutation, perturbation):
            sample = {
                "start": start,
                "previous": previous,
                "record": {"stage": stage, "t": t, "h": h, "h_prev": h_prev},
            }
            evaluate, jvp, inverse, x, _, _ = probes.linear_system(problem, sample)
            b = -evaluate(x)
            return cycle_outputs(
                lambda v: jvp(x, v),
                inverse,
                b,
                TOL * jnp.linalg.norm(inverse(b)),
                permutation,
                perturbation,
                traced_core,
            )

        return run

    return kernel


def saved(history):
    archived = base.read(stage_c.DIR / "stage_c_final.json")["agreement"]["real_cycles"]
    previous = {(r["config"], r["attempt"]): r for r in archived if r["m"] == BUDGET}
    rng = np.random.default_rng(SEED)
    traced_core = base.history_cycle()
    rows = []
    for config, cohort, samples in stage_c.fixtures(history):
        problem, _, _ = worker.setup(base.CASES[config])
        run_case = saved_system(problem, traced_core)
        for sample in samples:
            r = sample["record"]
            identifier = r["id"]
            if cohort[identifier] != "R_S":
                continue
            start = sample["start"]
            prev = sample["previous"] if sample["previous"] is not None else start
            n = sum(v.size for v in start.values())
            raw = run_case(r["stage"])(
                start,
                prev,
                r["t"],
                r["h"],
                r["h_prev"],
                rng.permutation(n),
                rng.uniform(-1e-15, 1e-15, n),
            )
            rows.append(
                {"config": config, "attempt": identifier}
                | compare(raw, previous[config, identifier])
            )
        run_case.cache_clear()
        jax.clear_caches()
    assert len(rows) == 40
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fixture_rows = fixtures()
    real = saved(args.history)
    passed = all(row["pass"] for row in fixture_rows + real)
    base.dump(
        args.output,
        {"seed": SEED, "fixtures": fixture_rows, "saved_systems": real, "gate_pass": passed},
    )
    print(
        f"Gate {'passed' if passed else 'failed'} on {len(real)} saved systems and {len(fixture_rows)} fixtures"
    )


if __name__ == "__main__":
    main()
