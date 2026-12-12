"""Smoke and solver-activation tests for the registered Stage D harness."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from benchmarks import pc_m2_probes, pc_m2_smoke
from benchmarks import pc_m3_stage_d as study
from benchmarks.pc_m3_complete_gmres import gmres_solve
from benchmarks.pc_m3_stage_c_final import cycle_run
from benchmarks.pc_m3_stage_c_refinement import history_distance
from moljax.core import newton_krylov as nk
from moljax.core import stepping as st


@pytest.fixture(autouse=True)
def x64():
    previous = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", previous)


@pytest.mark.parametrize("arm", study.ARMS)
def test_stage_d_n8_smoke(arm):
    row, fields = study.trajectory(study.base.CONTROLS[-1], arm, smoke=True)
    assert row["status"] == "complete"
    assert row["accepted"] > 0
    assert row["counts"]["jvps"] > 0
    assert row["solver"] == study.linear_solver(arm)
    assert all(np.isfinite(v).all() for v in fields.values())


@pytest.mark.parametrize("arm", ("D0", "D1"))
@pytest.mark.parametrize("method_name", ("cn", "bdf2"))
def test_stage_d_observer_is_bitwise_for_core_arms(arm, method_name):
    config = f"turing_64_periodic_{method_name}_0.0001_D1"
    problem, method, pid = study.setup(config, arm, smoke=True)
    totals = study.base.Totals()
    observed, observer = study.observed_driver(problem, method, pid, arm, 64, 1, totals)
    plain = study.plain_driver(problem, method, pid, arm, 64, 1)
    args = (problem.y0, 0.0, 0.06, 0.01)
    want = jax.block_until_ready(plain(*args))
    got = jax.block_until_ready(observed(*args))
    jax.effects_barrier()
    observer.finish(got.status)
    assert int(want.status) == st.StatusCode.SUCCESS
    assert pc_m2_smoke.bitwise(got, want)


def test_stage_d_variant_is_active_and_passes_registered_agreement():
    # Stage C attempt 19747 is a reproducible roundoff-sensitive system, frozen
    # here so fork CI needs neither Actions artifacts nor a trajectory run.
    source = Path(__file__).with_name("fixtures") / "pc_m3_active_cycle.npz"
    with np.load(source, allow_pickle=False) as archive:
        sample = {
            field: {
                k.removeprefix(f"{field}_"): archive[k]
                for k in archive
                if k.startswith(f"{field}_")
            }
            for field in ("start", "previous")
        }
        sample["record"] = {k: archive[k].item() for k in ("id", "t", "h", "h_prev", "stage")}
    config = "schnakenberg_64_periodic_bdf2_1e-06_D1"
    problem, _, _ = study.setup(config, "D1")
    rng = np.random.default_rng(20261212)
    n = sum(v.size for v in sample["start"].values())
    m, tol = 50, nk.NKParams().krylov_tol
    noise = rng.uniform(-1e-15, 1e-15, size=n)
    perm = rng.permutation(n)
    trace = study.base.history_cycle()

    def solve(sample, noise, perm):
        evaluate, jvp, inverse, point, _, _ = pc_m2_probes.linear_system(problem, sample)
        b = -evaluate(point)

        def op(v):
            return jvp(point, v)

        def left(v):
            return inverse(op(v))

        x0 = jnp.zeros_like(b)
        rhs = inverse(b)
        tol_abs = tol * jnp.linalg.norm(rhs)
        core, k_core = nk._gmres_solve(op, b, x0, tol, m, m, inverse)
        variant, k_variant = gmres_solve(op, b, x0, tol, m, m, inverse)
        perturb_x, perturb_k, perturb_h = trace(left, rhs * (1.0 + noise), x0, m, tol_abs)
        cycle = cycle_run(op, inverse, b, perm, jnp.zeros((m + 1, n)), m, tol_abs, trace)
        rel = jnp.linalg.norm(variant - core) / jnp.linalg.norm(core)
        perturb_rel = jnp.linalg.norm(perturb_x - core) / jnp.linalg.norm(core)
        core_res = jnp.linalg.norm(inverse(b - op(core))) / jnp.linalg.norm(rhs)
        variant_res = jnp.linalg.norm(inverse(b - op(variant))) / jnp.linalg.norm(rhs)
        return (
            core,
            variant,
            k_core,
            k_variant,
            cycle,
            perturb_k,
            perturb_h,
            rel,
            perturb_rel,
            core_res,
            variant_res,
        )

    # Integrator stage is a static label. Keep it outside the argument pytree.
    record = sample.pop("record")

    @jax.jit
    def run(start, previous, noise, permutation):
        return solve({"start": start, "previous": previous, "record": record}, noise, permutation)

    (
        core,
        variant,
        k_core,
        k_variant,
        cycle,
        perturb_k,
        perturb_h,
        rel,
        perturb_rel,
        core_res,
        variant_res,
    ) = jax.device_get(run(sample["start"], sample["previous"], noise, perm))
    counts, traces, iterates, _, _, trace_counts, poison = cycle
    assert trace_counts and poison
    assert k_core == k_variant == counts[0] == counts[3]
    assert not pc_m2_smoke.bitwise(core, variant)

    def history(i):
        return traces[i][: counts[i] + 1]

    s_b_h = history_distance(history(0), perturb_h[: perturb_k + 1])
    s_p_h = history_distance(history(0), history(1))
    assert history_distance(history(0), history(3)) <= max(1e-10, 10 * max(s_b_h, s_p_h))
    assert rel <= 10 * max(perturb_rel, iterates[1])
    assert core_res > tol or variant_res <= tol
