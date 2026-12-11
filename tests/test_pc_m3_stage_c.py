"""Small replay and real/complex active-prefix cycle checks for Stage C."""

import copy

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from benchmarks import pc_m2_observer as obs
from benchmarks import pc_m2_plan as plan
from benchmarks import pc_m2_replay
from benchmarks import pc_m2_worker as worker
from benchmarks import pc_m3_stage_a as stage_a
from benchmarks import pc_m3_stage_b as b
from benchmarks import pc_m3_stage_c as c
from benchmarks.pc_m3_bucketed_gmres import bucketed_cycle
from moljax.core import newton_krylov as nk


@pytest.fixture(autouse=True)
def x64():
    previous = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", previous)


@pytest.mark.parametrize("complex_fixture", [False, True])
def test_bucketed_cycle_matches_core_on_nonnormal_operator(complex_fixture):
    n = 16
    matrix = jnp.diag(jnp.linspace(1.0, 4.0, n)) + jnp.diag(jnp.full(n - 1, 0.6), 1)
    rhs = jnp.linspace(1.0, 2.0, n)
    if complex_fixture:
        matrix = matrix + 0.3j * jnp.eye(n)
        rhs = rhs + 1j * rhs[::-1]
    tol = 1e-10
    x0 = jnp.zeros_like(rhs)

    def action(v):
        return matrix @ v

    core, i = jax.jit(lambda: nk._gmres_cycle(action, rhs, x0, n, tol))()
    variant, j = jax.jit(lambda: bucketed_cycle(action, rhs, x0, n, tol))()
    assert int(i) == int(j) > 8
    assert np.linalg.norm(np.asarray(variant - core)) <= 1e-12 * np.linalg.norm(np.asarray(core))
    assert np.linalg.norm(np.asarray(action(variant) - rhs)) <= tol * 1.01


def test_wrapper_decouples_only_ghost_rows_and_trace_preserves_replay():
    config = plan.configs()["schnakenberg_64_periodic_cn_0.0001_D1"] | {"N": 8}
    problem, _, _ = worker.setup(config)
    y = problem.y0
    wrapped = copy.copy(problem)
    wrapped.model = c.InteriorRhs(problem.model)
    direct, zeroed = problem.model.rhs(y, 0.0), wrapped.model.rhs(y, 0.0)
    for name in y:
        np.testing.assert_array_equal(c.interior(direct)[name], c.interior(zeroed)[name])
    assert float(c.ghost_share(zeroed)) == 0.0
    assert float(c.ghost_share(direct)) > 0.0

    sample = {
        "start": y,
        "previous": None,
        "record": {"stage": "cn", "t": 0.0, "h": 0.001, "h_prev": 0.001},
    }
    trace = c.GhostTracer()
    plain = pc_m2_replay.replay(problem, "schnakenberg", sample, nk.NKParams())
    measured, rows = trace.replay(problem, "schnakenberg", sample, nk.NKParams())
    prior_trace, _ = stage_a.Tracer().replay(problem, "schnakenberg", sample, nk.NKParams())
    for original, traced, instrumented, iterations in zip(
        plain, prior_trace, measured, rows, strict=True
    ):
        # Stage A's restart callbacks already affect last-bit rounding of the
        # untraced replay. The ghost diagnostics preserve that traced replay.
        assert obs.digest(traced[0]) == obs.digest(instrumented[0])
        assert traced[1:] == instrumented[1:]
        assert original[1][:3] == instrumented[1][:3]
        assert original[2] == instrumented[2]
        assert c.difference(original[0], instrumented[0])["abs_l2"] <= 1e-12
        assert all(0 <= r["ghost_share_left_rhs"] <= 1 for r in iterations)

    # History probes used by M′ do not change the returned variant iterate.
    fn = c.history_variant()
    core_history = b.history_cycle()
    rhs = jnp.arange(1.0, 12.0)

    def action(x):
        return jnp.arange(1.0, 12.0) * x

    for cycle, history in ((bucketed_cycle, fn), (nk._gmres_cycle, core_history)):
        x, i = jax.jit(lambda fn=cycle: fn(action, rhs, jnp.zeros_like(rhs), 10, 0.0))()
        x2, j, _ = jax.jit(lambda fn=history: fn(action, rhs, jnp.zeros_like(rhs), 10, 0.0))()
        assert int(i) == int(j)
        np.testing.assert_array_equal(x, x2)
