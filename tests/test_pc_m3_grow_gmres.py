"""Small regressions and unregistered N=8 smokes for Stage E."""

import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from benchmarks import pc_m2_smoke as smoke
from benchmarks import pc_m2_worker as worker
from benchmarks import pc_m3_grow_gmres as grow
from benchmarks import pc_m3_stage_b as base
from benchmarks import pc_m3_stage_e as study
from benchmarks import pc_m3_stage_e_gate as gate
from moljax.core import newton_krylov as nk
from moljax.core import stepping as st


@pytest.fixture(autouse=True)
def x64():
    old = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", old)


def test_iteration_body_comes_from_pinned_core():
    _, body, _ = grow.core_cycle_parts()
    source = inspect.getsource(nk._gmres_cycle)
    assert source.count(body) == 1
    assert body.startswith("    def body(state):\n")
    assert body.rstrip().endswith("return V, H.at[:, k].set(h), Q, g, k + 1")


def diagonal(v):
    return jnp.linspace(1.0, 2.0, v.size) * v


def test_small_solve_finishes_bitwise_like_core():
    b = jnp.linspace(1.0, 2.0, 32)
    expected = nk._gmres_solve(diagonal, b, jnp.zeros_like(b), 1e-6, 50)
    actual = grow.gmres_with_work(diagonal, b, jnp.zeros_like(b), 1e-6, 50)
    assert 0 < int(actual[1]) < 20 and int(actual[-1]) == 0
    assert smoke.bitwise(expected, actual[:2])


@pytest.mark.parametrize("complex_input", [False, True])
def test_grown_real_and_complex_cycles_pass_the_agreement_rule(complex_input):
    n = 64
    rng = np.random.default_rng(gate.SEED)
    offdiag = -0.75 + 0.08j if complex_input else -0.75
    matrix = jnp.eye(n) + jnp.diag(jnp.full(n - 1, offdiag), 1)
    b = jnp.asarray(rng.normal(size=n))
    if complex_input:
        b = b + 1j * b[::-1]
    absolute_target = 1e-6 * jnp.linalg.norm(b)
    result = gate.compare(gate.fixture_raw(matrix, b, absolute_target, rng))
    assert result["pass"], result
    assert result["grown"] == 1
    assert 20 < result["E_k"] == result["core50_k"] <= 50


@pytest.mark.parametrize("budget", [0, 10, 20, 21, 35, 50])
def test_n8_linear_smoke_respects_budget(budget):
    b = jnp.zeros((64,)).at[-1].set(1.0)
    x0 = jnp.zeros_like(b)

    def cycle(v):
        return v - 0.9 * jnp.pad(v[1:], (0, 1))

    plain = grow.gmres_solve(cycle, b, x0, 1e-14, budget)
    observed = grow.gmres_with_work(cycle, b, x0, 1e-14, budget)
    assert smoke.bitwise(plain, observed[:2])
    assert 0 <= int(plain[1]) <= budget
    if budget <= 20:
        assert smoke.bitwise(plain, nk._gmres_solve(cycle, b, x0, 1e-14, budget))
        assert int(observed[-1]) == 0
    else:
        assert int(observed[-1]) == 1


@pytest.mark.parametrize(
    "arm,method_name", [(arm, "cn") for arm in study.CONTROL_ARMS] + [("E", "bdf2")]
)
def test_n8_trajectory_smoke(arm, method_name):
    config = f"turing_64_periodic_{method_name}_0.0001_D1"
    problem, method, pid = worker.setup(base.CASES[config] | {"N": 8})
    plain = study.plain_driver(problem, method, pid, arm, 64, 64)
    totals = study.Totals()
    observed, observer = study.observed_driver(problem, method, pid, arm, 64, 64, totals)
    args = (problem.y0, 0.0, 0.06, 0.01)
    expected = jax.block_until_ready(plain(*args))
    actual = jax.block_until_ready(observed(*args))
    jax.effects_barrier()
    observer.finish(actual.status)
    assert int(actual.status) == st.StatusCode.SUCCESS
    assert float(actual.t_final) == 0.06
    assert int(actual.n_accepted) > 0
    assert smoke.bitwise(expected, actual)
    assert totals.counts["jvps"] > 0
