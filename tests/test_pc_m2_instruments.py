"""Unregistered, small fixtures only."""

import random
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree

from benchmarks import pc_m2_observer as obs
from benchmarks import pc_m2_probes as probes
from benchmarks import pc_m2_replay as replay
from benchmarks import pc_m2_smoke as smoke
from moljax.core.newton_krylov import NKParams, NKStats


@pytest.fixture(autouse=True)
def x64():
    previous = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", previous)


def test_exact_counts_on_a_linear_residual():
    class Unit:
        def apply(self, x, _):
            return x

    result, work = obs.newton_with_work()(
        lambda x: {"x": x["x"] - 2},
        {"x": jnp.zeros(1)},
        None,
        {},
        preconditioner=Unit(),
    )
    assert result.stats.converged
    assert (int(result.stats.newton_iters), int(result.stats.lin_iters)) == (1, 1)
    assert tuple(map(int, work)) == (3, 3, 4, 1, 0, 1, 1, 0, 0)


def test_krylov_exhaustion_uses_exit_residual_even_at_one_iteration():
    x = jnp.ones(2)
    fn = obs.gmres_with_work()
    good = fn(lambda v: v, x, jnp.zeros_like(x), tol=1e-6, max_iters=1, restart=1)
    bad = fn(
        lambda v: v * jnp.asarray([1.0, 2.0]),
        x,
        jnp.zeros_like(x),
        tol=1e-6,
        max_iters=1,
        restart=1,
    )
    assert int(good[1]) == int(bad[1]) == 1
    assert not good[-1] and bad[-1]


@pytest.mark.parametrize("method,basis", (("cn", "periodic"), ("bdf2", "periodic")))
@pytest.mark.parametrize("force_s", (False, True))
def test_adaptive_observer_is_bitwise_and_logs_both_solve_counts(method, basis, force_s):
    # The worst case is cut to one restarted dimension and one Newton correction.
    params = NKParams(max_newton_iters=1, max_krylov_iters=1, restart=1) if force_s else NKParams()
    p, _, plain, logged, observer, rows = smoke.fixture(method, basis, params)
    assert smoke.bitwise(plain(), logged())
    expected = "S" if force_s else "E"
    assert any(row["cause"] == expected for row in rows)
    sample = (
        next(s for s in observer.samples.values() if s["record"]["cause"] == "S")
        if force_s
        else next(s for s in observer.samples.values() if s["record"]["accepted"])
    )
    pair = replay.replay(p, "turing", sample, params)
    for kind, (_, stats, work) in zip(("primary", "auxiliary"), pair, strict=True):
        row = sample["record"][kind]
        assert int(stats.lin_iters) == row["lin_iters"]
        assert (
            int(work.jvps)
            == row["jvps"]
            == row["lin_iters"] + row["gmres_cycles"] + row["newton_iters"]
        )
        assert int(work.preconditioner_applies) == row["jvps"] + row["newton_iters"]
    assert rows[-1]["terminal_status"] is not None
    assert len(observer.samples) <= 200


@pytest.mark.parametrize("method,basis", smoke.FIXTURES)
def test_padded_lu_matches_jvp_and_newton_replay(method, basis):
    p, params, _, logged, o, _ = smoke.fixture(method, basis)
    logged()
    eligible = [s for s in o.samples.values() if s["record"]["accepted"]]
    sample = eligible[-1]
    f, x, alpha, beta = replay.first_system(p, sample)
    flat, unravel = ravel_pytree(x)
    v = np.random.default_rng(42).standard_normal(flat.shape)
    prod = jax.jvp(lambda xx: ravel_pytree(f(unravel(xx)))[0], (flat,), (jnp.asarray(v),))[1]
    mat = replay.SparseNewton(p, "turing").matrix(flat, float(alpha), float(beta))
    np.testing.assert_allclose(mat @ v, prod, rtol=1e-12, atol=1e-12)
    compare = smoke.compare_replays(p, sample, params)
    for out in (compare[k] for k in ("primary", "auxiliary")):
        assert out["bitwise_stats"] and out["bitwise_result"], compare
        assert out["converged"] and out["relative_difference"] <= 1e-10, compare
        if out["oracle_newton"] > out["gmres_newton"]:
            pytest.xfail(f"oracle took more Newton iterations: {compare}")


def test_cost_model_with_synthetic_counts_and_no_timing(monkeypatch):
    unit = dict(zip(probes.COST_KEYS, (1.0, 2.0, 3.0), strict=True))
    costs = probes.combined_costs({"seed": 42, "medians": unit}, {"seed": 43, "medians": unit})
    counts = dict(zip(probes.COST_KEYS, (3, 3, 4), strict=True))
    assert probes.g_cost([{"primary": counts, "auxiliary": counts}], costs, 42)["pass"]
    assert not probes.g_cost([{"primary": counts, "auxiliary": counts}], costs, 1)["pass"]
    trajectory = SimpleNamespace(
        status=0, n_accepted=1, n_rejected=0, y_final={"u": np.array([3.0])}
    )
    ticks = iter((0.0, 42.0, 0.0, 42.0))
    monkeypatch.setattr(probes, "perf_counter", lambda: next(ticks))
    rows = [{"primary": counts, "auxiliary": counts, "accepted": True}]
    assert probes.g_cost_warm(
        lambda: trajectory, rows, costs, obs.digest(trajectory.y_final), warmup=lambda: None
    )["pass"]
    with pytest.raises(ValueError, match="differs"):
        probes.g_cost_warm(lambda: trajectory, rows, costs, "invalid", warmup=lambda: None)
    for row in probes.order(42):
        assert sorted(row) == sorted(probes.COST_KEYS)
    assert list(probes.order(42)) == list(probes.order(42)) != list(probes.order(43))
    assert probes.bound_count(0.0) == 1
    assert probes.bound_count(0.1, 2.0) == 7
    assert probes.bound_count(1.0) is None


def test_sampling_is_seeded_and_storage_is_bounded():
    observer = obs.Observer(lambda _: None, seed=7)
    store = {"u": np.zeros((2, 2))}
    work = obs.Work(*(0 for _ in range(9)))
    eligible = {"R_A": list(range(1, 400, 2)), "R_S": list(range(0, 400, 2))}
    selected = {}
    for key, values in eligible.items():
        rng = random.Random(observer.seeds[key])
        expected = values[:100]
        for j, i in enumerate(values[100:], 100):
            slot = rng.randrange(j + 1)
            if slot < 100:
                expected[slot] = i
        selected[key] = expected
    for i in range(400):
        solve = NKStats(converged=bool(i % 2), lin_iters=0, newton_iters=0, final_res_norm=1.0)
        if observer.scalar(
            0.0, 1.0, 1.0, 2, bool(i % 2), 1.0, 1.0, 1, solve, work, True, solve, work, True, 2.0
        ):
            observer.store(store, store, store, store)
        assert len(observer.samples) <= 200
    assert observer.reservoirs == selected
    assert set(observer.samples) == set(selected["R_A"]) | set(selected["R_S"])
    assert all(s["previous"] is not None for s in observer.samples.values())
    assert all(observer.samples[i]["record"]["h_rho"] == 2 for i in selected["R_A"])


def test_scalar_baseline_trace_and_rho():
    from benchmarks import pc_m2_laptop as laptop
    from benchmarks import pc_m2_plan as plan

    row = plan.configs()["turing_64_periodic_cn_0.0001_D1"] | {"N": 8}
    result = laptop.warm_gate(row, dict.fromkeys(probes.COST_KEYS, 1.0), short=True)
    assert result["accepted"] >= 2
    assert all(result["comparisons"].values()), result


def test_v3_plan_select_replay_and_ranks():
    from benchmarks import pc_m2_plan as plan
    from benchmarks import pc_m2_summary as summary
    from benchmarks import pc_m2_worker as worker

    configs = plan.configs()
    assert len(configs) == 78
    assert sum(r["id"] != r["primary"] for r in configs.values()) == 6
    assert (
        sum(r["D"] == 1 and r["N"] == 64 and r["id"] == r["primary"] for r in configs.values())
        == 20
    )
    rows = [
        {"accepted": True, "primary": {"newton_iters": 1}, "h_rho": value, "id": i}
        for i, value in enumerate((2.0, 10.0, 3.0, 10.0, 4.0))
    ]
    assert worker.selected(rows) == [1, 2]
    assert summary.ranks([1, 2, 2, float("inf")]) == [2, 5, 5, 8]
    assert summary.spearman([1, 2, 2], [3, 5, 5]) == 1
    assert summary.spearman([2, 2, 2], [1, 2, 3]) is None
    status = 6
    assert obs.rejection(False, 10, {"converged": False}, {}, status) == "O-terminal"
