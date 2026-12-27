"""Check the growing solver and PC-M6's use of the PC-M5 driver."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest

from benchmarks import pc_c1_run as stage0
from benchmarks.pc_c1_problem import Problem
from benchmarks.pc_c1_stage1_plan import json_bytes, read_json
from benchmarks.pc_m5 import StudyPort
from benchmarks.pc_m5_a1 import record_trajectory
from benchmarks.pc_m6 import callback_free, lowered_hash, make_problem, port_for, solve_counts
from benchmarks.pc_m6_analysis import verdict
from benchmarks.pc_m6_gmres import core_counted, grow_solve
from benchmarks.pc_m6_plan import FROZEN, PC_M5, make_plan


@pytest.fixture
def float64():
    previous = jax.config.x64_enabled
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", previous)


@pytest.mark.parametrize("long", (False, True))
def test_growth_uses_the_short_basis_or_continues_to_the_budget(float64, long):
    rng = np.random.default_rng(20261212)
    b = jnp.asarray(rng.normal(size=64))
    matrix = jnp.asarray(
        np.eye(64) + np.diag(np.full(63, -0.97), 1) if long
        else np.diag(np.linspace(1.0, 2.0, 64))
    )

    @jax.jit
    def solve(matrix, b):
        def op(x):
            return matrix @ x

        x0 = jnp.zeros_like(b)
        core = core_counted()(op, b, x0, 1e-6, 50, 50 if long else 20)
        grown = grow_solve(op, b, x0, 1e-6, 50, 20, counted=True)
        return core, grown

    core, grown = jax.block_until_ready(solve(matrix, b))
    if long:
        assert int(grown[1]) == int(core[1]) == 50
        assert int(grown[6]) == 1
        assert int(grown[7]) == 30
        assert int(grown[2]) == 52
        np.testing.assert_allclose(grown[0], core[0], rtol=5e-14, atol=5e-14)
    else:
        assert int(grown[1]) == int(core[1]) < 20
        assert int(grown[6]) == 0
        assert np.asarray(grown[0]).tobytes() == np.asarray(core[0]).tobytes()
        assert tuple(map(int, grown[1:5])) == tuple(map(int, core[1:5]))


@pytest.mark.parametrize("method,arm", (("cn", "M0"), ("bdf2", "M1")))
def test_plan_baseline_program_is_the_pc_m5_program(float64, method, arm):
    cell, = (
        cell for cell in make_plan()["jobs"][0]["cells"]
        if cell["method"] == method and cell["rtol"] == 1e-4
    )
    spec, = (r for r in cell["runs"] if r["arm"] == arm)
    problem = make_problem(cell)
    a1 = read_json(PC_M5 / "pc_m5_a1.json")["cells"][f"schnakenberg-64-43-{method}-0.0001"]
    reference = a1["job"] | {"seed": cell["seed"]}
    source, = (r for r in a1["runs"] if r["arm"] == arm)
    assert lowered_hash(cell, spec, 0, problem, port_for(spec)) == lowered_hash(
        reference, source, 0, problem, StudyPort,
    )


def test_counted_and_callback_free_growth_reach_identical_states(float64, tmp_path):
    problem = Problem(4, seed=42)
    job = {
        "size": 4, "seed": 42, "method": "cn", "rtol": 1e-4,
        "horizon": 0.006, "dt0": 0.001,
    }
    spec = {"arm": "MG", "nk": "K0", "newton_tol": 1e-8}
    cell, port, record = record_trajectory(
        job, spec, tmp_path, problem, 0, None, port_type=port_for(spec),
    )
    assert record["complete"]
    stats = solve_counts(stage0.read_rows(tmp_path / "attempts.jsonl.gz"), 1e-8)
    assert stats["gmres_cycles"] > 0
    assert stats["grown_cycles"] <= stats["gmres_cycles"]
    driver = callback_free(problem, cell, port, stage0.MAX_STEPS)
    args = problem.y0, 0.0, job["horizon"], job["dt0"]
    lowering = driver.lower(*args)
    assert "callback" not in lowering.as_text()
    clean = stage0.result_fields(jax.block_until_ready(lowering.compile()(*args)))
    assert clean == {key: record[key] for key in clean}


def test_frozen_plan_regenerates():
    plan = make_plan()
    assert FROZEN.read_bytes() == json_bytes(plan)
    assert plan["fits_ceiling"]


def test_verdict_thresholds_and_unassessed_cells():
    def run(jvps, budget=0):
        return {"jvps": jvps, "complete": True, "solver_failures": {"Budget": budget}}

    def record(key, problem, mg, m1=100, budget=0):
        return {
            "cell": key, "problem": problem, "realization": 0,
            "arms": {"MG": run(mg), "M0": run(100), "M1": run(m1, budget)},
        }

    main = [record(f"cell-{i}", "schnakenberg", 105) for i in range(8)]
    controls = [record("hopf", "hopf", 105)]
    assert verdict(main + controls)["outcome"] == "MG replaces the choice of restart"
    controls[0]["arms"]["MG"] = run(106)
    assert verdict(main + controls)["controls"]["result"] == "fails"
    controls[0]["arms"]["MG"] = run(105)
    for row in main[:2]:
        row["arms"]["M1"] = run(100, 1)
    assert verdict(main + controls)["work"]["result"] == "holds"
    main[2]["arms"]["M1"] = run(100, 1)
    assert verdict(main + controls)["outcome"] == "not assessed"
    main[3]["arms"]["MG"] = run(100, 1)
    assert verdict(main + controls)["outcome"] == "negative result"
