from copy import deepcopy
from itertools import product
from pathlib import Path

import jax
import pytest

from benchmarks import pc_c1_observer as observer
from benchmarks.pc_c1_problem import Cell, Problem
from benchmarks.pc_c1_stage1_plan import json_bytes
from benchmarks.pc_m5 import StudyPort, driver_for, failure_label, study_decision
from benchmarks.pc_m5_plan import make_plan
from benchmarks.pc_m5_preconditioner import MeanField
from moljax.core.newton_krylov import NKParams


@pytest.fixture
def float64():
    previous = jax.config.x64_enabled
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", previous)


@pytest.mark.parametrize("method,arm", tuple(product(("cn", "bdf2"), ("F0", "F1"))))
def test_fft_lowering_matches_the_stage0_program(float64, tmp_path, method, arm):
    problem, cell = Problem(4), Cell(4, method, 1e-4, nk="K0" if arm == "F0" else "K1")
    params = NKParams() if arm == "F0" else NKParams(restart=50)
    watch = observer.Observer(lambda _row: None)
    job = dict(horizon=100.0, dt0=0.01)
    spec = dict(arm=arm, newton_tol=1e-8)
    port = StudyPort(spec, job, tmp_path, problem)
    common = problem.model, cell.method_enum, 32, 32, cell.pid(), problem.preconditioner, params
    port.build(*common, watch)
    stage0 = observer.build_driver(*common, port)
    args = problem.y0, 0.0, job["horizon"], job["dt0"]
    assert port.driver.lower(*args).as_text().encode() == stage0.lower(*args).as_text().encode()


@pytest.mark.parametrize("method,arm", (("cn", "M0"), ("bdf2", "M1"), ("bdf2", "P1")))
def test_mean_field_driver_lowers_both_solves(float64, method, arm):
    problem, cell = Problem(4), Cell(4, method, 1e-4)
    watch = observer.Observer(lambda _row: None)
    driver = driver_for(arm)(
        problem.model, cell.method_enum, 32, 32, cell.pid(), MeanField(problem, arm == "P1"),
        NKParams(), watch,
    )
    assert driver.lower(problem.y0, 0.0, 100.0, 0.01).as_text()


def test_solver_failure_labels_use_the_worst_solve_and_primary_tie_break():
    floor = dict(converged=False, finite=True, final_res_norm=7e-8, krylov_budget_exhausted=True)
    budget = floor | dict(final_res_norm=1e-3)
    other = budget | dict(krylov_budget_exhausted=False)
    row = dict(cause="S", primary=floor, auxiliary=floor | dict(converged=True))
    assert failure_label(row, 1e-8) == "Floor"
    assert failure_label(row | {"auxiliary": budget}, 1e-8) == "Budget"
    assert failure_label(row | {"auxiliary": other}, 1e-8) == "Other"
    assert failure_label(row | {"primary": other, "auxiliary": budget}, 1e-8) == "Other"
    assert failure_label(row | {"primary": budget | {"final_res_norm": "NaN"}}, 1e-8) == "Budget"
    assert failure_label(row | {"cause": "E"}, 1e-8) is None


def test_plan_trims_only_as_registered_and_decision_checks_every_cell():
    plan = make_plan()
    frozen = Path("benchmarks/results/pc_m5/plan.json")
    assert frozen.read_bytes() == json_bytes(plan)
    assert not plan["fits_ceiling"]
    assert [row["removed"] for row in plan["projections"]] == [
        [], ["128² rtol 1e-6"], ["128² rtol 1e-6", "P1"],
    ]
    assert len(plan["jobs"]) == 24
    outcomes = {job["id"]: dict(failures=True, work=True, accuracy=True, controls=True) for job in plan["jobs"]}
    assert study_decision(plan, outcomes)["decision"] == "state-aware mean-field option"
    one = next(iter(outcomes))
    changed = deepcopy(outcomes)
    changed[one]["controls"] = False
    assert study_decision(plan, changed)["decision"] == "per-model option"
    changed[one]["accuracy"] = False
    assert study_decision(plan, changed)["decision"] == "negative result"
    with pytest.raises(ValueError, match="missing"):
        study_decision(plan, {})
