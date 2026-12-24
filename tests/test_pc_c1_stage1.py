"""Stage 1 planning, instrument pass-through and outcome rules."""

import math
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest

from benchmarks import pc_c1_run as stage0
from benchmarks.pc_c1_hooks import Arm
from benchmarks.pc_c1_problem import Cell
from benchmarks.pc_c1_stage1_analysis import (
    accuracy_verdict,
    carried,
    make_carry,
    point_valid,
    work_ratio,
    work_verdict,
)
from benchmarks.pc_c1_stage1_job import bind_count, fidelity_gate, summarize_attempts
from benchmarks.pc_c1_stage1_plan import (
    CAPS,
    PILOT_SPLIT,
    SPLIT_KEY,
    TREATMENTS,
    initial_step,
    pilot_plan,
    pilot_prices,
    split_jobs,
)
from benchmarks.pc_c1_stage1_run import ARM_CONFIG, TrajectoryPort

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("arm", ("B", *TREATMENTS))
def test_replicates_are_distinct_binary64_neighbors_at_or_below_bound(arm):
    values = tuple(initial_step(arm, replicate) for replicate in (0, 1, 2))
    assert all(type(value) is float for value in values)
    assert values[0] == min(0.01, CAPS.get(arm, 1.0))
    assert values[0] > values[1] > values[2]
    assert math.nextafter(values[0], 0) == values[1]
    assert math.nextafter(values[1], 0) == values[2]


def test_short_run_attempts_exact_requested_step(tmp_path):
    port = TrajectoryPort("C90", 2, 0.06, tmp_path)
    record = port.record(Cell(8, "cn", 1e-4), tmp_path, short=True)
    assert record["attempted_dt0"] == record["requested_dt0"] == initial_step("C90", 2)
    rows = list(stage0.read_rows(tmp_path / "attempts.jsonl.gz"))
    assert rows[0]["h"] == port.dt0
    assert all("h" in row and "h_prev" in row for row in rows)


@pytest.mark.parametrize("name", ("B", *TREATMENTS, "B6", "B8"))
def test_entry_point_passes_only_registered_static_changes(tmp_path, name):
    assert ARM_CONFIG == {"H1": Arm(hold=True), "M": Arm(memory=(0.7, 5, 1.2))}
    cap = CAPS.get(name, 1.0)
    port = TrajectoryPort(name, 0, 100.0, tmp_path)
    observed = {}

    def capture(*args, **kwargs):
        observed.update(pid=args[4], kwargs=kwargs)
        return object()

    port.build_driver = capture
    pid = Cell(8, "cn", 1e-4).pid()
    port.build(SimpleNamespace(grid=None), "cn", 64, 64, pid, None, None, None, instruments=True)
    assert observed["pid"].dt_max == cap
    assert observed["pid"].rtol == pid.rtol
    assert observed["kwargs"] == (
        {"instruments": True, "arm": ARM_CONFIG[name]} if name in ARM_CONFIG
        else {"instruments": True}
    )
    if name == "B":
        assert observed["pid"] is pid


def test_baseline_endpoint_and_stream_match_stage0(tmp_path):
    cell = Cell(8, "bdf2", 1e-4)
    original, online = tmp_path / "stage0", tmp_path / "stage1"
    before = stage0.run_baseline(cell, original, short=True)
    after = TrajectoryPort("B", 0, 0.06, online).record(cell, online, short=True)
    for field in ("core_status", "accepted", "rejected", "final_time", "endpoint_sha256"):
        assert before[field] == after[field]
    assert stage0.first_difference(
        original / "attempts.jsonl.gz", online / "attempts.jsonl.gz"
    ) is None


def test_carry_identity_and_exact_end():
    advance = make_carry(lambda state, time, step: {"u": time + step, "v": time + step})
    state = {"u": jnp.float64(9.0), "v": jnp.float64(4.0)}
    unchanged, zero, count = carried(advance, state, 0.25, 0.25)
    assert unchanged is state and zero == {"u": 0.0, "v": 0.0} and count == 0
    end = math.nextafter(0.25012, 1.0)
    fine, checks, count = carried(advance, state, 0.25, end)
    assert float(fine["u"]) == end
    assert count == 4 and checks == {"u": 0.0, "v": 0.0}


def test_carry_compares_coarse_against_fine_on_a_manufactured_problem():
    advance = make_carry(lambda state, _, step: {key: value * (1 + step) for key, value in state.items()})
    start, end = 0.25, 0.25012
    state = {"u": jnp.float64(1.0), "v": jnp.float64(2.0)}
    fine, checks, count = carried(advance, state, start, end)
    expected_coarse = (1 + (end - start) / count) ** count
    expected_fine = (1 + (end - start) / (2 * count)) ** (2 * count)
    assert float(fine["u"]) == pytest.approx(expected_fine)
    expected_check = abs(expected_coarse - expected_fine) / expected_fine
    # Each difference subtracts two state values near one, so price the
    # roundoff in state units rather than in units of their difference.
    state_roundoff = 16 * math.ulp(1.0)
    assert checks["u"] == pytest.approx(expected_check, abs=state_roundoff)
    assert checks["v"] == pytest.approx(expected_check, abs=state_roundoff)


def test_bind_counts_and_terminal_exclusion():
    proposal = {"attempted_next": 1.0, "pre_hook": 2.0, "hook": 1.0, "clipped": CAPS["C90"]}
    assert bind_count(proposal, "H1") == bind_count(proposal, "M") == 1
    assert bind_count(proposal, "C90") == 1 and bind_count(proposal, "C150") == 0
    assert bind_count(proposal, "B") == 0
    assert bind_count(proposal | {"hook": 2.0}, "M") == 0
    assert all(bind_count(proposal | {"attempted_next": None}, arm) == 0 for arm in TREATMENTS)


def test_episode_statistics_use_the_first_rejection_after_an_accept():
    causes = ("S", "S", None, "S", None, "E", "S", None, None, "S")
    h = (2, 1, 1, 3, 1, 5, 9, 1, 1, 6)
    solve = {"jvps": 5, "residual_evaluations": 2, "rhs_setup": 1, "termination_cause": "converged"}
    rows = (
        {"h": step, "cause": cause, "accepted": cause is None, "t": 0.0,
         "proposal": {}, "primary": solve, "auxiliary": solve}
        for cause, step in zip(causes, h, strict=True)
    )
    summary = summarize_attempts(rows, "B")
    assert summary["s_episode_pairs"] == 2
    assert summary["gap_1_share"] == 0.5
    assert summary["median_anchor_ratio"] == 1.75
    assert summary["jvps"] == 100
    assert summary["residual_evaluations"] == 60


def test_accuracy_guard_requires_valid_points_and_failure_takes_precedence():
    passed = {"m": 0.01, "d_A": 0.02, "valid": True}
    failed = passed | {"d_A": 0.021}
    invalid = failed | {"valid": False}
    assert point_valid(0.01, 0.02, (0.0, 1e-5, 0.0))
    assert not point_valid(0.01, 0.02, (0.0, 1.1e-5, 0.0))
    assert not point_valid(0.0, 0.0, (0.0, 0.0, 0.0))
    assert accuracy_verdict([passed] * 8) == "PASS"
    assert accuracy_verdict([passed] * 7 + [invalid]) == "INCONCLUSIVE"
    assert accuracy_verdict([failed, invalid]) == "FAIL"
    assert accuracy_verdict([], False) == "NOT ASSESSED"


def test_failed_fidelity_and_incomplete_work():
    reference = {
        "core_status": 0, "horizon": 100.0, "final_time": 100.0, "accepted": 3,
        "rejected": 2, "endpoint_sha256": "example", "complete": True, "jvps": 20,
    }
    assert fidelity_gate(reference, reference)["outcome"] == "pass"
    assert fidelity_gate(reference, reference | {"accepted": 4})["outcome"] == "fail"
    assert fidelity_gate(reference, reference | {"final_time": 90})["outcome"] == "unassessed"
    assert work_ratio(reference | {"complete": False}, reference) is None
    assert work_ratio(reference | {"jvps": 16}, reference) == 0.8
    assert work_verdict([0.85, None]) == "Unassessable"
    assert work_verdict([0.85, 0.81]) == "Saving"
    assert work_verdict([1 / 0.85, 1.2]) == "Cost"
    assert work_verdict([0.85, 1.01]) == "Within noise"


def test_prelaunch_plan_reproduces_the_registered_split_and_cost():
    plan = pilot_plan()
    assert len(plan["jobs"]) == 9
    halves = [job for job in plan["jobs"] if job["cell"]["key"] == SPLIT_KEY]
    assert tuple(tuple(job["order"][3:]) for job in halves) == PILOT_SPLIT
    assert all(job["order"][:3] == ["B", "fidelity", "B6"] for job in halves)
    assert round(plan["unsplit_seconds"][SPLIT_KEY] / 60, 3) == 302.770
    assert [round(job["projected_seconds"] / 60, 3) for job in halves] == [153.922, 163.366]


def test_split_b6_projection_maximizes_each_adjusted_quantity_separately():
    cell = {"key": SPLIT_KEY}
    complete = {"state": "finished", "final_time": 2.5, "horizon": 2.5}
    deadline = {"state": "deadline", "final_time": 1.25, "horizon": 2.5}
    jobs = [
        {"cell": cell, "runs": {"B": complete | {"seconds": 50}, "B6": deadline | {"seconds": 30}}},
        {"cell": cell, "runs": {"B": complete | {"seconds": 100}, "B6": complete | {"seconds": 70}}},
    ]
    assert pilot_prices(jobs)[SPLIT_KEY]["B6"] == {"seconds": 70, "relative_to_B": 1.2}
    jobs[0]["runs"]["B6"]["final_time"] = 0
    assert pilot_prices(jobs) is None


def test_full_job_split_keeps_comparator_local_and_flags_single_treatment():
    cell = {"key": "test"}
    seconds = {"B": 6_000, "H1": 11_000, "M": 7_000, "B6": 2_000}
    jobs = split_jobs(cell, 0, ("H1", "M"), seconds, "B6")
    assert [job["order"] for job in jobs] == [["B", "B6", "H1"], ["B", "B6", "M"]]
    assert [job["single_treatment_over_limit"] for job in jobs] == [True, False]
