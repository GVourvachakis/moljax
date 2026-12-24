import json

import pytest

from benchmarks.pc_c1_stage1_job import (
    FIDELITY_FIELDS,
    collect_run,
    summarize_attempts,
)
from benchmarks.pc_c1_stage1_plan import run_horizon

SOLVE = {
    "jvps": 5, "residual_evaluations": 2, "rhs_setup": 1, "termination_cause": "converged",
}
PROPOSAL = {"attempted_next": 0.1, "pre_hook": 0.3, "hook": 0.1, "clipped": 0.1}


@pytest.mark.parametrize(
    ("accepted", "proposal", "cap_sets_dt0", "expected"),
    (
        (True, PROPOSAL, False, 0.75),
        (False, PROPOSAL, False, 0.5),
        (True, PROPOSAL | {"attempted_next": None}, False, None),
        (True, PROPOSAL | {"hook": 0.3}, False, None),
        (True, PROPOSAL | {"attempted_next": None}, True, 0.0),
    ),
)
def test_first_bind_uses_proposal_time_and_handles_initial_clips(accepted, proposal, cap_sets_dt0, expected):
    row = {
        "h": 0.25, "t": 0.5, "accepted": accepted, "cause": None if accepted else "S",
        "proposal": proposal, "primary": SOLVE, "auxiliary": SOLVE,
    }
    observed = summarize_attempts([row], "M", cap_sets_dt0=cap_sets_dt0)
    assert observed["t_bind"] == expected
    assert summarize_attempts([], "C90", cap_sets_dt0=True)["t_bind"] is None


@pytest.mark.parametrize(("problem", "end"), (("gray-scott", 1.0), ("hopf", 50.0), ("turing", 200.0)))
def test_control_completion_uses_the_problem_horizon(tmp_path, problem, end):
    metadata = dict.fromkeys(FIDELITY_FIELDS, 0) | {"final_time": end, "seconds": 0.5}
    (tmp_path / "trajectory.json").write_text(json.dumps(metadata))
    digest = "f" * 64
    (tmp_path / "program.json").write_text(json.dumps({"lowered_sha256": digest}))
    horizon = run_horizon({"problem": problem}, "B")
    completed = collect_run(tmp_path, "B", "finished", 2.0, {}, 0.01, None, horizon=horizon)
    assert completed["complete"] is True
    assert completed["horizon"] == end
    assert completed["lowered_sha256"] == digest
    wrong_end = collect_run(tmp_path, "B", "finished", 2.0, {}, 0.01, None, horizon=100.0)
    assert wrong_end["complete"] is False
