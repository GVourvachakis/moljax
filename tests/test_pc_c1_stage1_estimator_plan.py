import math

import pytest

from benchmarks.pc_c1_stage1_plan import (
    augment_1b,
    full_projection,
    initial_step,
    nominal_step,
    pilot_plan,
    place_estimator,
)


def records(pilot):
    return [
        dict(cell=job["cell"], runs={
            run: dict(state="finished", final_time=100, seconds=seconds)
            for run, seconds in job["projected_seconds_by_run"].items()
        })
        for job in pilot["jobs"]
    ]


def test_one_estimator_per_slot_and_frozen_pilot_prices():
    base = pilot_plan()
    plan = pilot_plan(estimator=True)
    assert len(plan["jobs"]) == len(base["jobs"]) == 9
    assert sum(job["order"].count("E") for job in plan["jobs"]) == 8
    for old, job in zip(base["jobs"], plan["jobs"], strict=True):
        assert job["id"] == old["id"]
        assert [arm for arm in job["order"] if arm != "E"] == old["order"]
        if "E" in job["order"]:
            assert job["order"][-1] == "E"
    assert [job["order"][-1] for job in plan["jobs"] if job["id"].startswith("64-42-cn-0.0001-K1")] == ["E", "C150"]
    assert plan["projected_seconds"] / 3600 == pytest.approx(27.3214886392671)
    assert math.fsum(job["projected_seconds"] for job in plan["jobs"]) / 3600 == pytest.approx(25.050966694384)


def test_tie_break_and_companion_runs():
    slot = {"key": "cell"}
    minutes = 60
    a = dict(id="cell-r0-a", cell=slot, replicate=0, order=["B", "fidelity", "B6", "H1"],
             projected_seconds_by_run={"B": 20*minutes, "fidelity": 45*minutes,
                                       "B6": 10*minutes, "H1": 10*minutes}, projected_seconds=85*minutes)
    b = a | {"id": "cell-r0-b"}
    jobs, cost = place_estimator([b, a], lambda _: minutes)
    assert [job["id"] for job in jobs if "E" in job["order"]] == [a["id"]]
    assert cost == minutes
    jobs, cost = place_estimator([b, a], lambda _: 200*minutes)
    added = jobs[-1]
    assert added["id"] == a["id"] + "-E"
    assert added["order"] == ["B", "fidelity", "B6", "E"]
    assert added["single_treatment_over_limit"]
    assert cost / minutes == 275
    assert jobs[:2] == [b, a]


def test_control_replicates_and_separate_1b_allowance():
    plan = full_projection(records(pilot_plan(estimator=True)))
    assert plan["fits"]
    assert "ladder-64-42" in {row["id"] for row in plan["reference_jobs"]}
    controls = [job for job in plan["jobs"] if job["cell"].get("problem")]
    assert len(controls) == 18
    for job in controls:
        assert job["order"] == ["B", "H1", "M", "E"]
        start = nominal_step(job["cell"])
        dt0 = initial_step("E", job["replicate"], start)
        for _ in range(job["replicate"]):
            start = math.nextafter(start, 0)
        assert dt0 == start
    assert max(job["projected_seconds"] for job in controls) / 60 == pytest.approx(143.1925450377)
    allowance = plan["estimator_allowance"]
    assert not allowance["omitted"]
    assert allowance["scenarios"] == [{"trimmed": [], "runner_hours": pytest.approx(54.35662290525)}]


def test_allowance_preserves_registered_jobs_when_it_drops_estimator():
    b = 1200.
    basics = full_projection(records(pilot_plan()))
    registered = basics["jobs"]
    exaggerated = {
        key: {"E": {"relative_to_B": b}} for key in basics["pilot_prices"]
    }
    projected, allowance = augment_1b(
        registered, exaggerated, [{"id": "ladder-64-42", "projected_seconds": 770}],
    )
    assert projected == registered
    assert allowance["omitted"]
    assert allowance["scenarios"][-1]["trimmed"] == [
        "E at 128² replicate 2", "E at seeds 43 and 44 replicate 2", "E at seed 44",
        "control replicate 2", "all E and additional control replicates",
    ]
    assert len(allowance["scenarios"]) == 6
