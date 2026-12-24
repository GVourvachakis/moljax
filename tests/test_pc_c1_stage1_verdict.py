import pytest

from benchmarks.pc_c1_stage1_verdict import (
    accuracy_outcome,
    cap_comparison,
    choose_cap,
    comparison,
    condition_three,
    control_outcome,
    deferred_cells,
    point_test,
    pre_bind,
    same_gain,
)

RESOLVED = {"e4": 0.4, "e5": 0.05, "e6": 0.02, "e7": 0.01}
GUARD = {"valid": True, "m": 0.5, "d_A": 1.0}


@pytest.mark.parametrize(
    ("a", "b", "at_a", "guard", "test", "passed"),
    (
        (1.21, 1.0, RESOLVED, GUARD, "reference", True),
        (1.22, 1.0, RESOLVED, GUARD, "reference", False),
        (0.5, 1.0, RESOLVED | {"e7": 0.02}, GUARD, "B-prime", True),
        (0.5, 1.0, RESOLVED | {"e7": 0.02}, GUARD | {"d_A": 1.1}, "B-prime", False),
        (None, 1.0, RESOLVED, None, None, None),
        (0.5, 1.0, RESOLVED | {"e5": float("inf")}, None, None, None),
        (0.0, 0.0, RESOLVED | {"e7": 0.0}, None, None, None),
    ),
)
def test_point_precedence_and_threshold(a, b, at_a, guard, test, passed):
    row = point_test(1.0, a, b, at_a, RESOLVED, guard)
    assert (row["test"], row["passed"]) == (test, passed)


@pytest.mark.parametrize(
    ("references", "guards", "fail", "label"),
    (
        (8, 0, False, "PASS-R"),
        (0, 8, False, "PASS-B′"),
        (4, 4, False, "PASS-M"),
        (7, 0, False, "INCONCLUSIVE"),
        (0, 0, False, "NOT ASSESSED"),
        (8, 0, True, "FAIL"),
        (0, 1, True, "FAIL"),
    ),
)
def test_every_accuracy_verdict(references, guards, fail, label):
    points = (
        [{"test": "reference", "passed": True}] * references
        + [{"test": "B-prime", "passed": True}] * guards
        + [{"test": None, "passed": None}] * (8 - references - guards)
    )
    if fail:
        points[0] = points[0] | {"passed": False}
    assert accuracy_outcome(points) == {
        "verdict": label, "valid_points": references + guards, "reference_valid_points": references,
    }


@pytest.mark.parametrize(("time", "bind", "expected"), ((0.5, 0.5, True), (0.5, 0.0, False), (0.5, None, True)))
def test_pre_bind_uses_snapshot_time(time, bind, expected):
    assert pre_bind(time, bind) is expected


@pytest.mark.parametrize(
    ("complete", "jvp_a", "jvp_b", "binds", "E_A", "e3_v", "expected", "warning"),
    (
        (False, 99, 0, 0, 2.0, None, "INCOMPLETE", False),
        (True, 99, 0, 0, 2.0, None, "WORK NOT ASSESSED", False),
        (True, 120, 100, 0, 2.0, None, "LOSS", False),
        (True, 100, 100, 0, 2.0, None, "NO LOSS (inert)", True),
        (True, 100, 100, 1, 2.0, None, "LOSS", False),
        (True, 100, 100, 1, 1.21, 0.01, "NO LOSS", False),
        (True, 100, 100, 1, 1.21, None, "NO WORK LOSS, ACCURACY NOT ASSESSED", False),
    ),
)
def test_control_precedence(complete, jvp_a, jvp_b, binds, E_A, e3_v, expected, warning):
    row = {"e2": 0.04, "e3": 0.01, "E_A": E_A, "E_B": 1.0}
    verdict = control_outcome(
        {"complete": complete, "jvps": jvp_a, "bind_count": binds},
        {"complete": True, "jvps": jvp_b}, {"u": row, "v": row | {"e3": e3_v}},
    )
    assert verdict["verdict"] == expected
    assert verdict["design_warning"] is warning


@pytest.mark.parametrize(
    ("special", "outcome"),
    (("LOSS", "not met"), ("INCOMPLETE", "not assessed"), ("WORK NOT ASSESSED", "not assessed"),
     ("NO WORK LOSS, ACCURACY NOT ASSESSED", "partly met"), ("NO LOSS (inert)", "met")),
)
def test_condition_three(special, outcome):
    labels = [special, *["NO LOSS"] * 5]
    assert condition_three([{"verdict": label} for label in labels])["outcome"] == outcome


@pytest.mark.parametrize(
    ("ratios", "expected"),
    (([], "unassessable"), ([0.1], "unassessable"), ([0.1, None], "unassessable"),
     ([0.85, 0.75], "M better"), ([1 / 0.85, 1.2], "C* better"), ([0.8, 1.2], "same gain")),
)
def test_same_gain_precedence(ratios, expected):
    assert same_gain(ratios) == expected


def run(k, jvps, r, job):
    return {"replicate": k, "jvps": jvps, "complete": True, "r": r, "job": job, "host_class": "X"}


def test_zero_cap_cost_and_split_half():
    left = {"replicates": [run(0, 5, 0.5, "a"), run(1, 8, 0.8, "c")], "accuracy": "PASS-R"}
    right = {"replicates": [run(0, 0, 0.0, "b"), run(1, 10, 1.0, "c")], "accuracy": "PASS-R"}
    result = comparison(left, right, [0, 1])
    assert result["outcome"] == "unassessable"
    assert result["pairs"][0]["q_k"] is None
    assert result["pairs"][0]["split_half"]
    assert result["pairs"][1]["q_k"] == 0.8


def test_cap_selection_uses_all_retained_cells_and_breaks_ties():
    saving = {"work": "Saving", "accuracy": "PASS-R", "replicates": [run(0, 5, 0.5, "a")]}
    noise = saving | {"work": "Within noise"}
    unassessable = saving | {"work": "Unassessable"}
    fail = saving | {"accuracy": "FAIL"}
    rows = {
        "first": {"C400": saving, "C250": saving, "C150": noise, "C90": saving},
        "second": {"C400": noise, "C250": saving, "C150": unassessable, "C90": fail},
    }
    decision = choose_cap(rows)
    assert decision["C_star"] == "C400"
    assert decision["eligibility"]["C150"]["reasons"] == [
        {"cell": "second", "reason": "Unassessable"}, {"reason": "no Saving"},
    ]
    assert decision["eligibility"]["C90"]["reasons"] == [{"cell": "second", "reason": "FAIL"}]
    assert choose_cap({"second": {"C400": noise, "C250": noise}})["C_star"] is None
    assert deferred_cells("K0", None) == []
    assert len(deferred_cells("K0", "C400")) == 4


def test_no_comparison_cells_has_no_recommendation():
    noise = {"work": "Within noise", "accuracy": "PASS-R", "replicates": []}
    assert cap_comparison({"a": {"M": noise, "C400": noise}}, "C400", "M") == {
        "cells": {}, "recommendation": None, "assessable": False,
    }
