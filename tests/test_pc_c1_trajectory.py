import copy

import pytest

from benchmarks.pc_c1_trajectory import compare_trajectories


def attempt():
    return {
        "id": 2, "stage": "cn", "accepted": True, "cause": None, "status": 1,
        "terminal_status": None, "t": 0.125, "h": 0.03125,
        "error_ratio": 0.5, "raw_error_ratio": 0.5,
        "primary": {"converged": True, "final_res_norm": 0.0625},
        "auxiliary": {"converged": True, "final_res_norm": 0.125},
    }


def test_equal_streams_have_no_differing_rows():
    row = attempt()
    report = compare_trajectories([row], [copy.deepcopy(row)], "a", "a")
    assert report["outcome"] == "same trajectory"
    assert report["differing_rows"] == 0
    assert report["fields"] == {}


def test_diagnostic_changes_are_counted_without_changing_the_trajectory():
    row = attempt()
    other = copy.deepcopy(row)
    other["primary"]["final_res_norm"] *= 2
    other["error_ratio"] *= 1.5
    other["raw_error_ratio"] *= 1.5
    report = compare_trajectories([row], [other], "a", "a")
    assert report["outcome"] == "same trajectory"
    assert report["differing_rows"] == report["accepted_differing_rows"] == 1
    assert report["both_solves_converged_differing_rows"] == 1
    assert report["fields"] == {"error_ratio": 1, "raw_error_ratio": 1, "primary.final_res_norm": 1}
    expected = {"error_ratio": 1 / 3, "raw_error_ratio": 1 / 3, "primary.final_res_norm": 0.5}
    assert {key: report["float_max_relative_difference"][key] for key in expected} == pytest.approx(expected)


@pytest.mark.parametrize(("field", "value"), [("h", 0.01), ("cause", "S"), ("accepted", False)])
def test_trajectory_comparison_reports_the_first_divergence(field, value):
    row = attempt()
    other = {**row, field: value}
    report = compare_trajectories([row], [other])
    assert report == {
        "outcome": "different realization",
        "first_divergence": {"attempt": 2, "fields": [{"field": field, "left": row[field], "right": value}]},
    }


def test_endpoint_only_divergence():
    row = attempt()
    report = compare_trajectories([row], [row], "a", "b")
    assert report["outcome"] == "different realization"
    assert report["first_divergence"]["attempt"] is None
    assert report["first_divergence"]["fields"][0]["field"] == "endpoint_sha256"
