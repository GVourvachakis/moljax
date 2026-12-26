"""PC-E1 tests use synthetic curves and reference states."""

import numpy as np
import pytest

from benchmarks.pc_c1_observer import Observer
from benchmarks.pc_c1_problem import FIELDS, TIMES
from benchmarks.pc_c1_stage1_artifact import seal_artifact, sha, verify_artifact
from benchmarks.pc_c1_stage1_plan import METHODS, json_bytes, write_json
from benchmarks.pc_c1_stage1_reference import SWITCH
from benchmarks.pc_e1 import graded_reference, measure_errors, target_times
from benchmarks.pc_e1_analysis import decide, estimator_curve, summarize, work_ratio
from benchmarks.pc_e1_plan import ROOT, make_plan


def point(name, epsilon, jvps, **changes):
    return {
        "id": name, "rtol": "1e-4", "epsilon": epsilon, "jvps": jvps,
        "valid": True, "complete": True,
    } | changes


@pytest.mark.parametrize("scale", [1, 0.25, 2])
def test_log_work_interpolation_matches_a_shifted_curve(scale):
    curve = estimator_curve([
        point("fine", 1e-6, 1600 * scale),
        point("coarse", 1e-4, 100 * scale),
    ])
    rho, reason, points = work_ratio(point("middle", 1e-5, 400), curve)
    assert rho == pytest.approx(scale)
    assert reason is None
    assert points == ["fine", "coarse"]


@pytest.mark.parametrize("changes, reason", [
    ({"epsilon": 2e-6}, "outside E's range"),
    ({"valid": False}, "invalid"),
    ({"complete": False}, "incomplete"),
])
def test_unassessed_baseline(changes, reason):
    baseline = point("B", 1e-6, 100) | changes
    rho, message, _ = work_ratio(baseline, estimator_curve([point("E", 1e-6, 80)]))
    assert rho is None
    assert reason in message


def test_unusable_estimator_points_and_duplicate_error():
    baseline = point("B", 1e-5, 100)
    fine = point("fine", 1e-6, 200, valid=False)
    coarse = point("coarse", 1e-4, 50)
    assert work_ratio(baseline, estimator_curve([fine, coarse])) == (
        None, "E fine: invalid reference comparison", ["fine", "coarse"]
    )
    curve = estimator_curve([fine, coarse, point("fast", 1e-4, 49)])
    assert [row["id"] for row in curve] == ["fine", "fast"]
    assert work_ratio(baseline, estimator_curve([point("absent", None, 200), coarse]))[0] is None


@pytest.mark.parametrize("main_count, control_rho, expected", [
    (20, 1.05, "holds"), (19, 1.05, "not assessed"),
    (20, None, "not assessed"), (19, 1.051, "negative result"),
])
def test_verdict_outcomes(main_count, control_rho, expected):
    main = [{"problem": "schnakenberg", "rho": 1.0}] * main_count
    control = [{"problem": "hopf", "method": method, "rho": control_rho} for method in METHODS]
    assert decide([*main, *control], ["hopf"])["outcome"] == expected


def test_grading_and_off_grid_queries_are_exact():
    def advance(state, start, count, h):
        assert float(state["u"]) == start * h
        return {key: np.asarray((start + count) * h) for key in FIELDS}

    def partial(state, time, h):
        assert float(state["u"]) == time
        return {key: np.asarray(time + h) for key in FIELDS}

    times = (0.001, 0.0012, SWITCH, 0.016, 0.0161, 0.03)
    state = {key: np.asarray(0.0) for key in FIELDS}
    result = graded_reference(state, times, SWITCH / 4, advance, partial)
    assert tuple(result) == times
    assert [float(result[t]["u"]) for t in times] == list(times)


def test_targets_keep_existing_default_and_record_first_crossing():
    seen = []
    original = Observer(lambda _: None, save_snapshot=lambda target, time, _: seen.append((target, time)))
    assert original.targets == TIMES
    custom = Observer(lambda _: None, targets=(0.1, 0.2, 0.3),
                      save_snapshot=lambda target, time, _: seen.append((target, time)))
    custom.snapshot(0, 0.25, None)
    custom.snapshot(0.25, 0.3, None)
    assert seen == [(0.1, 0.25), (0.2, 0.25), (0.3, 0.3)]
    assert len(target_times(50)) == 20
    assert target_times(50)[-1] == 50


def test_errors_keep_raw_metrics_for_an_invalid_reference(tmp_path):
    state = {field: np.ones((4, 4)) for field in FIELDS}
    path = tmp_path / "snapshot.npz"
    np.savez(path, **{field: 1.01 * values for field, values in state.items()})
    check = {"aligned": dict.fromkeys(FIELDS, 0.0011)}
    result = measure_errors((0.1,), {0.1: {"time": 0.12, "path": path}},
                            {0.12: state}, {0.12: (check, None)}, True)
    assert result["valid"] is False
    assert result["epsilon"] == pytest.approx(0.01)
    assert result["raw_maximum"] == pytest.approx(0.01)


def test_frozen_plan_regenerates_byte_for_byte():
    plan = make_plan()
    assert (ROOT / "plan.json").read_bytes() == json_bytes(plan)
    assert plan["fits_ceiling"]
    assert not plan["trims"]
    assert [job["seed"] for job in plan["jobs"] if job["problem"] == "schnakenberg"] == [45, 46, 47, 48]


def test_summarize_sealed_curves_through_the_last_file(tmp_path):
    runs = [
        {"id": f"{method}-{arm}-{tol}", "method": method, "arm": arm, "rtol": tol, "realization": 0}
        for method in METHODS for arm in ("B", "E") for tol in ("1e-4", "1e-5", "1e-6")
    ]
    job = {"id": "hopf-42", "problem": "hopf", "seed": 42, "runs": runs,
           "baseline_arm": "B", "estimator_arm": "E"}
    plan = tmp_path / "plan.json"
    write_json(plan, {"jobs": [job], "runner_seconds": 10})
    cell = tmp_path / "pc-e1-cell-hopf-42-a1"
    cell.mkdir()
    write_json(cell / "cell.json", {
        "job": job, "study_commit": "study", "plan_sha256": sha(plan),
        "rhs_identity": {"passed": True}, "runs": [
            spec | point(spec["id"], float(spec["rtol"]), 50 if spec["arm"] == "E" else 100)
            | {"rtol": spec["rtol"], "maximum": 0.1, "raw_epsilon": 0.01, "raw_maximum": 0.1,
               "residual_evaluations": 2, "function_evaluations": 52, "attempts": 2,
               "accepted": 2, "rejections_by_cause": {}}
            for spec in runs
        ],
    })
    seal_artifact(cell)
    output = tmp_path / "results"
    report = summarize(plan, tmp_path, output, "study")
    verify_artifact(output)
    assert {row["rho"] for row in report["cases"]} == {0.5}
    assert (output / "PC_E1_RESULTS.md").is_file()
