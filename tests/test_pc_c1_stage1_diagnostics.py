import pytest

from benchmarks.pc_c1_stage1_diagnostics import (
    baseline_spreads,
    diagnostic_values,
    disagreement,
    holds_up,
    reference_spreads,
    step_ratios,
)


def steps(*omegas):
    return [dict(t=i, h=omega, h_prev=1, accepted=True, stage="bdf2") for i, omega in enumerate(omegas)]


@pytest.mark.parametrize(("omegas", "maximum", "length"), [
    ((5,), 25 / 11, 1),
    ((5, 5), (25 / 11)**2, 2),
    ((5, 1.125), 25 / 11, 1),
    ((1, 1), 1 / 3, 1),
    ((), None, None),
])
def test_maximum_step_ratio_window(omegas, maximum, length):
    rows = [dict(t=-1, h=5, h_prev=1, accepted=True, stage="bdf2_startup"), *steps(*omegas)]
    diagnostic = step_ratios(rows)
    assert diagnostic["maximum"] == pytest.approx(maximum) if maximum else diagnostic["maximum"] is None
    assert diagnostic["window_length"] == length
    assert diagnostic["window_start"] == (0 if length else None)
    assert diagnostic["at_or_above"] == omegas.count(5)


def test_step_ratio_ties_and_rejections():
    rows = steps(5, 0.1, 5)
    rows.insert(1, dict(t=0.1, h=30, h_prev=1, accepted=False, stage="bdf2"))
    d = step_ratios(rows)
    assert d["longest_run"] == 1
    assert d["window_start"] == 0
    assert d["window_length"] == 1
    assert d["at_or_above"] == 2


def test_replicate_spreads_keep_the_part_and_missing_rules():
    rows = [
        dict(job="cell-r0-a", replicate=0, complete=True, jvps_B=100, r=.9),
        dict(job="cell-r1-a", replicate=1, complete=True, jvps_B=120, r=1.3),
        dict(job="cell-r2-b", replicate=2, complete=True, jvps_B=99, r=None),
    ]
    spread = baseline_spreads(rows)
    assert spread["cell-a"]["max_over_min"] == 1.2
    assert spread["cell-b"]["max_over_min"] is None
    assert disagreement(rows) is True
    assert disagreement(rows[1:]) is None
    points = [dict(cell="cell", arm="E", target=.25, field="u", replicate=i,
                   E_A_over_E_B=x, job=f"cell-r{i}") for i, x in enumerate([.8, None, 1.2])]
    reference, = reference_spreads(points)
    assert (reference["defined"], reference["minimum"], reference["maximum"]) == (2, .8, 1.2)


def test_holds_up_distinguishes_failures_and_missing():
    record = dict(cell={"nk": "K0", "size": 64, "key": "cell"}, arm="E", work="Saving",
                  accuracy="PASS-M", replicates=[{"complete": True}])
    assert holds_up("K0", [record], {"outcome": "partly met"})["outcome"] == "holds up"
    assert holds_up("K0", [record | {"accuracy": "FAIL"}], {"outcome": "met"})["outcome"] == "does not hold up"
    assert holds_up("K0", [record | {"work": "Cost"}], {"outcome": "met"})["outcome"] == "does not hold up"
    assert holds_up("K0", [record], {"outcome": "not met"})["outcome"] == "does not hold up"
    assert holds_up("K0", [record | {"work": "Unassessable"}], {"outcome": "met"})["outcome"] == "not assessed"
    assert holds_up("K0", [record], {"outcome": "met"}, omitted=True)["outcome"] == "not assessed"
    assert holds_up("K0", [record | {"accuracy": "FAIL"}], {"outcome": "met"},
                    omitted=True)["outcome"] == "does not hold up"
    for verdict in ("PASS-B′", "NOT ASSESSED", "INCONCLUSIVE"):
        limited = record | {"accuracy": verdict, "accuracy_record": {"reference_limited": True}}
        assert holds_up("K0", [limited], {"outcome": "met"})["outcome"] == "not assessed"


def test_defect_diagnostic_distinguishes_factor_and_dt_clips():
    rows = [dict(t=0., h=.4, h_prev=1., accepted=True, stage="bdf2", error_ratio=1e-10, cause=None, auxiliary=None,
                 primary={"converged": True, "finite": True, "final_res_norm": 0.},
                 estimate=dict(ratio_e=0., ratio_d=0., ratio_fh=0., ratio_fm=0., zero_estimate=True,
                               r_int_prev=None, r_int=0., e_int_norm=0.))]
    _, result = diagnostic_values(rows, {"method": "bdf2", "rtol": 1e-4, "size": 64})
    assert result["early"]["defect_factor"] == [5.]
    assert result["early"]["defect_below_max"] == [0]
    assert result["early"]["defect_proposal_ratio"] == [2.5]
    assert result["early"]["d_over_e"] == [None]
