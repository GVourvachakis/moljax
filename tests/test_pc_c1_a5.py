import numpy as np
import pytest

from benchmarks.pc_c1_a5_analysis import resolution_decision, translation_decision
from benchmarks.pc_c1_alignment import compare


def periodic_fields(shift):
    y, x = np.mgrid[:32, :32]
    y = (y - shift[0]) * (2 * np.pi / 32)
    x = (x - shift[1]) * (2 * np.pi / 32)
    return {
        "u": 3 + np.cos(x) + 0.4 * np.sin(y) + 0.3 * np.cos(x + 2 * y),
        "v": 2 + np.sin(x - y) + 0.3 * np.cos(y),
    }


def test_alignment_recovers_subgrid_shift():
    offset = np.array([4.375, -2.8125])
    result = compare(periodic_fields((0, 0)), periodic_fields(offset))
    np.testing.assert_allclose(result["shift"], -offset, atol=1e-8, rtol=0)


def test_pure_shift_has_tiny_aligned_error():
    result = compare(periodic_fields((0, 0)), periodic_fields((0.2, -0.37)))
    assert max(result["aligned"].values()) <= 1e-10
    assert min(result["raw"].values()) > 1e-3


def test_identical_fields_have_zero_shift():
    fields = periodic_fields((0, 0))
    result = compare(fields, fields)
    assert result["shift"] == [0, 0]
    assert result["aligned"] == {"u": 0.0, "v": 0.0}


def test_translation_rule_requires_both_fields_at_both_times():
    targets = [
        {"size": 64, "seed": 42, "target": t, "raw": {"u": 1.0, "v": 1.0},
         "aligned": {"u": 0.01, "v": 0.009}}
        for t in (5, 10)
    ]
    assert translation_decision(targets)["metric"] == "aligned"
    targets[1]["aligned"]["v"] = 0.0101
    result = translation_decision(targets)
    assert result["metric"] == "raw"
    assert result["checks"][1]["passed"] == {"u": True, "v": False}


@pytest.mark.parametrize(("v_indicator", "branch"), [(0.01, "reference-based"), (0.0101, "reference-free")])
def test_resolution_uses_field_minima_and_requires_two_targets_per_pair(v_indicator, branch):
    ladder, errors = [], []
    for seed in (42, 43):
        for target in (0.25, 0.5, 1.0, 2.0):
            indicator = {"raw": {"u": 1.0, "v": 1.0}, "aligned": {"u": 0.01, "v": 0.02}}
            if target == 0.25 or (target == 0.5 and seed == 43):
                indicator["aligned"]["v"] = 0.01
            if target == 0.5 and seed == 42:
                indicator["aligned"]["v"] = v_indicator
            case = {"size": 64, "seed": seed, "target": target}
            ladder.append(case | {"indicators": [None, None, None, indicator]})
            errors.extend([
                case | {"aligned": {"u": 0.1, "v": 0.2}},
                case | {"aligned": {"u": 0.2, "v": 0.1}},
            ])
    result = resolution_decision(ladder, errors, "aligned")
    assert result["branch"] == branch
    assert result["checks"][1]["smallest_b_error"] == {"u": 0.1, "v": 0.1}
    assert result["checks"][1]["resolved"] == (v_indicator == 0.01)
