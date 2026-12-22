"""The post hoc population uses the recorded interior residual for every arm."""

from benchmarks.ghost_matched_posthoc import LABEL, render, report


def test_population_and_paired_ratios():
    def system(factor, *, interior_hit=False):
        return {
            "method": "cn", "cohort": "R_S",
            "solves": [
                {
                    "setting": setting, "arm": arm, "iterations_at_exit": cap,
                    "reached": (setting == "K1" and arm == "S0" and factor == 1) or interior_hit and arm == "S2",
                    "interior_relative_residual": 1e-7 if interior_hit and arm == "S2" else factor * residual,
                    "interior_relative_forward_error": factor * error,
                }
                for setting, cap in (("K0", 60), ("K1", 50))
                for arm, residual, error in (
                    ("S0", 1e-4, 0.1), ("S1", 1e-4, 0.1), ("S2", 2e-4, 0.2), ("S3", 5e-5, 0.025),
                )
            ],
        }

    doc = report([system(1), system(2), system(3, interior_hit=True)])
    assert render(doc).splitlines()[0] == doc["label"] == LABEL
    k1 = doc["settings"]["K1"]
    assert k1["overall"]["systems"] == 2
    assert k1["no_arm_reached_recorded_stop"] == 1
    assert k1["by_method_cohort"][0]["cohort"] == "R_S"
    s3 = k1["overall"]["ratios"]["S3/S1"]
    assert s3["interior_relative_residual"] == {
        "median": 0.5, "iqr": [0.5, 0.5], "min": 0.5, "max": 0.5, "below_one": 2,
    }
    assert s3["interior_relative_forward_error"]["median"] == 0.25
    assert k1["s0_s1_at_cap"]["fields"]["interior_relative_residual"]["exactly_equal"] == 2
