"""Test work and scoped diagnostics on one small logged stream."""

from benchmarks.estimator_screen_work import summarise


def test_work_summary_distinguishes_all_work_from_scoped_diagnostics():
    rows = []

    def record(time, *, cause="A", primary=True, auxiliary=True, error=0.5, ee=0.0, newton=1):
        rows.append({
            "id": len(rows), "t": time, "stage": "cn", "h": 0.1, "h_prev": 0.1,
            "accepted": cause == "A", "cause": cause, "raw_error_ratio": error,
            "primary": {"jvps": 2, "converged": primary, "newton_iters": newton},
            "auxiliary": {"jvps": 3, "converged": auxiliary, "finite": True} if auxiliary is not None else None,
            "shadow": {"ee_raw": ee, "ab2": 0.0},
        })

    record(0, cause="S", auxiliary=False)
    record(0, ee=2)
    record(0.1, cause="S", auxiliary=False)
    record(0.1, cause="S", primary=False, auxiliary=None)
    record(0.1, ee=1.5)
    record(1.0, error=0.01, newton=0)
    source = {"n": 64, "seed": 42, "method": "cn", "rtol": "1e-4", "nk": "K0", "attempts": len(rows)}
    report = summarise([source], read_rows=lambda _: iter(rows))

    assert report["solver_failure_rejections"]["cn"] == {"cause_s": 2, "s_aux": 1, "primary_unconverged": 1}
    totals, = report["work"]
    assert totals["jvps"] == 27
    assert totals["auxiliary_share"] == 15 / 27
    assert totals["s_aux_share"] == 10 / 27
    assert report["auxiliary_records"] == {"attempts": 6, "with_auxiliary": 5, "without_auxiliary": 1}
    assert report["early_disagreement_pooled"]["cn"] == {
        "count": 1, "time_range": [0.1, 0.1], "raw_error_ratio_range": [0.5, 0.5],
        "candidate_over_error_range": [3.0, 3.0],
    }
    assert report["early_window"]["cn"] == {"accepted": 1, "over_0_1": 1}
    assert report["zero_estimates"]["cn"] == {"accepted": 1, "primary_newton_zero": 1}
    settled, = report["settled_phase"]
    assert (settled["accepted"], settled["over_0_1"], settled["median_raw_error_ratio"]) == (1, 0, 0.01)
