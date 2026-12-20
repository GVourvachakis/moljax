"""Smoke-test all four post hoc summaries on a synthetic frozen stream."""

import gzip
import json

import pytest

from benchmarks import pc_c0_exploratory as exploratory


def test_exploratory_tables_from_a_synthetic_stream(tmp_path):
    sequence = [
        (0.2, "A"), (1.0, "S_aux"), (0.5, "E"), (0.225, "A"),
        (1.125, "S_both"), (0.253125, "A"), (1.265625, "S_pri"), (0.25, "A"),
    ] + [(1.01, "A")] * 51
    failing = dict(converged=False, newton_iters=10, first_krylov_iterations=60,
                   exhausted_corrections=3, krylov_budget_exhausted=True, finite=True,
                   line_search_trials=2, jvps=300)
    passing = dict(converged=True, newton_iters=2, first_krylov_iterations=4,
                   exhausted_corrections=0, krylov_budget_exhausted=False, finite=True,
                   line_search_trials=0, jvps=20)
    stream = tmp_path / "attempts.jsonl.gz"
    t, h_prev = 0.0, sequence[0][0]
    with gzip.open(stream, "wt", encoding="utf-8") as output:
        for i, (h, label) in enumerate(sequence):
            accepted = label == "A"
            primary = failing if label in ("S_pri", "S_both") else passing
            auxiliary = failing if label in ("S_aux", "S_both") else passing | {"jvps": 30}
            if i == 0:
                primary = passing | {"newton_iters": 0, "jvps": 0}
            row = dict(id=i, t=t, h=h, h_prev=h_prev, accepted=accepted,
                       cause="S" if label.startswith("S_") else None if accepted else label,
                       primary=primary, auxiliary=auxiliary)
            output.write(json.dumps(row) + "\n")
            if accepted:
                t += h
                h_prev = h

    report = exploratory.analyse(exploratory.read_attempts(stream), t)
    aux_failure = report["X1"][0]
    assert aux_failure["newton_iterations"]["10"] == 1
    assert aux_failure["first_krylov_60_share"] == 1
    assert aux_failure["exhausted_corrections_median"] == 3
    assert aux_failure["krylov_budget_exhausted_share"] == 1
    assert aux_failure["line_search_trials_median"] == 2
    assert report["X1"][3]["newton_iterations"]["0"] == 1

    cycle = report["X2"]
    assert cycle["episode_lengths"] == {"1": 2, "2": 1, "3+": 0}
    assert cycle["sawtooth"]["runs"] == 1
    assert cycle["sawtooth"]["pairs_per_run"] == {"median": 2, "iqr": [2, 2], "maximum": 2}
    assert cycle["sawtooth"]["max_over_min_anchor_median"] == 1.265625
    assert cycle["coverage"]["accepted_inside"] == 2
    assert cycle["coverage"]["accepted_outside"] == 53
    assert cycle["coverage"]["time_inside"] == pytest.approx(0.478125)

    primary_failure = report["X3"][3]
    assert primary_failure["total"] == {"mean": 330, "median": 330}
    assert primary_failure["primary"]["mean"] == 300
    assert primary_failure["auxiliary"]["mean"] == 30
    assert len(report["X4"]) == 1
    cell = report["X4"][0]
    assert (cell["bin"], cell["h_over_h_prev"], cell["attempts"], cell["S_rate"]) == (1, "<2", 50, 0)
    text = exploratory.render({"cases": {"synthetic": report}})
    assert text.splitlines()[0] == exploratory.NOTICE
    assert all(f"## X{i}" in text for i in range(1, 5))
