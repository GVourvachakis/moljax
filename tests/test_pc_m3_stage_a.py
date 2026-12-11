"""An N=8 check of the Stage A replay logger's arithmetic and cycle accounting."""

import jax
import pytest

from benchmarks import pc_m2_replay, pc_m2_smoke, pc_m3_stage_a


@pytest.fixture(autouse=True)
def x64():
    previous = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", previous)


@pytest.mark.parametrize("method", ["cn", "bdf2"])
def test_stage_a_trace_preserves_pinned_replay(method):
    problem, params, _, observed, observer, _ = pc_m2_smoke.fixture(method, "periodic")
    observed()
    sample = next(
        row for row in observer.samples.values() if row["record"]["primary"]["lin_iters"] > 0
    )
    assert problem.shape == (8, 8, 2)
    expected = pc_m2_replay.replay(problem, "turing", sample, params)
    actual, traces = pc_m3_stage_a.Tracer().replay(problem, "turing", sample, params)
    assert pc_m2_smoke.bitwise(expected, actual)
    assert any(step["cycles"] for trace in traces for step in trace)
    for trace, (_, _, counts) in zip(traces, actual, strict=True):
        assert sum(step["exhausted"] for step in trace) == int(counts.exhausted_corrections)
        for step in trace:
            assert step["absolute_left_target"] > 0
            assert step["true_relative_residual"] >= 0
            assert step["line_search_candidates"]
