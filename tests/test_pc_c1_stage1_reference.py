import numpy as np
import pytest

from benchmarks.pc_c1_alignment import compare
from benchmarks.pc_c1_stage1_artifact import seal_artifact, verify_artifact
from benchmarks.pc_c1_stage1_reference import STEPS, SWITCH, Instability, integrate_level, march


def test_partial_queries_land_at_exact_times_and_preserve_grid_trajectory():
    def advance(state, start, count, dt):
        assert isinstance(start, int)
        return {field: value + count * dt for field, value in state.items()}

    times = (0.27, 0.29, 0.5, 0.63)
    starts = []

    def step(state, start, dt):
        assert float(state["u"]) == start
        starts.append(start)
        return {field: np.asarray(start + dt) for field in state}

    state = {"u": np.array(0.25), "v": np.array(0.25)}
    result = march(state, 0.25, times, 0.125, advance, step)
    assert [float(result[t]["u"]) for t in times] == list(times)
    assert starts == [0.25, 0.25, 0.625]
    assert march(state, 0.25, (0.5,), 0.125, advance, step)[0.5] == result[0.5]


def test_graded_level_switches_on_the_registered_grid():
    segments = []

    def advance(state, start, count, dt):
        segments.append((start, count, dt))
        return state

    def unexpected_step(*args):
        pytest.fail("A saved grid state should not require a partial step")

    state = {field: np.ones((4, 4)) for field in ("u", "v")}
    result = integrate_level(state, "L8g", (0.25, 0.5, 1.0, 2.0), advance, unexpected_step)
    assert segments[0] == (0, 128000, STEPS["L8"] / 16)
    assert segments[1][0] * STEPS["L8"] == SWITCH
    assert sum(count for _, count, _ in segments) == 1_144_000
    assert compare(target=result[2.0], candidate=state)["aligned"] == {"u": 0.0, "v": 0.0}


@pytest.mark.parametrize("target", (0.27, 0.5))
def test_grid_and_partial_instability_report_their_times(target):
    unit = {field: np.ones((4, 4)) for field in ("u", "v")}
    with pytest.raises(Instability) as caught:
        march(unit, 0.25, (target,), 0.125, lambda *_: {"u": 1001.0},
              lambda *_: {"u": np.inf})
    assert caught.value.time == target


def test_reference_artifact_is_sealed(tmp_path):
    record = tmp_path / "L8.npz"
    record.write_bytes(b"fixture")
    seal_artifact(tmp_path)
    verify_artifact(tmp_path)
    record.write_bytes(b"modified")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_artifact(tmp_path)


@pytest.mark.parametrize("passed", (True, False))
def test_control_reference_records_gate_and_all_three_endpoints(monkeypatch, tmp_path, passed):
    from benchmarks import pc_c1_stage1_job as job_module
    from benchmarks import pc_c1_stage1_reference as reference
    from benchmarks.pc_c1_stage1_plan import read_json

    problem = object()
    state = {"u": np.ones((4, 4)), "v": np.ones((4, 4))}
    steps = []
    monkeypatch.setattr(job_module, "host_record", lambda: {})
    monkeypatch.setattr(job_module, "run_provenance", lambda: {})
    monkeypatch.setattr(reference, "make_problem", lambda _: problem)
    monkeypatch.setattr(reference, "split", lambda _: ({}, None))
    monkeypatch.setattr(reference, "rhs_identity", lambda *args: {"passed": passed})
    monkeypatch.setattr(reference, "initial", lambda _: state)

    def advance(value, start, count, dt):
        steps.append((start, count, dt))
        return value

    def unexpected_step(*args):
        pytest.fail("The control endpoint is on the reference grid")

    monkeypatch.setattr(reference, "kernels", lambda *_: (advance, unexpected_step))
    job = {"problem": "gray-scott", "size": 64, "horizon": 1.0}
    assert reference.run_reference(job, tmp_path) == passed
    verify_artifact(tmp_path)
    metadata = read_json(tmp_path / "reference.json")
    assert metadata["rhs_identity"]["passed"] == passed
    if passed:
        assert metadata["status"] == "complete"
        assert set(metadata["levels"]) == set(reference.CONTROL_LEVELS)
        for level in reference.CONTROL_LEVELS:
            with np.load(tmp_path / f"{level}.npz") as archive:
                assert set(archive.files) == {"0_u", "0_v"}
        assert sum(count for _, count, _ in steps) == 56_000
    else:
        assert steps == []
        assert metadata["status"] == "rhs_identity_failed"
