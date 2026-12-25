from pathlib import Path

import pytest

from benchmarks.pc_c1_stage1_artifact import seal_artifact
from benchmarks.pc_c1_stage1_plan import json_bytes, pilot_plan, read_json, write_json
from benchmarks.pc_c1_stage1_wave import artifact, trajectories


def test_committed_plan_matches_recomputation_from_stage0():
    path = Path(".github/pc-c1-stage1/pilot.json")
    assert path.read_bytes() == json_bytes(pilot_plan(estimator=read_json(path).get("estimator", False)))


def test_combine_checks_the_trajectory_before_using_work_and_program_hashes(tmp_path):
    scheduled = {
        "id": "test", "replicate": 0, "cell": {"key": "control-hopf-cn"}, "order": ["B", "M"],
    }
    directory = tmp_path / "trajectory-test-a1"
    directory.mkdir()
    report = scheduled | {
        "code_commit": "study", "G-F": {"outcome": "unassessed"}, "G-E": {"outcome": "unassessed"},
        "runs": {name: {"state": "finished", "jvps": 17, "lowered_sha256": "a" * 64}
                 for name in scheduled["order"]},
    }
    write_json(directory / "inputs.json", scheduled)
    write_json(directory / "job.json", report)
    (directory / "B").mkdir()
    (directory / "B" / "attempts.jsonl.gz").write_bytes(b"fixture")
    seal_artifact(directory)
    pairs = trajectories(tmp_path, [scheduled], "study")
    assert pairs[0][0]["runs"]["M"]["jvps"] == 17
    (directory / "B" / "attempts.jsonl.gz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        trajectories(tmp_path, [scheduled], "study")


def test_analysis_reads_the_latest_attempt_without_removing_earlier_seals(tmp_path):
    for attempt in (2, 10):
        directory = tmp_path / f"ladder-64-42-a{attempt}"
        directory.mkdir()
        write_json(directory / "reference.json", {"attempt": attempt})
        seal_artifact(directory)
    folder = artifact(tmp_path, "ladder-64-42")
    assert folder.name == "ladder-64-42-a10"
    assert (tmp_path / "ladder-64-42-a2" / "SHA256SUMS").is_file()
