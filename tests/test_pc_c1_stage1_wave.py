import pytest

from benchmarks.pc_c1_stage1_artifact import seal_artifact, sha
from benchmarks.pc_c1_stage1_plan import pilot_plan, write_json
from benchmarks.pc_c1_stage1_wave import gate_errors, load_pilot, trajectories


def test_pilot_projection_includes_four_ladders():
    plan = pilot_plan()
    assert [job["id"] for job in plan["reference_jobs"]] == [
        "ladder-64-42", "ladder-64-43", "ladder-64-44", "ladder-128-42",
    ]
    ladder_seconds = sum(job["projected_seconds"] for job in plan["reference_jobs"])
    run_seconds = sum(job["projected_seconds"] for job in plan["jobs"])
    assert ladder_seconds / 3600 == pytest.approx(2.2077537)
    assert run_seconds / 3600 == pytest.approx(23.5876273)
    assert plan["projected_seconds"] == pytest.approx(run_seconds + ladder_seconds + plan["precheck_projected_seconds"])


def test_control_g_e_separates_problem_keys_and_checks_the_same_program_across_waves():
    def job(key, job_id, digest):
        return {
            "id": job_id, "cell": {"key": key}, "runs": {
                "B": {"lowered_sha256": digest, "state": "finished"},
            },
        }

    controls = [
        job(f"control-{problem}-cn", problem, str(i) * 64)
        for i, problem in enumerate(("gray-scott", "hopf", "turing"))
    ]
    assert gate_errors(controls, {}) == []
    first = job("64-42-cn-0.0001-K0", "pilot", "a" * 64)
    later = job("64-42-cn-0.0001-K0", "1b", "b" * 64)
    errors = gate_errors([first, later, *controls], {"64-42-cn-0.0001-K0": "a" * 64})
    assert len(errors) == 1
    assert errors[0]["job"] == "1b"
    assert errors[0]["expected"] == "a" * 64


def test_1b_job_without_fidelity_is_eligible_for_analysis(tmp_path):
    scheduled = {
        "id": "test", "replicate": 0, "cell": {"key": "control-hopf-cn"}, "order": ["B", "M"],
    }
    directory = tmp_path / "trajectory-test-a1"
    directory.mkdir()
    report = scheduled | {
        "code_commit": "study", "G-F": {"outcome": "unassessed"}, "G-E": {"outcome": "unassessed"},
        "runs": {name: {"state": "finished"} for name in scheduled["order"]},
    }
    write_json(directory / "inputs.json", scheduled)
    write_json(directory / "job.json", report)
    seal_artifact(directory)
    assert trajectories(tmp_path, [scheduled], "study") == [(report, directory)]

    scheduled["order"].insert(1, "fidelity")
    write_json(directory / "inputs.json", scheduled)
    write_json(directory / "job.json", report | {"order": scheduled["order"]})
    seal_artifact(directory)
    with pytest.raises(ValueError, match="Trajectory gate failed"):
        trajectories(tmp_path, [scheduled], "study")


def test_1b_reads_pilot_study_and_validates_the_committed_seal(tmp_path):
    plan = {"jobs": [{"id": "pilot", "cell": {"key": "test"}, "replicate": 0, "order": ["B"]}]}
    pilot = {"prelaunch": plan, "study_commit": "study", "all_gates_passed": True, "jobs": plan["jobs"]}
    accuracy = {"points": [], "verdicts": []}
    write_json(tmp_path / "pilot.json", pilot)
    write_json(tmp_path / "accuracy_r2.json", accuracy)
    seal_artifact(tmp_path)
    pinned = sha(tmp_path / "SHA256SUMS")
    assert load_pilot(tmp_path, plan, pinned, "study") == (pilot, accuracy)
    write_json(tmp_path / "accuracy_r2.json", {"points": [1]})
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_pilot(tmp_path, plan, pinned, "study")
    seal_artifact(tmp_path)
    with pytest.raises(ValueError, match="approved version"):
        load_pilot(tmp_path, plan, pinned, "study")
