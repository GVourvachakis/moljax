import pytest

from benchmarks import pc_c1_stage1_wave as wave
from benchmarks.pc_c1_stage1_artifact import seal_artifact, sha
from benchmarks.pc_c1_stage1_dry_run import dry_run, synthetic_artifacts
from benchmarks.pc_c1_stage1_plan import pilot_plan, read_json, write_json
from benchmarks.pc_c1_stage1_reference import STEPS, ladder_levels
from benchmarks.pc_c1_stage1_verdict import point_test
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


@pytest.mark.parametrize(("wave_name", "task", "group"), [
    ("1a", "point", "64-42"), ("1b", "point", "64-43"), ("1b", "controls", "controls"),
])
def test_analysis_tasks_roundtrip_results_through_sealed_json(tmp_path, monkeypatch, wave_name, task, group):
    source = {"id": f"ladder-{group}"} if task == "point" else {"id": "reference-hopf", "problem": "hopf"}
    write_json(tmp_path / "plan.json", {"wave": wave_name, "jobs": [], "reference_jobs": [source]})
    result = {"points": [{"target": 0.25, "E_A": 1.0, "E_B": 2.0}]} if task == "point" else {"rows": []}
    monkeypatch.setattr(wave, "reference", lambda *_: None)
    monkeypatch.setattr(wave, "point_analysis" if task == "point" else "control_analysis",
                        lambda *_, **_options: result)
    assert wave.main([
        task, str(tmp_path / "plan.json"), str(tmp_path), str(tmp_path / "output"),
        "study", "--group", group,
    ]) == 0
    assert read_json(tmp_path / "output" / "partial.json")["result"] == result
    assert (tmp_path / "output" / "SHA256SUMS").is_file()


def test_seed43_uses_l10_and_three_finest_increments():
    assert ladder_levels({"size": 64, "seed": 43, "finest_level": 10})[-3:] == ("L9", "L10", "L8g")
    assert STEPS["L10"] == 4.8828125e-7
    with pytest.raises(ValueError, match="Unregistered"):
        ladder_levels({"size": 128, "seed": 43, "finest_level": 10})
    increments = {"e5": 3.0, "e6": 2.0, "e7": 1.0, "e8": 0.4, "e9": 0.1}
    assert point_test(1.0, 0.9, 1.0, increments, increments, None, finest=10)["passed"]
    assert not point_test(1.0, 0.9, 1.0, increments, increments, None)["test"]


def test_combine_both_waves_writes_every_publish_file(tmp_path, monkeypatch):
    original = pilot_plan(estimator=True)
    original_path = tmp_path / "pilot-plan.json"
    write_json(original_path, original)
    first = tmp_path / "pilot-artifacts"
    synthetic_artifacts(original, {"jobs": []}, "pilot-study", sha(original_path), first)
    monkeypatch.setattr(wave, "full_projection", lambda *_, **_options: {
        "assessable": True, "fits": True, "scenarios": [], "jobs": [],
    })
    pilot = tmp_path / "pilot"
    assert wave.main(["combine", str(original_path), str(first), str(pilot), "pilot-study"]) == 0
    assert (pilot / "STAGE1_TABLES.md").is_file()
    assert read_json(pilot / "status.json")["publishable"]

    next_plan = original | {
        "wave": "1b", "jobs": [job | {"replicate": 1, "id": f'{job["id"]}-replicate'} for job in original["jobs"]],
        "estimator_allowance": {"omitted": False},
    }
    next_path = tmp_path / "1b-plan.json"
    write_json(next_path, next_plan)
    output = dry_run(next_path, pilot, original_path, "1b-study", tmp_path)
    assert read_json(output / "status.json")["publishable"]
