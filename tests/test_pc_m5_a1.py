import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.pc_c1_problem import FIELDS
from benchmarks.pc_c1_stage1_artifact import seal_artifact, sha, verify_artifact
from benchmarks.pc_c1_stage1_plan import json_bytes, read_json, write_json
from benchmarks.pc_c1_stage1_reference import TARGETS
from benchmarks.pc_m5_a1 import main
from benchmarks.pc_m5_a2 import A1_STUDY
from benchmarks.pc_m5_a2 import main as a2_main
from benchmarks.pc_m5_plan import CONTROL_PRICES, make_a2_plan, make_plan


def test_a1_price_uses_all_control_passes_and_trims_in_order():
    plan = make_plan(a1=True)
    assert sum(CONTROL_PRICES.values()) == pytest.approx(864.947640734)
    assert [row["removed"] for row in plan["projections"]] == [[], ["128² rtol 1e-6"]]
    assert plan["runner_hours"] == pytest.approx(6.702057607642511)
    assert Path("benchmarks/results/pc_m5/plan_a1.json").read_bytes() == json_bytes(plan)
    fallback = make_plan(a1=True, own_ladder=True)
    assert fallback["reference_jobs"][0]["finest_level"] == 10
    assert fallback["runner_hours"] - plan["runner_hours"] == pytest.approx(3084.1900276259585 / 3600)


def record(arm, jvps):
    return {"id": arm, "arm": arm, "newton_tol": 1e-8, "jvps": jvps, "complete": True,
            "attempts": 100, "solver_failures": {"Budget": 0}, "seconds_instrumented": 1.0,
            "timing": {"complete": True, "median_seconds": 1.0}}


def snapshots(directory, value):
    directory.mkdir()
    write_json(directory / "snapshots.json", {str(t): {"time": t, "index": i} for i, t in enumerate(TARGETS)})
    for index in range(len(TARGETS)):
        np.savez(directory / f"snapshot-{index}.npz", **{field: np.full((4, 4), value) for field in FIELDS})


def test_summary_writes_the_a1_publication_with_separate_decisions(tmp_path):
    study = "synthetic-study"
    root = tmp_path / "artifacts"
    root.mkdir()
    reference = tmp_path / "ladder-64-43"
    reference.mkdir()
    write_json(reference / "reference.json", {
        "code_commit": "synthetic-reference", "status": "complete", "rhs_identity": {"passed": True},
        "job": {"id": "ladder-64-43", "size": 64, "seed": 43, "horizon": 2},
        "targets": TARGETS, "levels": {f"L{level}": {} for level in range(7, 11)},
    })
    for level, value in zip(range(7, 11), (1.008, 1.003, 1.0001, 1.0), strict=True):
        np.savez(reference / f"L{level}.npz", **{
            f"{idx}_{field}": np.full((4, 4), value) for idx in range(len(TARGETS)) for field in FIELDS
        })
    seal_artifact(reference)

    jobs = []
    for name, role, problem, runs in (
        ("pattern", "confirmatory", "schnakenberg", [record("F1", 100), record("M1", 40), record("X0", 40)]),
        ("control", "control", "hopf", [record("F0", 100), record("M0", 100), record("X0", 100)]),
    ):
        directory = root / name
        directory.mkdir()
        job = {"id": name, "rtol": 1e-4, "method": "cn", "size": 64, "seed": 43,
               "role": role, "problem": problem, "runs": [{"id": row["id"], "arm": row["arm"],
                                                        "newton_tol": row["newton_tol"]} for row in runs],
               "reference": "ladder-64-43" if role == "confirmatory" else None}
        jobs.append(job)
        if role == "confirmatory":
            for arm, value in (("F1", 1.01), ("M1", 1.009), ("X0", 1.015)):
                snapshots(directory / arm, value)
        write_json(directory / "cell.json", {"job": job, "study_commit": study, "runs": runs})
        seal_artifact(directory)

    plan = tmp_path / "plan.json"
    write_json(plan, {"schema": "pc-m5-plan-a1", "fits_ceiling": True, "runner_hours": 1.0, "jobs": jobs})
    sources = tmp_path / "references.json"
    write_json(sources, {"ladder-64-43": {"commit": "synthetic-reference", "directory": str(reference)}})
    output = tmp_path / "output"
    main(["summarize", str(plan), str(output), study, "--artifacts", str(root), "--references", str(sources)])
    verify_artifact(output)
    result = read_json(output / "pc_m5_a1.json")
    assert result["plan_sha256"] == sha(plan)
    assert result["decisions"]["M1"]["decision"] == "state-aware mean-field option"
    assert result["decisions"]["X0"]["decision"] == "negative result"
    assert result["cells"]["pattern"]["outcomes"]["M1"]["valid_points"] == 8
    assert "negative result" in (output / "PC_M5_A1_RESULTS.md").read_text()

    np.savez(reference / "L9.npz", **{
        f"{idx}_{field}": np.full((4, 4), 1.004) for idx in range(len(TARGETS)) for field in FIELDS
    })
    seal_artifact(reference)
    unresolved = tmp_path / "unresolved"
    main(["summarize", str(plan), str(unresolved), study, "--artifacts", str(root), "--references", str(sources)])
    verify_artifact(unresolved)
    result = read_json(unresolved / "pc_m5_a1.json")
    assert {row["decision"] for row in result["decisions"].values()} == {"not assessed"}
    assert result["cells"]["pattern"]["outcomes"]["M1"]["valid_points"] == 0


def test_frozen_a2_plan_contains_152_admitted_runs():
    plan = make_a2_plan()
    assert Path("benchmarks/results/pc_m5/plan_a2.json").read_bytes() == json_bytes(plan)
    assert sum(len(job["runs"]) * len(job["realizations"]) for job in plan["jobs"]) == 152
    assert plan["runner_hours"] == pytest.approx(1.6078079207175462)
    assert plan["fits_ceiling"]


def test_a2_summary_carries_a_single_realization_failure_through_to_publication(tmp_path):
    a1, a2 = tmp_path / "a1", tmp_path / "a2"
    original = a1 / "pc-m5-cell-pattern"
    added = a2 / "pc-m5-a2-cell-pattern-a1"
    original.mkdir(parents=True)
    added.mkdir(parents=True)
    reference = tmp_path / "reference"
    reference.mkdir()
    write_json(reference / "reference.json", {
        "code_commit": "reference", "status": "complete", "rhs_identity": {"passed": True},
        "job": {"id": "ladder-64-43", "size": 64, "seed": 43, "horizon": 2},
        "targets": TARGETS, "levels": {f"L{level}": {} for level in range(7, 11)},
    })
    for level, value in zip(range(7, 11), (1.008, 1.003, 1.0001, 1.0), strict=True):
        np.savez(reference / f"L{level}.npz", **{
            f"{idx}_{field}": np.full((4, 4), value) for idx in range(len(TARGETS)) for field in FIELDS
        })
    seal_artifact(reference)

    specs = [{"id": arm, "arm": arm, "newton_tol": 1e-8} for arm in ("M0", "M1", "X0", "X1")]
    job = {"id": "pattern", "rtol": 1e-4, "method": "cn", "size": 64, "seed": 43, "role": "confirmatory",
           "problem": "schnakenberg", "reference": "ladder-64-43", "runs": specs, "realizations": [1, 2, 3, 4]}

    def make_rows(directory, number):
        rows = []
        if number == 0:
            rows.append(record("F1", 100))
            snapshots(directory / "F1", 1.01)
        for spec in specs:
            arm = spec["arm"]
            budget = 2 if arm == "X0" and number == 3 else 0
            row = record(arm, 40) | {"program_sha256": "a" * 64, "solver_failures": {"Budget": budget}}
            rows.append(row)
            snapshots(directory / arm, 1.009)
            if arm == "M0":
                with gzip.open(directory / arm / "attempts.jsonl.gz", "wt") as stream:
                    stream.write(json.dumps({"cause": "S", "t": 0.125,
                                             "primary": {"finite": True, "converged": True},
                                             "auxiliary": {"finite": True, "converged": False}}) + "\n")
        return rows

    first = make_rows(original, 0)
    seal_artifact(original)
    for number in job["realizations"]:
        directory = added / f"r{number}"
        directory.mkdir()
        write_json(directory / "cell.json", {"study_commit": "synthetic", "job": job, "realization": number,
                                             "runs": make_rows(directory, number)})
        seal_artifact(directory)
    seal_artifact(added)

    original_summary = tmp_path / "a1-summary"
    original_summary.mkdir()
    points = [{"test": "reference", "passed": True}] * 8
    source = {"study_commit": A1_STUDY, "plan_sha256": "a1-plan",
              "cells": {"pattern": {"job": job, "runs": first, "cell_manifest_sha256": sha(original / "SHA256SUMS"),
                                    "reference_manifest_sha256": sha(reference / "SHA256SUMS"),
                                    "accuracy": dict.fromkeys(("M1", "X0", "X1"), points)}},
              "decisions": {arm: {"verdicts": {"controls": {"cells": {"control": True}}}}
                            for arm in ("M1", "X0")}}
    write_json(original_summary / "pc_m5_a1.json", source)
    seal_artifact(original_summary)
    plan = tmp_path / "plan.json"
    write_json(plan, {"schema": "pc-m5-plan-a2", "fits_ceiling": True, "runner_hours": 1.0,
                      "a1_plan_sha256": "a1-plan", "jobs": [job]})
    references = tmp_path / "references.json"
    write_json(references, {"ladder-64-43": {"commit": "reference", "directory": str(reference)}})
    output = tmp_path / "output"
    a2_main(["summarize", str(plan), str(output), "synthetic", "--a1-summary", str(original_summary),
             "--a1-artifacts", str(a1), "--artifacts", str(a2), "--references", str(references)])
    verify_artifact(output)
    result = read_json(output / "pc_m5_a2.json")
    assert result["decisions"]["X0"]["decision"] == "negative result"
    assert result["decisions"]["X1"]["decision"] == "E and mean-field at restart 50"
    assert result["decisions"]["M1"]["decision"] == "state-aware mean-field option"
    rows = result["cells"]["pattern"]
    assert [row["failures"] for row in rows["X0"]] == [True, True, True, False, True]
    assert all(row["valid_points"] == 8 for row in rows["X0"])
    assert rows["M0"][3]["solve_failures"] == {"primary": 0, "auxiliary": 1, "both": 0}
    assert rows["M0"][3]["first_failure_time"] == 0.125
    assert "E and mean-field at restart 50" in (output / "PC_M5_A2_RESULTS.md").read_text()
