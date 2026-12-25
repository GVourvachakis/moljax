from pathlib import Path

import numpy as np
import pytest

from benchmarks.pc_c1_problem import FIELDS
from benchmarks.pc_c1_stage1_artifact import seal_artifact, sha, verify_artifact
from benchmarks.pc_c1_stage1_plan import json_bytes, read_json, write_json
from benchmarks.pc_c1_stage1_reference import TARGETS
from benchmarks.pc_m5_a1 import main
from benchmarks.pc_m5_plan import CONTROL_PRICES, make_plan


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
