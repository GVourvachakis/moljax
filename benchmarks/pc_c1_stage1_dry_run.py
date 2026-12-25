"""Exercise the wave 1b combine with a real, sealed pilot and synthetic 1b inputs."""

import argparse
import hashlib
from pathlib import Path

from benchmarks.pc_c1_problem import FIELDS
from benchmarks.pc_c1_stage1_artifact import seal_artifact, sha, verify_artifact
from benchmarks.pc_c1_stage1_plan import read_json, write_json
from benchmarks.pc_c1_stage1_reference import TARGETS
from benchmarks.pc_c1_stage1_wave import NON_ARMS, group_id, main

SYNTHETIC = "synthetic-dry-run"
PUBLISH_FILES = {
    "stage1b.json", "controls.json", "accuracy.json", "accuracy_r2.json", "reference_r2.json",
    "controls_verdict.json", "cap_vs_memory.json", "STAGE1_TABLES.md", "status.json",
    "SHA256SUMS", "manifests", "estimator_arm.json", "step_ratio.json", "realizations.json",
    "step_setting_comparison.json",
}


def synthetic_artifacts(plan, pilot, study, plan_sha, directory):
    programs = {
        (job["cell"]["key"], name): run["lowered_sha256"]
        for job in pilot["jobs"] for name, run in job["runs"].items()
        if run.get("lowered_sha256")
    }
    point_groups = {
        reference["id"].removeprefix("ladder-"): {
            "points": [], "verdicts": [], "run_errors": [], "guard_points": [],
            "levels": {"synthetic": True, "id": reference["id"]},
        }
        for reference in plan["reference_jobs"] if reference["id"].startswith("ladder-")
    }
    controls = {"rows": [], "levels": {"synthetic": True}}
    for job in plan["jobs"]:
        cell, job_id, replicate = job["cell"], job["id"], job["replicate"]
        where = directory / f"trajectory-{job_id}-a1"
        where.mkdir(parents=True)
        runs = {}
        for name in job["order"]:
            key = cell["key"], name
            expected_b = plan["expected_B_sha256"].get(cell["key"]) if name == "B" else None
            digest = expected_b or programs.get(key, hashlib.sha256("|".join(key).encode()).hexdigest())
            horizon = 2.5 if name in {"B6", "B8"} else cell.get("horizon", 100.0)
            runs[name] = dict(
                state="finished", complete=True, core_status=0, jvps=100 if name == "B" else 80,
                lowered_sha256=digest, t_bind=None, horizon=horizon, final_time=horizon,
                accepted=10, attempts=10, seconds=1.0, synthetic=True,
            )
        report = job | dict(
            code_commit=study, run_id=SYNTHETIC, runs=runs,
            host={"cpu_model": "synthetic", "cpu_flags": dict.fromkeys(("avx512f", "avx512dq", "avx512vl"), False)},
        )
        report["G-E"] = {"outcome": "pass"}
        report["G-F"] = {"outcome": "pass" if "fidelity" in job["order"] else "not assessed"}
        write_json(where / "inputs.json", job)
        write_json(where / "job.json", report)
        seal_artifact(where)

        if cell.get("problem"):
            for name in job["order"]:
                if name in NON_ARMS:
                    continue
                controls["rows"].append(dict(
                    problem=cell["problem"], method=cell["method"], job=job_id, replicate=replicate,
                    arm=name, r=0.8, JVP_B=100, B_complete=True, verdict="NO LOSS",
                    reference_ratios=dict.fromkeys(FIELDS, 1.0),
                ))
            continue
        part = point_groups[group_id(cell)]
        for name in job["order"]:
            if name == "fidelity":
                continue
            for target in TARGETS:
                part["run_errors"].append(dict(
                    job=job_id, cell=cell["key"], run=name, target=target, time=target,
                    E=dict.fromkeys(FIELDS, 1e-6 if name == "B" else 9e-7), increments={},
                ))
            if name in NON_ARMS:
                continue
            if replicate == 0:
                part["verdicts"].append(dict(
                    job=job_id, cell=cell["key"], arm=name, verdict="PASS-R", reference_valid_points=8,
                    valid_points=8, median_valid_e_A_over_e_B=0.9, t_bind=None,
                ))
            for target in TARGETS:
                for field in FIELDS:
                    part["points"].append(dict(
                        job=job_id, cell=cell["key"], replicate=replicate, arm=name, target=target,
                        field=field, test="reference", passed=True, E_A_over_E_B=0.9,
                    ))
    tasks = {"controls": controls, "precheck": {"synthetic": True}}
    tasks.update({f"points-{key}": result for key, result in point_groups.items()})
    for name, result in tasks.items():
        where = directory / f"{name}-a1"
        where.mkdir(parents=True)
        write_json(where / "partial.json", dict(status="complete", plan_sha=plan_sha, result=result, synthetic=True))
        seal_artifact(where)


def dry_run(plan_path, pilot_path, original_plan, study, scratch):
    plan = read_json(plan_path)
    pilot = read_json(pilot_path / "pilot.json")
    artifacts = scratch / "synthetic-artifacts"
    output = scratch / "synthetic-output"
    synthetic_artifacts(plan, pilot, study, sha(plan_path), artifacts)
    status = main([
        "combine", str(plan_path), str(artifacts), str(output), study,
        "--pilot", str(pilot_path), "--pilot-plan", str(original_plan),
        "--pilot-study-commit", pilot["study_commit"], "--pilot-manifest-sha", sha(pilot_path / "SHA256SUMS"),
    ])
    if status != 0:
        raise ValueError(f"Synthetic wave 1b combine failed: {read_json(output / 'status.json')}")
    verify_artifact(output)
    if {file.name for file in output.iterdir()} != PUBLISH_FILES:
        raise ValueError("Synthetic combine did not write the entire publication")
    if not read_json(output / "status.json").get("publishable"):
        raise ValueError("Synthetic output failed the publication gate")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("original_plan", type=Path)
    parser.add_argument("study")
    parser.add_argument("scratch", type=Path)
    args = parser.parse_args()
    print(dry_run(args.plan, args.pilot, args.original_plan, args.study, args.scratch))
