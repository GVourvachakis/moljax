"""Verify the sealed Stage 1 job inputs and assemble the wave report."""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import jax

from benchmarks.pc_c1_stage1_analysis import accuracy_verdict, table, work_ratio, work_verdict
from benchmarks.pc_c1_stage1_artifact import seal_artifact, sha, verify_artifact
from benchmarks.pc_c1_stage1_diagnostics import (
    baseline_spreads,
    disagreement,
    reference_spreads,
    report_estimator,
    spread,
    spread_table,
)
from benchmarks.pc_c1_stage1_plan import full_projection, read_json, write_json
from benchmarks.pc_c1_stage1_points import control_analysis, point_analysis, precheck
from benchmarks.pc_c1_stage1_verdict import (
    cap_comparison,
    choose_cap,
    condition_three,
    deferred_cells,
)

RESULTS = Path("benchmarks/results/pc_c1/stage1")
COMPARATORS = {"B6", "B8"}
NON_ARMS = {"B", "fidelity", *COMPARATORS}


class WaveHold(ValueError):
    """A required job did not return a complete record."""


def artifact(root, name):
    """Select the latest artifact without overwriting earlier attempts."""
    choices = [(int(path.name.rsplit("-a", 1)[1]), path) for path in root.glob(f"{name}-a[0-9]*")]
    if not choices:
        raise WaveHold(f"No artifact for {name}")
    _, directory = max(choices)
    verify_artifact(directory)
    return directory


def trajectories(root, scheduled_jobs, code_commit):
    pairs, missing = [], []
    for scheduled in scheduled_jobs:
        try:
            directory = artifact(root, f"trajectory-{scheduled['id']}")
        except WaveHold as error:
            missing.append(str(error))
            continue
        if not (directory / "job.json").is_file():
            missing.append(f"No trajectory report for {scheduled['id']}")
            continue
        job = read_json(directory / "job.json")
        if (
            read_json(directory / "inputs.json") != scheduled
            or job["id"] != scheduled["id"] or job["cell"] != scheduled["cell"]
            or job["order"] != scheduled["order"] or job["replicate"] != scheduled["replicate"]
            or job["code_commit"] != code_commit
        ):
            raise ValueError(f"Trajectory job inputs differ from the plan: {scheduled['id']}")
        if (job["G-E"]["outcome"] == "fail" or
                "fidelity" in job["order"] and job["G-F"]["outcome"] != "pass"):
            raise ValueError(f"Trajectory gate failed in {job['id']}: G-E={job['G-E']}; G-F={job['G-F']}")
        if set(job["runs"]) != set(job["order"]):
            missing.append(f"No final trajectory report for {scheduled['id']}")
            continue
        if any(run["state"] in {"worker_error", "program_mismatch"} for run in job["runs"].values()):
            raise ValueError(f"Trajectory execution error in {job['id']}")
        pairs.append((job, directory))
    if missing:
        raise WaveHold(". ".join(missing))
    return pairs


def reference(root, job, code_commit, exhausted):
    try:
        directory = artifact(root, job["id"])
    except WaveHold:
        if exhausted:
            return None
        raise
    file = directory / "reference.json"
    if file.is_file():
        record = read_json(file)
        if record["job"] != job or record["code_commit"] != code_commit:
            raise ValueError(f"Wrong reference inputs in {job['id']}")
        if record["status"] in {"rhs_identity_failed", "unstable"}:
            raise ValueError(f"{job['id']} stopped: {record['status']}")
        if record["status"] == "complete":
            return directory
    if exhausted:
        return None
    raise WaveHold(f"Unfinished reference {job['id']}")


def gate_errors(jobs, references):
    """Compare every observed program within its problem-qualified cell."""
    seen, errors = {}, []
    for job in jobs:
        for name, run in job["runs"].items():
            if name == "fidelity":
                continue
            key = job["cell"]["key"], name
            observed = run.get("lowered_sha256")
            if observed is None:
                if run["state"] not in {"not_started", "deadline"} or name == "B" and key[0] in references:
                    errors.append({"job": job["id"], "key": key, "reason": "missing lowering"})
                continue
            golden = references.get(key[0]) if name == "B" else None
            expected, source = seen.setdefault(key, (golden or observed, "Stage 0" if golden else job["id"]))
            if observed != expected:
                errors.append({
                    "job": job["id"], "key": key, "expected": expected,
                    "observed": observed, "reference": source,
                })
    return errors


def load_pilot(directory, pilot_plan, expected_sha, code_commit):
    verify_artifact(directory)
    if sha(directory / "SHA256SUMS") != expected_sha:
        raise ValueError("Pilot result checksum manifest differs from the approved version")
    pilot = read_json(directory / "pilot.json")
    if pilot["prelaunch"] != pilot_plan or pilot["study_commit"] != code_commit or not pilot["all_gates_passed"]:
        raise ValueError("Pilot data differ from the approved study or have failed gates")
    expected = {job["id"]: job for job in pilot_plan["jobs"]}
    if len(pilot["jobs"]) != len(expected):
        raise ValueError("Wrong set of pilot jobs")
    for job in pilot["jobs"]:
        scheduled = expected.pop(job["id"])
        if any(job[field] != scheduled[field] for field in ("cell", "replicate", "order")):
            raise ValueError(f"Wrong pilot job {job['id']}")
    return pilot, read_json(directory / "accuracy_r2.json")


def copy_manifests(pairs, output):
    for job, artifact_dir in pairs:
        directory = output / "manifests" / job["id"]
        directory.mkdir(parents=True, exist_ok=True)
        for file in ("SHA256SUMS", "inputs.json", "job.json"):
            (directory / file).write_bytes((artifact_dir / file).read_bytes())
        for name in job["order"]:
            source = artifact_dir / name / "snapshots.json"
            if source.is_file():
                (directory / name).mkdir()
                (directory / name / "snapshots.json").write_bytes(source.read_bytes())


def host_class(host):
    return "AVX-512" if all(host["cpu_flags"][flag] for flag in ("avx512f", "avx512dq", "avx512vl")) else "Other"


def paired_rows(jobs, accuracy):
    verdicts = {(row["cell"], row["arm"]): row for row in accuracy["verdicts"]}
    cells = {}
    groups = defaultdict(list)
    for job in jobs:
        cell = job["cell"]
        if cell.get("problem"):
            continue
        key = cell["key"]
        cells[key] = cell
        baseline = job["runs"]["B"]
        for arm, run in job["runs"].items():
            if arm in NON_ARMS:
                continue
            groups[key, arm].append({
                "job": job["id"], "replicate": job["replicate"], "complete": run["complete"],
                "jvps": run["jvps"], "jvps_B": baseline["jvps"], "r": work_ratio(run, baseline),
                "complete_B": baseline["complete"],
                "cpu_model": job["host"]["cpu_model"], "host_class": host_class(job["host"]),
            })
    rows = []
    for (key, arm), pairs in sorted(groups.items()):
        pairs.sort(key=lambda row: row["replicate"])
        indices = [row["replicate"] for row in pairs]
        if len(set(indices)) != len(indices):
            raise ValueError(f"Multiple pairs for the same replicate in {key}, {arm}")
        verdict = verdicts.get((key, arm))
        rows.append({
            "cell": cells[key], "arm": arm, "replicates": pairs,
            "work": work_verdict([row["r"] for row in pairs]),
            "spread": spread([row["r"] for row in pairs]), "baseline_spread": baseline_spreads(pairs),
            "accuracy": verdict["verdict"] if verdict else "NOT ASSESSED", "accuracy_record": verdict,
        })
    return rows


def select_caps(rows):
    by_nk = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        cell = row["cell"]
        if cell["size"] == 64:
            by_nk[cell["nk"]][cell["key"]][row["arm"]] = row
    result = {}
    for nk, cells in sorted(by_nk.items()):
        choice = choose_cap(cells)
        cap = choice["C_star"]
        result[nk] = choice | {
            "deferred_128": deferred_cells(nk, cap),
            "same_gain": {arm: cap_comparison(cells, cap, arm) for arm in ("H1", "M")} if cap else {},
        }
    return result


def gather_partial(root, name, plan_sha):
    path = artifact(root, name) / "partial.json"
    if not path.is_file():
        raise WaveHold(f"No sealed analysis output for {name}")
    data = read_json(path)
    if data["plan_sha"] != plan_sha:
        raise ValueError(f"{name} used a different plan")
    if data["status"] == "STOP":
        raise ValueError(data["detail"])
    if data["status"] == "HOLD":
        raise WaveHold(data["detail"])
    return data["result"]


def group_id(cell):
    return "controls" if cell.get("problem") else f"{cell['size']}-{cell['seed']}"


def run_partial(task, group, plan, artifacts, study_commit, stage0, exhausted):
    references = plan["reference_jobs"]
    if task == "precheck":
        return precheck(stage0, RESULTS / "stage0_artifact_manifest.sha256", references, {
            job["id"]: reference(artifacts, job, study_commit, job["id"] in exhausted) for job in references
        })
    if task == "controls":
        pairs = trajectories(artifacts, (job for job in plan["jobs"] if job["cell"].get("problem")), study_commit)
        return control_analysis(pairs, {
            job["problem"]: reference(artifacts, job, study_commit, job["id"] in exhausted)
            for job in references if job.get("problem")
        })
    pairs = trajectories(artifacts, (
        job for job in plan["jobs"] if group_id(job["cell"]) == group
        and (job["replicate"] == 0 or plan.get("estimator", False))
    ), study_commit)
    job, = (job for job in references if job["id"] == f"ladder-{group}")
    return point_analysis(pairs, job, reference(artifacts, job, study_commit, job["id"] in exhausted),
                          descriptive=plan["wave"] == "1b" and group == "64-42")


def write_pilot_summary(plan, jobs, accuracy, guard, output, study_commit):
    from benchmarks.pc_c1_stage1_analysis import render

    for job in jobs:
        for arm, run in job["runs"].items():
            if arm not in NON_ARMS:
                run["paired_JVP_ratio"] = work_ratio(run, job["runs"]["B"])
    projection = full_projection(jobs, expected_B_sha256=plan["expected_B_sha256"])
    pilot = {
        "prelaunch": plan, "jobs": jobs, "study_commit": study_commit,
        "all_gates_passed": True, "stage1b_projection": projection,
    }
    write_json(output / "pilot.json", pilot)
    write_json(output / "accuracy.json", guard)
    lines = [render(pilot, accuracy), "## S1-A1 references", "", table(
        ("Cell", "Arm", "Accuracy", "Reference-valid points", "First bind"),
        ((r["cell"], r["arm"], r["verdict"], r["reference_valid_points"], r["t_bind"]) for r in accuracy["verdicts"]),
    )]
    (output / "STAGE1_TABLES.md").write_text("\n".join(lines) + "\n")
    return "HOLD" if not projection["assessable"] else "STOP" if not projection["fits"] else "complete"


def setting_comparison(jobs, errors):
    """Keep the B snapshot matched to E when a cell was split across jobs."""
    jobs = {job["id"]: job for job in jobs}
    settings = defaultdict(dict)
    for row in sorted(errors, key=lambda row: row["job"]):
        job = jobs[row["job"]]
        cell = job["cell"]
        if row["run"] not in {"B", "E"}:
            continue
        configuration = tuple(cell[key] for key in ("size", "seed", "method", "rtol"))
        matched = "E" in job["runs"]
        for field, value in row["E"].items():
            key = (*configuration, job["replicate"], row["target"], field)
            setting = settings[key].setdefault(cell["nk"], {})
            if row["run"] not in setting or matched:
                setting[row["run"]] = {
                    "error": value, "job": job["id"],
                    "accepted": job["runs"][row["run"]]["accepted"],
                }
    return [
        dict(zip(("size", "seed", "method", "rtol", "replicate", "target", "field"), key, strict=True)) | rows
        for key, rows in sorted(settings.items()) if rows.keys() >= {"K0", "K1"}
    ]


def assemble(args, plan, plan_sha):
    pairs = trajectories(args.artifacts, plan["jobs"], args.study_commit)
    jobs = [job for job, _ in pairs]
    pilot_accuracy = None
    if plan["wave"] == "1b":
        pilot, pilot_accuracy = load_pilot(
            args.pilot, read_json(args.pilot_plan), args.pilot_manifest_sha, args.pilot_study_commit,
        )
        jobs = pilot["jobs"] + jobs
    errors = gate_errors(jobs, plan["expected_B_sha256"])
    if errors:
        write_json(args.output / "gate_differences.json", errors)
        raise ValueError(f"G-E disagreed on {len(errors)} program hashes")

    scheduled_groups = {group_id(job["cell"]) for job in plan["jobs"]}
    point_jobs = [
        gather_partial(args.artifacts, f"points-{job['id'].removeprefix('ladder-')}", plan_sha)
        for job in plan["reference_jobs"] if not job.get("problem")
        and job["id"].removeprefix("ladder-") in scheduled_groups
    ]
    nicks = ("points", "verdicts", "run_errors")
    accuracy = {name: [row for part in point_jobs for row in part[name]] for name in nicks}
    reference_data = {
        "levels": [part["levels"] for part in point_jobs],
        "precheck": gather_partial(args.artifacts, "precheck", plan_sha) if plan["wave"] == "1a" else None,
    }
    guard = {"points": [row for part in point_jobs for row in part["guard_points"]]}
    comparisons = defaultdict(dict)
    cells = {job["id"]: job["cell"] for job in jobs}
    for point in guard["points"]:
        cell = cells[point["job"]]
        key = cell["method"], cell["nk"], point["target"], point["field"]
        comparisons[key].setdefault(cell["rtol"], {})[point["job"]] = point["m"]
    guard["m_comparison"] = [
        {"method": method, "nk": nk, "target": target, "field": field,
         "rtol_1e-04": rows.get(1e-4, {}), "rtol_1e-06": rows.get(1e-6, {})}
        for (method, nk, target, field), rows in sorted(comparisons.items())
    ]
    by_group = defaultdict(list)
    for point in guard["points"]:
        by_group[point["job"], point["arm"]].append(point)
    guard["verdicts"] = [
        {"job": job, "arm": arm, "cell": cells[job]["key"], "verdict": accuracy_verdict(points)}
        for (job, arm), points in sorted(by_group.items())
    ]
    guard["assessed"] = True
    copy_manifests(pairs, args.output)
    if plan["wave"] == "1a":
        write_json(args.output / "accuracy_r2.json", accuracy)
        write_json(args.output / "reference_r2.json", reference_data)
        if plan.get("estimator", False):
            report_estimator(args.output, pairs, None, [], None, reference_spreads(accuracy["points"]), False)
        return write_pilot_summary(plan, jobs, accuracy, guard, args.output, args.study_commit)

    for name in nicks:
        accuracy[name] = pilot_accuracy[name] + accuracy[name]
    rows = paired_rows(jobs, accuracy)
    control_data = gather_partial(args.artifacts, "controls", plan_sha)
    control_rows = control_data["rows"]
    controls = [r for r in control_rows if r["replicate"] == 0]
    control_groups = defaultdict(list)
    for row in control_rows:
        control_groups[row["problem"], row["method"], row["arm"]].append(row)
    for row in controls:
        variants = sorted(control_groups[row["problem"], row["method"], row["arm"]], key=lambda v: v["replicate"])
        row["replicates"] = [
            {key: v[key] for key in ("replicate", "r", "reference_ratios", "job")}
            for v in variants
        ]
        row["spread"] = spread([v["r"] for v in variants])
        row["baseline_spread"] = baseline_spreads([
            {"job": v["job"], "complete": v["B_complete"], "jvps_B": v["JVP_B"]} for v in variants
        ])
        row["replicates_disagree"] = disagreement(row["replicates"])
    reference_data["control_levels"] = control_data["levels"]
    by_arm = defaultdict(list)
    for row in controls:
        by_arm[row["arm"]].append(row)
    control_verdicts = {arm: condition_three(values) for arm, values in by_arm.items()}
    cap = select_caps(rows)
    write_json(args.output / "stage1b.json", {
        "plan": plan, "jobs": jobs, "study_commit": args.study_commit,
        "work": rows, "all_gates_passed": True,
    })
    write_json(args.output / "controls.json", controls)
    write_json(args.output / "controls_verdict.json", control_verdicts)
    write_json(args.output / "accuracy.json", guard)
    write_json(args.output / "accuracy_r2.json", accuracy)
    write_json(args.output / "reference_r2.json", reference_data)
    write_json(args.output / "cap_vs_memory.json", cap)
    comparisons = setting_comparison(jobs, accuracy["run_errors"])
    write_json(args.output / "step_setting_comparison.json", {"points": comparisons})
    body = [
        "# PC-C1 Stage 1b", "", "## Schnakenberg", "",
        table(("Cell", "Arm", "Paired JVP ratios", "Work", "Accuracy", "Median B′ diagnostic"), (
            (row["cell"]["key"], row["arm"], ", ".join(str(r["r"]) for r in row["replicates"]),
             row["work"], row["accuracy"], (row["accuracy_record"] or {}).get("median_valid_e_A_over_e_B"))
            for row in rows
        )), "", "## Controls", "",
        table(("Problem", "Method", "Arm", "JVP ratio", "Verdict"), (
            (row["problem"], row["method"], row["arm"], row["r"], row["verdict"]) for row in controls
        )), "", table(("Arm", "Condition 3"), ((arm, row["outcome"]) for arm, row in control_verdicts.items())),
        "", "## Fixed cap", "", table(("NK", "C*", "Recommendation"), (
            (nk, row["C_star"], row["same_gain"].get("M", {}).get("recommendation")) for nk, row in cap.items()
        )), "",
    ]
    body.extend(["", "## B and E by Krylov setting", "",
                 "Entries give the error and the total accepted steps in the matched run.", "",
                 table(("Size", "Seed", "Method", "rtol", "Replicate", "Target", "Field",
                        "B K0", "E K0", "B K1", "E K1"), (
                     (*(row[key] for key in ("size", "seed", "method", "rtol", "replicate", "target", "field")),
                      *(f'{run["error"]}, {run["accepted"]}' if run else None
                        for nk in ("K0", "K1") for arm in ("B", "E") for run in (row[nk].get(arm),)))
                     for row in comparisons
                 )), ""])
    if plan.get("estimator", False):
        refs = reference_spreads(accuracy["points"])
        report_estimator(args.output, pairs, args.pilot, control_rows, rows, refs,
                         plan["estimator_allowance"]["omitted"])
        e_outcomes = read_json(args.output / "estimator_arm.json")["summary"]
        body.extend(["", "## Estimator summary", "", table(("Setting", "Outcome", "Failed", "Unavailable"), (
                         (setting, row["outcome"], row["failures"], row["missing"])
                         for setting, row in e_outcomes.items()
                     )), "", "## Work spreads", "", spread_table(rows), "", "## Control realization spreads", "",
                     table(("Problem", "Method", "Arm", "Defined", "Min", "Max", "B max/min by part", "Disagree"), (
                         (r["problem"], r["method"], r["arm"], r["spread"]["defined"],
                          r["spread"]["minimum"], r["spread"]["maximum"],
                          {part: s["max_over_min"] for part, s in r["baseline_spread"].items()},
                          r["replicates_disagree"]) for r in controls
                     )), "", "## Reference ratio spreads", "",
                     table(("Cell", "Arm", "Target", "Field", "Defined", "Min", "Max"), (
                         (r["cell"], r["arm"], r["target"], r["field"], r["defined"], r["minimum"], r["maximum"])
                         for r in refs
                     )), ""])
    (args.output / "STAGE1_TABLES.md").write_text("\n".join(body))
    return "complete"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("point", "precheck", "controls", "combine"))
    parser.add_argument("plan", type=Path)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("study_commit")
    parser.add_argument("--group")
    parser.add_argument("--stage0", type=Path)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--pilot-plan", type=Path)
    parser.add_argument("--pilot-manifest-sha")
    parser.add_argument("--pilot-study-commit")
    parser.add_argument("--exhausted", nargs="*", default=())
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_enable_x64", True)
    plan_sha = sha(args.plan)
    plan = read_json(args.plan)
    record = {
        "plan_sha": plan_sha, "status": "complete",
        "dependencies": {
            job: value["result"] for job, value in json.loads(os.environ.get("PC_DEPENDENCIES", "{}")).items()
        },
    }
    try:
        if args.task == "combine":
            record["status"] = assemble(args, plan, plan_sha)
            record["publishable"] = True
        else:
            record["result"] = run_partial(
                args.task, args.group, plan, args.artifacts, args.study_commit, args.stage0, args.exhausted,
            )
    except WaveHold as error:
        record.update(status="HOLD", detail=str(error))
    except (OSError, ValueError) as error:
        record.update(status="STOP", detail=str(error))
    write_json(args.output / ("status.json" if args.task == "combine" else "partial.json"), record)
    seal_artifact(args.output)
    print(record.get("detail", record["status"]), flush=True)
    return 0 if record["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
