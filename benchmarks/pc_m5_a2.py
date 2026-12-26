"""Lower, run and assess the registered PC-M5 A2 rounding realizations."""

import argparse
import re
from collections import Counter
from pathlib import Path

import jax

from benchmarks import pc_c1_run as stage0
from benchmarks.pc_c1_fidelity import lower_python_steps
from benchmarks.pc_c1_problem import MAX_STEPS, Cell, Problem
from benchmarks.pc_c1_stage1_analysis import snapshots, table
from benchmarks.pc_c1_stage1_artifact import seal_artifact, sha, verify_artifact
from benchmarks.pc_c1_stage1_estimator import EstimatorObserver
from benchmarks.pc_c1_stage1_plan import read_json, write_json
from benchmarks.pc_m5 import StudyPort
from benchmarks.pc_m5_a1 import accuracy_from_snapshots, run_cell, verified_reference
from benchmarks.pc_m5_plan import A2_CEILING_HOURS

ARMS = ("M1", "X0", "X1")
A1_RESULTS = Path("benchmarks/results/pc_m5/a1")
A1_STUDY = "184ccee29217b58656827ec6e26336d71e9bef25"


def a1_summary(plan, source):
    verify_artifact(source)
    result = read_json(source / "pc_m5_a1.json")
    if result["plan_sha256"] != plan["a1_plan_sha256"] or result["study_commit"] != A1_STUDY:
        raise ValueError("The A1 summary differs from the frozen source")
    return result


def source_runs(job, source):
    rows = {row["id"]: row for row in source["runs"]}
    return {run["id"]: rows[run["id"]] for run in job["runs"]}


def a1_hashes(job, source):
    expected = {key: row["program_sha256"] for key, row in source_runs(job, source).items()}
    if any(not re.fullmatch(r"[a-f0-9]{64}", digest) for digest in expected.values()):
        raise ValueError(f'{job["id"]} has an invalid A1 program digest')
    return expected


def lower_cell(job, expected):
    problem = Problem(job["size"], job["seed"])
    for spec in job["runs"]:
        cell = Cell(job["size"], job["method"], job["rtol"], job["seed"], spec["nk"])
        ports = [StudyPort(spec, job, Path("."), problem, realization) for realization in job["realizations"]]
        front = ports[0]
        factory = EstimatorObserver if front.estimator else stage0.observer.Observer
        watch = factory(lambda _row: None, seed=cell.seed)
        front.build(problem.model, cell.method_enum, MAX_STEPS, MAX_STEPS, cell.pid(),
                    problem.preconditioner, stage0.nk_params(cell), watch,
                    rho=lambda y: stage0.observer.reaction_radius(problem, y), instruments=True)
        _, hashes = lower_python_steps(front.driver, problem.y0, 0.0, job["horizon"], tuple(p.dt0 for p in ports))
        digest = expected[spec["id"]]
        for number, actual in zip(job["realizations"], hashes, strict=True):
            if actual != digest:
                raise ValueError(f'{job["id"]} {spec["id"]} realization {number}: {actual} differs from A1 {digest}')
        jax.clear_caches()
    return {"id": job["id"], "hashes": expected}


def run_repetitions(job, output, study_commit, expected):
    if set(expected) != {spec["id"] for spec in job["runs"]}:
        raise ValueError(f'{job["id"]} is missing checked A1 program hashes')
    output.mkdir(parents=True, exist_ok=False)
    for number in job["realizations"]:
        run_cell(job, output / f"r{number}", study_commit, realization=number, expected=expected)
    seal_artifact(output)


def verified_repetitions(job, artifacts, study_commit, expected):
    prefix = f'pc-m5-a2-cell-{job["id"]}-a'
    directories = list(artifacts.glob(f"{prefix}[0-9]*"))
    if not directories:
        raise ValueError(f'{job["id"]} has no sealed A2 artifact')
    root = max(directories, key=lambda path: int(path.name.removeprefix(prefix)))
    verify_artifact(root)
    rows = {}
    for number in job["realizations"]:
        directory = root / f"r{number}"
        verify_artifact(directory)
        report = read_json(directory / "cell.json")
        if (report["study_commit"] != study_commit or report["job"] != job or report["realization"] != number
                or {run["id"]: run["program_sha256"] for run in report["runs"]} != expected):
            raise ValueError(f'{job["id"]} realization {number} differs from its A2 inputs or A1 hashes')
        rows[number] = (report["runs"], directory)
    return rows, sha(root / "SHA256SUMS")


def m0_failures(directory):
    counts = Counter()
    first_time = None
    for row in stage0.read_rows(directory / "attempts.jsonl.gz"):
        if row["cause"] != "S":
            continue
        if first_time is None:
            first_time = row["t"]
        failed = [
            role for role in ("primary", "auxiliary")
            if row[role] is not None and (not row[role]["converged"] or not row[role]["finite"])
        ]
        counts["both" if len(failed) == 2 else failed[0]] += 1
    return {"solve_failures": {name: counts[name] for name in ("primary", "auxiliary", "both")},
            "first_failure_time": first_time}


def accuracy_state(points, complete):
    valid = [point for point in points if point["test"] == "reference"]
    return {
        "valid_points": len(valid),
        "accuracy": False if not complete else all(point["passed"] for point in valid) if valid else None,
        "points": points,
    }


def repetition_results(job, a1, original, repetitions, references):
    baseline, = (
        row for row in a1["runs"]
        if row["arm"] == "F1" and row["newton_tol"] == (1e-8 if job["size"] == 64 else 1e-7)
    )
    result = {arm: [] for arm in (*ARMS, "M0")}
    accuracy, reference_sha = {}, None
    if job["reference"] is not None:
        directory, commit = references[job["reference"]]
        levels, finest = verified_reference(directory, job, commit)
        targets = {"F1": snapshots(original / baseline["id"])}
        for number, (runs, where) in repetitions.items():
            for row in runs:
                if row["arm"] in ARMS:
                    targets[row["arm"], number] = snapshots(where / row["id"])
        accuracy = accuracy_from_snapshots(job, targets, levels, finest)
        reference_sha = sha(directory / "SHA256SUMS")
        if reference_sha != a1["reference_manifest_sha256"]:
            raise ValueError(f'{job["id"]} uses a different reference from A1')
    for number, (runs, directory) in repetitions.items():
        for row in runs:
            arm = row["arm"]
            recorded = row | {"realization": number}
            if arm == "M0":
                recorded.update(m0_failures(directory / row["id"]))
            else:
                complete = row["complete"] and baseline["complete"]
                attempts = row["attempts"]
                budget = row["solver_failures"].get("Budget", 0)
                recorded.update(failures=complete and attempts > 0 and budget <= 0.01 * attempts,
                                baseline_jvps=baseline["jvps"], work=complete and row["jvps"] <= 0.5 * baseline["jvps"])
                if job["reference"] is not None:
                    points = a1["accuracy"][arm] if number == 0 else accuracy[arm, number]
                    recorded.update(accuracy_state(points, complete))
            result[arm].append(recorded)
    return {arm: rows for arm, rows in result.items() if rows}, reference_sha


def decisions(cells, accuracy_only, controls):
    result = {}
    for arm in ARMS:
        verdicts = {
            label: {
                cell: all(row[label] for row in runs[arm])
                for cell, runs in cells.items()
            } for label in ("failures", "work")
        }
        verdicts["accuracy"] = {
            cell: [row["accuracy"] for row in runs[arm]]
            for cell, runs in cells.items() if "accuracy" in runs[arm][0]
        } | {cell: [values[arm]["accuracy"]] for cell, values in accuracy_only.items()}
        verdicts["controls"] = controls["M1" if arm == "M1" else "X0"]
        summaries = {}
        for label, rows in verdicts.items():
            values = [value for entries in rows.values() for value in (entries if isinstance(entries, list) else [entries])]
            if not values:
                raise ValueError(f"Missing A2 evidence for {arm} {label}")
            status = "not assessed" if any(value is None for value in values) else "holds" if all(values) else "fails"
            summaries[label] = {"result": status, "cells": rows}
        states = {label: row["result"] for label, row in summaries.items()}
        if states["accuracy"] == "not assessed":
            recommendation = "not assessed"
        elif all(state == "holds" for state in states.values()):
            recommendation = {
                "M1": "state-aware mean-field option",
                "X0": "E and mean-field at the default setting",
                "X1": "E and mean-field at restart 50",
            }[arm]
            if arm == "X1" and result["X0"]["decision"] == "E and mean-field at the default setting":
                recommendation = result["X0"]["decision"]
        elif arm == "M1" and states["controls"] == "fails" and all(
            states[label] == "holds" for label in ("failures", "work", "accuracy")
        ):
            recommendation = "per-model option"
        else:
            recommendation = "negative result"
        result[arm] = {"verdicts": summaries, "decision": recommendation}
    return result


def summarize(plan, artifacts, a1_artifacts, a1, references, output, study_commit, plan_sha256):
    cells, seals = {}, {}
    for job in plan["jobs"]:
        key = job["id"]
        original = a1["cells"][key]
        directory = a1_artifacts / f"pc-m5-cell-{key}"
        verify_artifact(directory)
        original_sha = sha(directory / "SHA256SUMS")
        if original_sha != original["cell_manifest_sha256"]:
            raise ValueError(f"{key} realization 0 differs from the sealed A1 summary")
        expected = a1_hashes(job, original)
        repetitions, repeated_sha = verified_repetitions(job, artifacts, study_commit, expected)
        repetitions = {0: (list(source_runs(job, original).values()), directory)} | repetitions
        cells[key], ref_sha = repetition_results(job, original, directory, repetitions, references)
        seals[key] = {"a1": original_sha, "a2": repeated_sha, "reference": ref_sha}
    accuracy_only = {}
    for key, cell in a1["cells"].items():
        if cell["job"]["role"] != "accuracy":
            continue
        baseline, = (row for row in cell["runs"] if row["arm"] == "F1" and row["newton_tol"] == 1e-7)
        measured = {row["arm"]: row for row in cell["runs"] if row["newton_tol"] == 1e-7}
        accuracy_only[key] = {
            arm: accuracy_state(cell["accuracy"][arm], baseline["complete"] and measured[arm]["complete"])
            for arm in ARMS
        }
    controls = {arm: a1["decisions"][arm]["verdicts"]["controls"]["cells"] for arm in ("M1", "X0")}
    verdicts = decisions(cells, accuracy_only, controls)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "pc_m5_a2.json", {
        "plan_sha256": plan_sha256, "a1_plan_sha256": plan["a1_plan_sha256"], "study_commit": study_commit,
        "cells": cells, "seals": seals, "accuracy_only_realization_zero": accuracy_only, "decisions": verdicts,
    })
    body = ["# PC-M5 A2 results", "", table(("Arm", "Budget failures", "Work", "Accuracy", "Controls", "Decision"), (
        (arm, *(row["verdicts"][key]["result"] for key in ("failures", "work", "accuracy", "controls")),
         row["decision"])
        for arm, row in verdicts.items()
    )), "", "## M0 descriptive results", "",
        "The first failure time is the start time of the first cause-S attempt. The solve counts are exclusive.", "",
        table(("Cell", "Realization", "Attempts", "JVPs", "Floor", "Budget", "Other",
               "Primary only", "Auxiliary only", "Both", "First failure time"), (
            (key, row["realization"], row["attempts"], row["jvps"],
             *(row["solver_failures"].get(label, 0) for label in ("Floor", "Budget", "Other")),
             *(row["solve_failures"][role] for role in ("primary", "auxiliary", "both")), row["first_failure_time"])
            for key, runs in cells.items() for row in runs.get("M0", ())
        )), "", "## Confirmatory realizations", "",
        table(("Cell", "Arm", "Realization", "Complete", "Attempts", "JVPs", "Budget", "Budget verdict", "Work verdict",
               "Accuracy", "Valid points"), (
            (key, arm, row["realization"], row["complete"], row["attempts"], row["jvps"],
             row["solver_failures"].get("Budget", 0), row["failures"], row["work"],
             row.get("accuracy"), row.get("valid_points"))
            for key, runs in cells.items() for arm in ARMS for row in runs[arm]
        ))]
    (output / "PC_M5_A2_RESULTS.md").write_text("\n".join(body) + "\n")
    seal_artifact(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "run", "summarize"))
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("study_commit")
    parser.add_argument("--a1-summary", type=Path, default=A1_RESULTS)
    parser.add_argument("--job")
    parser.add_argument("--expected", type=Path)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--a1-artifacts", type=Path)
    parser.add_argument("--references", type=Path)
    args = parser.parse_args(argv)
    plan = read_json(args.plan)
    if plan["schema"] != "pc-m5-plan-a2" or not plan["fits_ceiling"] or plan["runner_hours"] > A2_CEILING_HOURS:
        parser.error("The frozen PC-M5 A2 plan exceeds its registered ceiling or has the wrong schema")
    jax.config.update("jax_enable_x64", True)
    if args.action == "run":
        job, = (job for job in plan["jobs"] if job["id"] == args.job)
        run_repetitions(job, args.output, args.study_commit, read_json(args.expected))
        return
    a1 = a1_summary(plan, args.a1_summary)
    if args.action == "check":
        matrix = []
        for job in plan["jobs"]:
            entry = lower_cell(job, a1_hashes(job, a1["cells"][job["id"]]))
            matrix.append(entry)
            print(f'{job["id"]}: all A2 hashes match A1', flush=True)
        write_json(args.output, {"include": matrix})
    else:
        references = {
            name: (Path(row["directory"]), row["commit"]) for name, row in read_json(args.references).items()
        }
        summarize(plan, args.artifacts, args.a1_artifacts, a1, references, args.output, args.study_commit, sha(args.plan))


if __name__ == "__main__":
    main()
