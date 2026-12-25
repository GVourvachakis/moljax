"""S1-A1 point analysis, control endpoints and the Stage 0 pre-check."""

from collections import defaultdict
from pathlib import PurePosixPath
from statistics import median

import numpy as np

from benchmarks.pc_c1_alignment import compare
from benchmarks.pc_c1_problem import FIELDS
from benchmarks.pc_c1_reference import kernels, split
from benchmarks.pc_c1_stage1_analysis import accuracy_for_job, make_carry, snapshot_state, snapshots
from benchmarks.pc_c1_stage1_artifact import sha
from benchmarks.pc_c1_stage1_plan import read_json
from benchmarks.pc_c1_stage1_reference import STEPS, TARGETS, make_problem, march
from benchmarks.pc_c1_stage1_verdict import (
    accuracy_outcome,
    control_outcome,
    finite_values,
    point_test,
    pre_bind,
    ratio,
    reference_resolved,
)


def aligned(target, candidate):
    if target is None or candidate is None or any(
        not np.isfinite(value).all() for state in (target, candidate) for value in state.values()
    ):
        return dict.fromkeys(FIELDS)
    return {
        field: error if finite_values(error) else None
        for field, error in compare(target=target, candidate=candidate)["aligned"].items()
    }


def increments(states, finest=8):
    return {
        f"e{k}": aligned(states.get(f"L{k + 1}"), states.get(f"L{k}")) for k in range(4, finest)
    }


def field_increments(row, field):
    return {key: values[field] for key, values in row.items()}


def load_levels(directory):
    if directory is None:
        return {}
    metadata = read_json(directory / "reference.json")
    return {
        level: {
            t: {field: archive[f"{index}_{field}"] for field in FIELDS}
            for index, t in enumerate(metadata["targets"])
        }
        for level in metadata["levels"]
        for archive in (load_archive(directory / f"{level}.npz"),)
    }


def load_archive(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def march_targets(levels, advance, partial, queries):
    results = {}
    for target, times in sorted(queries.items()):
        states = {
            level: march(levels[level][target], target, times, STEPS[level], advance, partial)
            for level in levels if level != "L8g"
        }
        results[target] = {
            time: {level: values[time] for level, values in states.items()} for time in sorted(times)
        }
    return results


def point_analysis(job_artifacts, reference_job, reference_dir, *, descriptive=False):
    """March references to each snapshot time and judge replicate 0 only."""
    problem = make_problem(reference_job)
    advance, partial = kernels(*split(problem))
    levels = load_levels(reference_dir)
    finest = reference_job.get("finest_level", 8)
    available = {}
    queries = defaultdict(set)
    for job, directory in job_artifacts:
        for name in job["order"]:
            if name == "fidelity":
                continue
            files = snapshots(directory / name)
            available[job["id"], name] = files
            for target in TARGETS:
                if target in files:
                    queries[target].add(files[target]["time"])
    reference = march_targets(levels, advance, partial, queries)
    local_increments = {
        (target, t): increments(states, finest)
        for target, times in reference.items() for t, states in times.items()
    }
    run_errors, points, guard_points, verdicts = [], [], [], []
    for job, directory in job_artifacts:
        job_id = job["id"]
        judge = job["replicate"] == 0 and not descriptive
        guard = accuracy_for_job(job, directory, make_carry(partial)) if judge else ()
        guard_points.extend(point | {"job": job_id, "cell": job["cell"]["key"]} for point in guard)
        guard = {(row["arm"], row["target"], row["field"]): row for row in guard}
        errors = {}
        for name in job["order"]:
            if name == "fidelity":
                continue
            for target in TARGETS:
                item = available[job_id, name].get(target)
                if item is None:
                    continue
                actual = item["time"]
                error = aligned(reference[target][actual].get(f"L{finest}"), snapshot_state(item["path"]))
                data = {"time": actual, "E": error, "increments": local_increments[target, actual]}
                errors[name, target] = data
                run_errors.append(data | {"job": job_id, "run": name, "target": target})
        for name, run in job["runs"].items():
            if name in ("B", "B6", "B8", "fidelity"):
                continue
            selected = []
            for target in TARGETS:
                a = errors.get((name, target), {})
                b = errors.get(("B", target), {})
                for field in FIELDS:
                    point = point_test(
                        target, a.get("E", {}).get(field), b.get("E", {}).get(field),
                        field_increments(a.get("increments", {}), field),
                        field_increments(b.get("increments", {}), field), guard.get((name, target, field)),
                        finest=finest,
                    )
                    is_pre_bind = pre_bind(a.get("time"), run["t_bind"])
                    selected.append(point | {
                        "arm": name, "job": job_id, "cell": job["cell"]["key"], "field": field,
                        "replicate": job["replicate"],
                        "time_A": a.get("time"), "time_B": b.get("time"), "pre_bind": is_pre_bind,
                        "design_warning": is_pre_bind and point["passed"] is False,
                    })
            points.extend(selected)
            if not judge:
                continue
            endpoint = aligned(*(
                snapshot_state(item["path"]) if (item := available[job_id, arm].get(run["horizon"])) else None
                for arm in ("B", name)
            ))
            target_end = available[job_id, name].get(2.0)
            valid_ratios = [
                p["guard"]["e_A_over_e_B"] for p in selected
                if p["guard"] and p["guard"]["valid"] and p["guard"]["e_A_over_e_B"] is not None
            ]
            verdicts.append(accuracy_outcome(selected) | {
                "job": job_id, "cell": job["cell"]["key"], "arm": name, "t_bind": run["t_bind"],
                "median_valid_e_A_over_e_B": median(valid_ratios) if valid_ratios else None,
                "not_bound_in_accuracy_window": (
                    run["t_bind"] is None or (target_end is not None and run["t_bind"] > target_end["time"])
                ),
                "endpoint_distance": endpoint,
                "reference_limited": (
                    all(p["time_A"] is not None and p["time_B"] is not None for p in selected)
                    and any(p["test"] != "reference" for p in selected)
                ),
            })
    return {
        "points": points, "verdicts": verdicts, "run_errors": run_errors, "guard_points": guard_points,
        "reference_jobs": [reference_job["id"]], "reference_available": bool(levels),
        "levels": read_json(reference_dir / "reference.json") if reference_dir is not None else None,
    }


def control_analysis(job_artifacts, references):
    rows = []
    for job, directory in job_artifacts:
        cell = job["cell"]
        problem = cell["problem"]
        horizon = job["runs"]["B"]["horizon"]
        levels = load_levels(references.get(problem))
        endpoints = {label: times[horizon] for label, times in levels.items()}
        e2 = aligned(endpoints.get("L3"), endpoints.get("L2"))
        e3 = aligned(endpoints.get("L4"), endpoints.get("L3"))
        states = {}
        for name in job["order"]:
            item = snapshots(directory / name).get(horizon)
            states[name] = (
                snapshot_state(item["path"])
                if item and item["time"] == horizon and job["runs"][name]["complete"] else None
            )
        b = aligned(endpoints.get("L4"), states["B"])
        for name in job["order"][1:]:
            a = aligned(endpoints.get("L4"), states[name])
            fields = {
                f: {"e2": e2[f], "e3": e3[f], "E_B": b[f], "E_A": a[f]} for f in FIELDS
            }
            arm = job["runs"][name]
            baseline = job["runs"]["B"]
            if job["replicate"] == 0:
                decision = control_outcome(arm, baseline, fields)
            else:
                complete = arm["complete"] and baseline["complete"]
                decision = {"r": ratio(arm["jvps"], baseline["jvps"]) if complete else None,
                            "JVP_B": baseline["jvps"], "B_complete": baseline["complete"], "fields": fields}
            rows.append(decision | {
                "problem": problem, "method": cell["method"], "job": job["id"], "arm": name,
                "reference_ratios": {f: ratio(a[f], b[f]) for f in FIELDS},
                "replicate": job["replicate"],
                "endpoint_distance": aligned(states["B"], states[name]),
            })
    return {
        "rows": rows, "levels": {
            key: read_json(directory / "reference.json") if directory is not None else None
            for key, directory in references.items()
        },
    }


def stage0_available(root, manifest):
    missing = []
    seen = set()
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or path in seen:
            raise ValueError(f"Invalid Stage 0 manifest entry {name!r}")
        seen.add(path)
        location = root / path
        if not location.is_file():
            missing.append(name)
        elif not location.resolve().is_relative_to(root.resolve()) or sha(location) != digest:
            raise ValueError(f"Stage 0 checksum mismatch: {name}")
    return missing


def precheck(root, manifest, reference_jobs, reference_dirs):
    level_metadata = {
        job["id"]: read_json(directory / "reference.json") if directory is not None else None
        for job in reference_jobs for directory in (reference_dirs.get(job["id"]),)
    }
    missing = stage0_available(root, manifest)
    if missing:
        return {"status": "skipped", "reason": "No complete manifest-verified Stage 0 copy", "missing": missing,
                "levels": level_metadata}
    baselines = defaultdict(list)
    for directory in sorted((root / "50727216354").glob("pc-c1-b-*")):
        data = read_json(directory / "trajectory.json")
        cell = data["cell"]
        files = snapshots(directory)
        baselines[cell["size"], cell["seed"]].append((cell, {t: files[t] for t in TARGETS}))
    if sum(map(len, baselines.values())) != 24:
        raise ValueError("S1-A1 pre-check requires 24 Stage 0 wave-2 runs")
    rows = []
    for job in reference_jobs:
        directory = reference_dirs.get(job["id"])
        if directory is None:
            rows.append({"reference": job["id"], "status": "not reference-valid"})
            continue
        size, seed = job["size"], job["seed"]
        historical = root / "50797057691" / f"pc-c1-a5-ref-{size}-{seed}-L4"
        old_targets = read_json(historical / "ladder.json")["targets"]
        old_states = load_archive(historical / "states.npz")
        ladder_states = load_levels(directory)
        advance, partial = kernels(*split(make_problem(job)))
        runs = baselines[size, seed]
        queries = {t: {files[t]["time"] for _, files in runs} for t in TARGETS}
        reference = march_targets(ladder_states, advance, partial, queries)
        for t in TARGETS:
            grid_states = {level: values[t] for level, values in ladder_states.items()}
            grid = increments(grid_states)
            graded = aligned(grid_states["L8"], grid_states["L8g"])
            old_l4 = aligned(grid_states["L4"], {
                f: old_states[f"target_{old_targets.index(t)}_{f}"] for f in FIELDS
            })
            individual = []
            for cell, files in runs:
                time = files[t]["time"]
                snapshot_states = reference[t][time]
                individual.append((
                    cell, time, aligned(snapshot_states["L8"], snapshot_state(files[t]["path"])),
                    increments(snapshot_states)
                ))
            for f in FIELDS:
                errors = [error[f] for _, _, error, _ in individual if error[f] is not None]
                smallest = min(errors) if errors else None
                grid_e = field_increments(grid, f)
                rows.append({
                    "reference": job["id"], "size": size, "seed": seed, "target": t, "field": f,
                    "grid_increments": grid_e, "e6_over_e7": ratio(grid_e["e6"], grid_e["e7"]),
                    "graded_difference": graded[f], "old_L4_difference": old_l4[f],
                    "smallest_B_error": smallest,
                    "old_rule_holds": finite_values(grid_e["e7"], smallest) and grid_e["e7"] <= smallest / 10,
                    "per_point_count": sum(
                        reference_resolved(field_increments(own, f), error[f])
                        for _, _, error, own in individual
                    ),
                    "B_runs": [{
                        "cell": cell["key"], "rtol": cell["rtol"], "time": time,
                        "E_B": error[f], "own_increments": field_increments(own, f),
                    } for cell, time, error, own in individual],
                })
    return {"status": "complete", "rows": rows, "levels": level_metadata}
