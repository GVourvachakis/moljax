"""Verify pilot hand-offs, apply the accuracy guard, and render the Stage 1 report."""

import argparse
import hashlib
import math
import statistics
from collections import defaultdict
from pathlib import Path, PurePosixPath

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks.pc_c1_alignment import compare
from benchmarks.pc_c1_problem import FIELDS, Problem
from benchmarks.pc_c1_reference import kernels, relative_inf, split
from benchmarks.pc_c1_stage1_plan import full_projection, read_json, write_json

TARGETS = (0.25, 0.5, 1.0, 2.0)
MAX_CARRY_STEP = 3.125e-5


def make_carry(step):
    @jax.jit
    def advance(state, start, end, count):
        def substep(i, value):
            left = start + (end - start) * (i / count)
            right = jnp.where(i + 1 == count, end, start + (end - start) * ((i + 1) / count))
            return step(value, left, right - left)

        return jax.lax.fori_loop(0, count, substep, state)

    return advance


def carried(advance, state, start, end):
    if start == end:
        return state, dict.fromkeys(FIELDS, 0.0), 0
    count = math.ceil((end - start) / MAX_CARRY_STEP)
    coarse = advance(state, start, end, count)
    fine = advance(state, start, end, 2 * count)
    discrepancy = {name: relative_inf(coarse[name], fine[name]) for name in FIELDS}
    return fine, discrepancy, count


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_artifact(directory):
    manifest = directory / "SHA256SUMS"
    expected = {}
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ", 1)
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or name in expected:
            raise ValueError(f"{directory.name}: invalid checksum entry {name!r}")
        expected[name] = digest
    actual = {
        str(path.relative_to(directory))
        for path in directory.rglob("*") if path.is_file() and path != manifest
    }
    if expected.keys() != actual:
        raise ValueError(f"{directory.name}: files differ from SHA256SUMS")
    for name, digest in expected.items():
        path = directory / name
        if not path.resolve().is_relative_to(directory.resolve()) or sha(path) != digest:
            raise ValueError(f"{directory.name}: checksum mismatch for {name}")


def work_ratio(treatment, baseline):
    if treatment["complete"] and baseline["complete"] and baseline["jvps"] > 0:
        return treatment["jvps"] / baseline["jvps"]
    return None


def work_verdict(ratios):
    if not ratios or any(ratio is None for ratio in ratios):
        return "Unassessable"
    if all(ratio <= 0.85 for ratio in ratios):
        return "Saving"
    if all(ratio >= 1 / 0.85 for ratio in ratios):
        return "Cost"
    return "Within noise"


def point_valid(m, d_a, checks):
    return (
        m is not None and m > 0 and math.isfinite(m)
        and d_a is not None and math.isfinite(d_a)
        and all(check is not None and check <= 1e-3 * m for check in checks)
    )


def accuracy_verdict(points, has_comparator=True):
    if not has_comparator:
        return "NOT ASSESSED"
    if any(point["valid"] and point["d_A"] > 2 * point["m"] for point in points):
        return "FAIL"
    if len(points) == len(TARGETS) * len(FIELDS) and all(point["valid"] for point in points):
        return "PASS"
    return "INCONCLUSIVE"


def snapshots(directory):
    manifest = directory / "snapshots.json"
    if not manifest.is_file():
        return {}
    return {
        float(target): {"time": entry["time"], "path": directory / f"snapshot-{entry['index']}.npz"}
        for target, entry in read_json(manifest).items()
    }


def snapshot_state(path):
    with np.load(path, allow_pickle=False) as archive:
        return {field: archive[field] for field in FIELDS}


def finite(value):
    return value if value is not None and math.isfinite(value) else None


def distances(reference, candidate, states):
    if reference in states and candidate in states:
        aligned = compare(target=states[reference], candidate=states[candidate])["aligned"]
        return {field: finite(value) for field, value in aligned.items()}
    return dict.fromkeys(FIELDS)


def accuracy_for_job(job, directory, advance):
    comparator = next((name for name in ("B6", "B8") if name in job["order"]), None)
    if comparator is None:
        return []
    arms = [name for name in job["order"] if name not in ("B", "fidelity", comparator)]
    files = {name: snapshots(directory / name) for name in ("B", comparator, *arms)}
    points = []
    for target in TARGETS:
        group = {name: entries[target] for name, entries in files.items() if target in entries}
        common_time = max((entry["time"] for entry in group.values()), default=None)
        states, carries = {}, {}
        for name, entry in group.items():
            state = snapshot_state(entry["path"])
            fine, discrepancy, count = carried(advance, state, entry["time"], common_time)
            if all(np.isfinite(field).all() for field in fine.values()):
                states[name] = fine
            carries[name] = {
                "snapshot_time": entry["time"], "coarse_steps": count, "fine_steps": 2 * count,
                "self_check": {field: finite(discrepancy[field]) for field in FIELDS},
            }
        m = distances(comparator, "B", states)
        for arm in arms:
            d_a = distances("B", arm, states)
            e_a = distances(comparator, arm, states)
            relevant = ("B", comparator, arm)
            for field in FIELDS:
                checks = {
                    name: carries[name]["self_check"][field] if name in carries else None
                    for name in relevant
                }
                valid = point_valid(m[field], d_a[field], checks.values())
                points.append({
                    "arm": arm, "target": target, "field": field, "t_c": common_time,
                    "d_A": d_a[field], "m": m[field], "e_A": e_a[field],
                    "e_A_over_e_B": (
                        e_a[field] / m[field] if m[field] and e_a[field] is not None else None
                    ),
                    "valid": valid,
                    "carry": {
                        name: (carries[name] | {
                            "passed_for_field": (
                                checks[name] is not None and m[field] is not None
                                and checks[name] <= 1e-3 * m[field]
                            ),
                        }) if name in carries else None for name in relevant
                    },
                })
    return points


def accuracy_summary(jobs, artifacts):
    points, verdicts = [], []
    m_by_cell = defaultdict(dict)
    for job in jobs:
        cell = job["cell"]
        problem = Problem(cell["size"], cell["seed"])
        _, step = kernels(*split(problem))
        local = accuracy_for_job(job, artifacts / f"pc-c1-pilot-{job['id']}", make_carry(step))
        points.extend(point | {"job": job["id"], "cell": cell["key"]} for point in local)
        for point in local:
            key = cell["method"], cell["nk"], point["target"], point["field"]
            m_by_cell[key].setdefault(cell["rtol"], {})[job["id"]] = point["m"]
        for arm in (name for name in job["order"] if name not in ("B", "fidelity", "B6", "B8")):
            selected = [point for point in local if point["arm"] == arm]
            ratios = [p["e_A_over_e_B"] for p in selected if p["valid"] and p["e_A_over_e_B"] is not None]
            verdicts.append({
                "job": job["id"], "cell": cell["key"], "arm": arm,
                "verdict": accuracy_verdict(selected, any(name in job["order"] for name in ("B6", "B8"))),
                "median_valid_e_A_over_e_B": statistics.median(ratios) if ratios else None,
            })
    comparison = [
        {"method": method, "nk": nk, "target": target, "field": field,
         "rtol_1e-04": rows.get(1e-4, {}), "rtol_1e-06": rows.get(1e-6, {})}
        for (method, nk, target, field), rows in sorted(m_by_cell.items())
    ]
    return {"points": points, "verdicts": verdicts, "m_comparison": comparison}


def table(columns, rows):
    return "\n".join(
        ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
        + ["| " + " | ".join(display(value) for value in row) + " |" for row in rows]
    )


def display(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def render(pilot, accuracy):
    verdicts = {(row["job"], row["arm"]): row["verdict"] for row in accuracy["verdicts"]}
    lines = ["# PC-C1 Stage 1a pilot", "", "## Gates", ""]
    lines.append(table(
        ("Job", "CPU", "ISA class", "G-F", "G-E"),
        ((job["id"], job["host"]["cpu_model"],
          "AVX-512" if all(job["host"]["cpu_flags"][f] for f in ("avx512f", "avx512dq", "avx512vl"))
          else "Other", job["G-F"]["outcome"], job["G-E"]["outcome"]) for job in pilot["jobs"]),
    ))
    lines.extend(["", "## Runs", ""])
    lines.append(table(
        ("Job", "Run", "State", "Status", "Final time", "Seconds", "Attempts", "Accepted", "S", "E",
         "JVPs", "Bind count", "JVP/B", "Accuracy"),
        (
            (job["id"], name, run["state"], run["core_status"], run["final_time"], run["seconds"],
             run.get("attempts"), run.get("accepted"), run.get("S"), run.get("E"), run.get("jvps"),
             run.get("bind_count"), run.get("paired_JVP_ratio"), verdicts.get((job["id"], name)))
            for job in pilot["jobs"] for name in job["order"] for run in (job["runs"][name],)
        ),
    ))
    if pilot["all_gates_passed"]:
        lines.extend(["", "## Stage 1b projection", ""])
        projection = pilot["stage1b_projection"]
        if projection["assessable"]:
            lines.append(table(
                ("Trimmed", "Runner hours", "Jobs"),
                ((", ".join(row["trimmed"]) or "None", row["runner_hours"], row["jobs"])
                 for row in projection["scenarios"]),
            ))
            lines.extend(["", table(
                ("Job", "Order", "Projected minutes", "Single treatment over limit"),
                ((job["id"], ", ".join(job["order"]), job["projected_seconds"] / 60,
                  job["single_treatment_over_limit"]) for job in projection["jobs"]),
            )])
        else:
            lines.append(projection["reason"] + ".")
    else:
        lines.extend(["", "The pilot stopped at the gates. Accuracy and the full-matrix projection were withheld."])
    return "\n".join(lines) + "\n"


def load_pilot(plan, artifacts, output):
    jobs = []
    reference = {}
    for scheduled in plan["jobs"]:
        directory = artifacts / f"pc-c1-pilot-{scheduled['id']}"
        verify_artifact(directory)
        job = read_json(directory / "job.json")
        if job["id"] != scheduled["id"] or job["order"] != scheduled["order"]:
            raise ValueError(f"Job does not match the prelaunch plan: {scheduled['id']}")
        differences = {}
        for name, run in job["runs"].items():
            actual = run.get("lowered_sha256")
            if name in ("B", "fidelity") or actual is None:
                continue
            key = job["cell"]["key"], name
            expected = reference.setdefault(key, actual)
            if expected != actual:
                differences[name] = {"expected": expected, "observed": actual}
        job["G-E"]["other_program_differences"] = differences
        if differences:
            job["G-E"]["outcome"] = "fail"
        jobs.append(job)

        result = output / "manifests" / job["id"]
        result.mkdir(parents=True, exist_ok=True)
        for file in ("SHA256SUMS", "inputs.json", "job.json"):
            (result / file).write_bytes((directory / file).read_bytes())
        for name in job["order"]:
            path = directory / name / "snapshots.json"
            if path.is_file():
                (result / name).mkdir()
                (result / name / "snapshots.json").write_bytes(path.read_bytes())
    return jobs


def analyze(plan, artifacts, output):
    output.mkdir(parents=True, exist_ok=True)
    jobs = load_pilot(plan, artifacts, output)
    allowed = all(
        job["G-F"]["outcome"] == "pass" and job["G-E"]["outcome"] == "pass"
        and all(run["state"] not in ("worker_error", "program_mismatch") for run in job["runs"].values())
        for job in jobs
    )
    pilot = {"prelaunch": plan, "jobs": jobs, "all_gates_passed": allowed}
    accuracy = {"points": [], "verdicts": [], "m_comparison": [], "assessed": False}
    if allowed:
        for job in jobs:
            for name in (name for name in job["order"] if name not in ("B", "fidelity", "B6", "B8")):
                run = job["runs"][name]
                run["paired_JVP_ratio"] = work_ratio(run, job["runs"]["B"])
        accuracy = accuracy_summary(jobs, artifacts) | {"assessed": True}
        pilot["stage1b_projection"] = full_projection(jobs)
    write_json(output / "pilot.json", pilot)
    write_json(output / "accuracy.json", accuracy)
    (output / "STAGE1_TABLES.md").write_text(render(pilot, accuracy))
    return allowed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    analyze(read_json(args.plan), args.artifacts, args.output)


if __name__ == "__main__":
    main()
