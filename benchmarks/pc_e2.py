"""Measure the defect on PC-E1's cases, keeping its reference and setup."""

import argparse
from collections import Counter
from functools import partial
from pathlib import Path
from unittest.mock import patch

import jax

from benchmarks import pc_c1_stage1_estimator as estimator
from benchmarks import pc_e1, pc_m5
from benchmarks.pc_c1_problem import Problem
from benchmarks.pc_c1_run import read_rows
from benchmarks.pc_c1_stage1_artifact import seal_artifact, sha, verify_artifact
from benchmarks.pc_c1_stage1_plan import read_json, write_json
from benchmarks.pc_c1_stage1_run import control_problem
from benchmarks.pc_e1_analysis import compare_curves, decide


def zero_diagnostics(rows):
    pending, output = [], []
    for row in rows:
        accepted = row["accepted"]
        estimate = row["estimate"]
        factor = row["proposal"]["controller"] / row["h"]
        if accepted:
            for zero in pending:
                zero.update(next_attempt=row["id"], next_d=estimate["ratio_d"], next_factor=factor)
            pending.clear()
        if estimate["zero_estimate"]:
            zero = dict(attempt=row["id"], time=row["t"], accepted=accepted,
                        d=estimate["ratio_d"], factor=factor,
                        next_attempt=None, next_d=None, next_factor=None)
            output.append(zero)
            pending.append(zero)
    return output


def cell(plan_path, job_id, study, work, output):
    plan = read_json(plan_path)
    job, = (job for job in plan["jobs"] if job["id"] == job_id)
    main = job["problem"] == "schnakenberg"
    problem = Problem(job["size"], job["seed"]) if main else control_problem(job["problem"], job["size"])
    operators, reaction = pc_e1.split(problem)
    gate = pc_e1.rhs_identity(problem, job["seed"] if main else 20260821, operators, reaction)
    if not gate["passed"]:
        raise ValueError(f"{job_id}: RHS identity check failed: {gate}")
    targets = pc_e1.target_times(job["horizon"])
    results, host = [], []
    for spec in job["runs"]:
        print(f"{job_id}: {spec['id']}", flush=True)
        directory = work / spec["id"]
        original = spec | {"arm": "X1" if main else "E"}
        if spec["arm"] == "D":
            build = partial(estimator.build_driver, use_defect=True)
            with patch.object(estimator, "build_driver", build), patch.object(pc_m5, "estimator_driver", build):
                row, available = pc_e1.trajectory(job, original, directory, problem, targets)
            zeros = zero_diagnostics(read_rows(directory / "attempts.jsonl.gz"))
            results.append((spec | row | {"zeros": zeros}, available))
        else:
            row, _ = pc_e1.trajectory(job, original, directory, problem, targets)
            host.append(spec | row)
        jax.clear_caches()
    times = sorted({item["time"] for _, available in results for item in available.values()})
    print(f"{job_id}: two reference levels at {len(times)} times", flush=True)
    reference, check = pc_e1.reference_levels(problem, main, times, operators, reaction)
    checks = {time: pc_e1.point_error(reference[time], check[time]) for time in times}
    runs = [row | pc_e1.measure_errors(targets, available, reference, checks, row["complete"])
            for row, available in results]
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "cell.json", {"job": job, "study_commit": study, "plan_sha256": sha(plan_path),
                                     "rhs_identity": gate, "runs": runs, "host": host})
    seal_artifact(output)


def render(result):
    verdict = result["verdict"]
    lines = ["# PC-E2 defect-control results", "", f"**Outcome:** {verdict['outcome']}.", "",
             f"- Main assessed: {verdict['main_assessed']} of 24.",
             f"- Control assessed: {verdict['control_assessed']}.",
             f"- D runs incomplete: {verdict['incomplete']}.",
             f"- Work-limit failures: {verdict['failures']}.", "",
             "| Job | Method | rtol | ρ against present estimate | Reason | D/E ε | D/E JVPs | Δ attempts / accepted | Δ rejections by cause |",
             "| --- | --- | --- | ---: | --- | ---: | ---: | --- | --- |"]
    index = {(r["job"], r["method"], r["rtol"]): r for r in result["cases"]}
    for row in result["equal"]:
        case = index.get((row["job"], row["method"], row["rtol"]), {})
        fmt = lambda x: "—" if x is None else f"{x:.8g}"  # noqa: E731
        lines.append(f"| {row['job']} | {row['method']} | {row['rtol']} | {fmt(case.get('rho'))} | "
                     f"{case.get('reason') or '—'} | {fmt(row['error_d_e'])} | {fmt(row['jvp_d_e'])} | "
                     f"{row['attempt_difference']} / {row['accepted_difference']} | {row['rejections']} |")
    lines += ["", "## D against the present estimate at equal tolerance", "",
              "| rtol | Cases | Min D/A ε | Max D/A ε |", "| --- | ---: | ---: | ---: |"]
    for tolerance, values in sorted(result["present_error_ratios"].items(), reverse=True):
        lines.append(f"| {tolerance} | {len(values)} | {min(values):.8g} | {max(values):.8g} |")
    lines += ["", "## Host checks", ""]
    lines += [f"- {row['job']}: {row['counts']}; lowered hash equal: {row['same_program']}."
              for row in result["host"]]
    return "\n".join(lines) + "\n"


def summary(plan_path, sources, cells, study, output):
    plan = read_json(plan_path)
    if sha(sources) != plan["pc_e1_sha256"]:
        raise ValueError("PC-E1 source digest mismatch")
    old = read_json(sources)
    payload = {}
    for folder in sorted(cells.iterdir()):
        verify_artifact(folder)
        row = read_json(folder / "cell.json")
        job_id = row["job"]["id"]
        if row["study_commit"] != study or row["plan_sha256"] != sha(plan_path):
            raise ValueError(f"{job_id}: wrong study or plan")
        if job_id in payload and row != payload[job_id]:
            raise ValueError(f"{job_id}: conflicting cells")
        payload[job_id] = row
    if set(payload) != {job["id"] for job in plan["jobs"]}:
        raise ValueError("Cell roster mismatch")
    cases, equal, hosts, incomplete = [], [], [], []
    present = {}
    for job in plan["jobs"]:
        identifier = job["id"]
        cell_row = payload[identifier]
        if cell_row["job"] != job:
            raise ValueError(f"{identifier}: wrong cell settings")
        if {r["id"] for r in (*cell_row["runs"], *cell_row["host"])} != {r["id"] for r in job["runs"]}:
            raise ValueError(f"{identifier}: wrong run roster")
        published = [r for r in old["cells"][identifier]["runs"] if r["realization"] == 0]
        arms = ("M1", "X1") if job["problem"] == "schnakenberg" else ("B", "E")
        baseline = [r for r in published if r["arm"] == arms[0]]
        predictor = {(r["method"], r["rtol"]): r for r in published if r["arm"] == arms[1]}
        matching = {(r["method"], r["rtol"]): r for r in baseline}
        got, _ = compare_curves(job | {"baseline_arm": arms[0], "estimator_arm": "D"},
                                baseline + cell_row["runs"])
        cases += got
        for row in cell_row["host"]:
            before = predictor[row["method"], row["rtol"]]
            keys = ("attempts", "accepted", "jvps")
            hosts.append({"job": identifier, "counts": {k: [before[k], row[k]] for k in keys},
                          "same_program": before["lowered_sha256"] == row["lowered_sha256"]})
        for row in cell_row["runs"]:
            key = row["method"], row["rtol"]
            before = predictor[key]
            if not row["complete"]:
                incomplete.append(f"{identifier}/{row['id']}")
            pair = dict(job=identifier, method=row["method"], rtol=row["rtol"],
                        error_d_e=(row["epsilon"] / before["epsilon"] if row["epsilon"] is not None
                                   and before["epsilon"] else None),
                        jvp_d_e=row["jvps"] / before["jvps"],
                        attempt_difference=row["attempts"] - before["attempts"],
                        accepted_difference=row["accepted"] - before["accepted"])
            causes = Counter(row["rejections_by_cause"])
            causes.subtract(before["rejections_by_cause"])
            pair["rejections"] = dict(sorted(causes.items()))
            equal.append(pair)
            old_run = matching.get(key)
            if old_run and row["epsilon"] is not None and old_run["epsilon"]:
                present.setdefault(row["rtol"], []).append(row["epsilon"] / old_run["epsilon"])
    verdict = decide(cases, ("gray-scott", "hopf", "turing"))
    verdict["incomplete"] = incomplete
    if incomplete:
        verdict["outcome"] = "negative"
    result = dict(study_commit=study, plan_sha256=sha(plan_path), pc_e1_sha256=sha(sources),
                  cells=payload, host=hosts, cases=cases, equal=equal, verdict=verdict,
                  present_error_ratios=present)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "pc_e2.json", result)
    (output / "PC_E2_RESULTS.md").write_text(render(result))
    seal_artifact(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("cell")
    for name in ("plan", "job", "study", "work", "output"):
        run.add_argument(name, type=Path if name in ("plan", "work", "output") else str)
    combine = sub.add_parser("summary")
    for name in ("plan", "sources", "cells", "study", "output"):
        combine.add_argument(name, type=str if name == "study" else Path)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    if args.action == "cell":
        cell(args.plan, args.job, args.study, args.work, args.output)
    else:
        summary(args.plan, args.sources, args.cells, args.study, args.output)


if __name__ == "__main__":
    main()
