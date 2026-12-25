"""Run a pilot job under its deadlines and summarize the attempt records."""

import argparse
import gzip
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from benchmarks.pc_c1_stage1_plan import (
    CAPS,
    initial_step,
    nominal_step,
    read_json,
    run_horizon,
    write_json,
)

FLAGS = ("avx2", "avx512f", "avx512dq", "avx512vl", "fma")
FIDELITY_FIELDS = ("core_status", "accepted", "rejected", "final_time", "endpoint_sha256")
MAX_RUN_SECONDS = 300 * 60
NO_NEW_RUN_SECONDS = 280 * 60
COMPUTE_LIMIT_SECONDS = 320 * 60


def host_record():
    cpuinfo = Path("/proc/cpuinfo").read_text()
    fields = {}
    for line in cpuinfo.splitlines():
        key, _, value = line.partition(":")
        fields.setdefault(key.strip(), value.strip())
    flags = set(fields["flags"].split())
    return {
        "cpu_model": fields["model name"],
        "cpu_flags": {flag: flag in flags for flag in FLAGS},
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("jax", "jaxlib", "numpy", "scipy")},
    }


def run_provenance():
    return {
        "run_id": os.environ.get("GITHUB_RUN_ID"),
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }


def bind_count(proposal, arm):
    if proposal.get("attempted_next") is None:
        return 0
    if arm in ("H1", "M"):
        return int(proposal["hook"] < proposal["pre_hook"])
    if arm in CAPS:
        return int(proposal["clipped"] == CAPS[arm])
    return 0


def summarize_attempts(rows, arm, *, cap_sets_dt0=False):
    costs, outcomes, terminations = Counter(), Counter(), Counter()
    ratios, gaps = [], []
    last_cause, last_s = None, None
    h0, reached = None, 0.0
    t_bind = None
    for row in rows:
        h = row["h"]
        if h0 is None:
            h0 = h
        cause = row["cause"] or "A"
        if cause == "S" and last_cause in (None, "A"):
            if last_s is not None:
                gaps.append(outcomes["A"] - last_s[0])
                ratios.append(h / last_s[1])
            last_s = outcomes["A"], h
        last_cause = cause
        outcomes[cause] += 1
        if row["accepted"]:
            reached = row["t"] + h
        bound = bind_count(row["proposal"], arm)
        costs["bind_count"] += bound
        if bound and t_bind is None:
            t_bind = row["t"] + h if row["accepted"] else row["t"]
        for solve in (row["primary"], row["auxiliary"]):
            if solve is None:
                continue
            costs["jvps"] += solve["jvps"]
            costs["residual_evaluations"] += solve["residual_evaluations"] + solve["rhs_setup"]
            terminations[solve["termination_cause"]] += 1
    total_solves = sum(terminations.values())
    return {
        "attempts": sum(outcomes.values()), "accepted": outcomes["A"],
        "S": outcomes["S"], "E": outcomes["E"],
        "jvps": costs["jvps"], "residual_evaluations": costs["residual_evaluations"],
        "bind_count": None if arm == "E" else costs["bind_count"],
        "t_bind": 0.0 if (cap_sets_dt0 or arm == "E") and h0 is not None else t_bind,
        "bind_kind": "at_cap" if arm in CAPS else "strict_decrease" if arm in ("H1", "M") else None,
        "termination_cause_shares": {
            name: count / total_solves for name, count in sorted(terminations.items())
        },
        "gap_1_share": gaps.count(1) / len(gaps) if gaps else None,
        "median_anchor_ratio": statistics.median(ratios) if ratios else None,
        "s_episode_pairs": len(gaps),
        "attempted_dt0": h0, "final_time": reached,
    }


def seal_interrupted_stream(path):
    if not path.is_file():
        return
    output = path.with_suffix(path.suffix + ".gz")
    if output.is_file():
        return
    with path.open("rb") as source, gzip.GzipFile(output, "wb", mtime=0) as target:
        for line in source:
            if line.endswith(b"\n"):
                target.write(line)


def complete(record):
    return record.get("core_status") == 0 and record.get("final_time") == record["horizon"]


def fidelity_gate(baseline, fidelity):
    if not baseline or not fidelity or not complete(baseline) or not complete(fidelity):
        return {"outcome": "unassessed"}
    differences = {
        key: {"B": baseline.get(key), "fidelity": fidelity.get(key)}
        for key in FIDELITY_FIELDS if baseline.get(key) != fidelity.get(key)
    }
    return {"outcome": "fail" if differences else "pass", "differences": differences}


def collect_run(output, name, state, elapsed, host, dt0, expected, *, horizon, cap_sets_dt0=False):
    record = {
        "name": name, "state": state, "seconds": elapsed, "horizon": horizon,
        "core_status": None, "final_time": 0.0, **host,
    }
    if name == "fidelity":
        file = output / "fidelity.json"
        if file.is_file():
            record.update(read_json(file))
        record["complete"] = complete(record)
        return record
    program = output / "program.json"
    if program.is_file():
        record.update(read_json(program))
    else:
        record.update(
            lowered_sha256=None, requested_dt0=dt0, expected_lowered_sha256=expected
        )
    for filename in ("attempts.jsonl", "progress.jsonl"):
        seal_interrupted_stream(output / filename)
    attempts = output / "attempts.jsonl.gz"
    if attempts.is_file():
        with gzip.open(attempts, "rt", encoding="utf-8") as stream:
            record.update(summarize_attempts(map(json.loads, stream), name, cap_sets_dt0=cap_sets_dt0))
    else:
        record.update(summarize_attempts((), name, cap_sets_dt0=cap_sets_dt0))
    manifest = output / "snapshots.json"
    if manifest.is_file():
        snapshot_end = max(entry["time"] for entry in read_json(manifest).values())
        record["final_time"] = max(record["final_time"], snapshot_end)
    trajectory = output / "trajectory.json"
    if state == "finished":
        fields = read_json(trajectory)
        record.update({key: fields[key] for key in (*FIDELITY_FIELDS, "seconds")})
    record["simulated_time_per_second"] = (
        record["final_time"] / record["seconds"] if record["seconds"] else None
    )
    record["complete"] = complete(record)
    return record


def run_job(plan, job_id, output, job_start):
    job, = (job for job in plan["jobs"] if job["id"] == job_id)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "inputs.json", job)
    host = host_record()
    nominal = nominal_step(job["cell"])
    report = {
        "id": job_id, "cell": job["cell"], "replicate": job["replicate"],
        "order": job["order"], "host": host, "runs": {},
        **run_provenance(),
    }
    report["G-F"] = {"outcome": "unassessed"}
    report["G-E"] = {"outcome": "unassessed"}
    write_json(output / "job.json", report)
    stop = False
    for name in job["order"]:
        started = time.time()
        directory = output / name
        directory.mkdir()
        expected = plan["expected_B_sha256"].get(job["cell"]["key"]) if name == "B" else None
        if stop or started > job_start + NO_NEW_RUN_SECONDS:
            state, elapsed = "not_started", 0.0
        else:
            command = [
                sys.executable, "-u", "-m", "benchmarks.pc_c1_stage1_run",
                str(output / "inputs.json"), name, str(directory),
            ]
            if expected:
                command.extend(("--expected", expected))
            left = min(MAX_RUN_SECONDS, job_start + COMPUTE_LIMIT_SECONDS - started)
            try:
                result = subprocess.run(command, timeout=left, check=False)
                state = {0: "finished", 3: "program_mismatch"}.get(result.returncode, "worker_error")
            except subprocess.TimeoutExpired:
                state = "deadline"
            elapsed = time.time() - started
        report["runs"][name] = collect_run(
            directory, name, state, elapsed, host, initial_step(name, job["replicate"], nominal), expected,
            horizon=run_horizon(job["cell"], name), cap_sets_dt0=CAPS.get(name, nominal) < nominal,
        )
        if name == "B" and expected is not None:
            observed = report["runs"][name]["lowered_sha256"]
            report["G-E"] = {
                "outcome": "pass" if observed and observed == expected else "fail",
                "observed": observed, "expected": expected,
            }
            stop = report["G-E"]["outcome"] == "fail"
        if name == "fidelity":
            report["G-F"] = fidelity_gate(report["runs"].get("B"), report["runs"][name])
            stop |= report["G-F"]["outcome"] != "pass"
        stop |= state in ("program_mismatch", "worker_error")
        write_json(output / "job.json", report)
        print(f"{job_id} {name} {state} at t={report['runs'][name]['final_time']}", flush=True)
    return not stop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("job")
    parser.add_argument("output", type=Path)
    parser.add_argument("job_start", type=float)
    args = parser.parse_args()
    return 0 if run_job(read_json(args.plan), args.job, args.output, args.job_start) else 1


if __name__ == "__main__":
    raise SystemExit(main())
