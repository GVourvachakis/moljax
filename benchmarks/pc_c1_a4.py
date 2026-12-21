"""A4 Stage 0 trajectory reports and execution of one registered fidelity cell."""

import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path

import jax
import numpy as np

from benchmarks import pc_c1_observer as observer
from benchmarks.pc_c1_a3 import LoweringMismatch, SharedPort, compare_core, record_core, summarize
from benchmarks.pc_c1_hook_check import logged_inputs
from benchmarks.pc_c1_problem import Cell
from benchmarks.pc_c1_run import FROZEN, cpu_model, dump, read_rows, sha
from benchmarks.pc_c1_trajectory import compare_trajectories
from moljax.core import stepping as st

ENVIRONMENT_FIELDS = ("cpu_model", "python", "jax", "jaxlib", "numpy", "scipy")


def load(path):
    return json.loads(path.read_text())


def environment(metadata):
    values = metadata["environment"]
    return {key: values.get(key) for key in ENVIRONMENT_FIELDS}


def trajectory(left, right, left_endpoint, right_endpoint):
    return compare_trajectories(
        (observer.projection(row) for row in read_rows(left)),
        (observer.projection(row) for row in read_rows(right)),
        left_endpoint, right_endpoint,
    )


def original_harness(cell, tree, output):
    helper = Path(__file__).with_name("pc_c1_a3_original.py").resolve()
    subprocess.run(
        [sys.executable, "-u", str(helper), cell.legacy_id, str(output)], cwd=tree,
        env={**os.environ, "PYTHONPATH": str(tree)}, check=True,
    )
    return load(output / "trajectory.json")


def run_cell(cell, original, frozen, output):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    frozen_meta = load(frozen / "trajectory.json")
    frozen_stream = frozen / "attempts.jsonl.gz"
    frozen_hash = FROZEN[cell.method, cell.rtol]
    if sha(frozen_stream) != frozen_hash:
        raise ValueError(f"{cell.key}: frozen PC-M2 input checksum disagrees with the registry")
    bounds = cell.pid()
    report = {
        "cell": cell.key, "cpu_model": cpu_model(), "passed": False, "records": {}, "gates": {},
        "PIDParams": asdict(bounds) | {"order": st.compute_error_order(cell.method_enum)},
        "frozen_PC-M2": {"stream_sha256": frozen_hash, "endpoint_sha256": frozen_meta.get("endpoint_sha256"),
                         "environment": environment(frozen_meta)},
        "provenance": {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                       "workflow_run": os.environ.get("GITHUB_RUN_ID"),
                       "python": sys.version.split()[0],
                       "packages": {name: version(name) for name in ("jax", "jaxlib", "numpy", "scipy")}},
    }
    records, gates = report["records"], report["gates"]

    def save():
        dump(output / "fidelity_a4.json", report)

    save()
    records["core"] = record_core(cell, output / "core")
    save()

    ulp = float(np.nextafter(0.01, np.inf))
    steps = (0.01, ulp, float(np.nextafter(ulp, np.inf)))
    names = ("port-0", "port-1", "port-2")
    shared = SharedPort(steps)
    try:
        for name in names:
            records[name] = shared.record(cell, output / name)
            if name == "port-0":
                report["core_vs_port"] = compare_core(records["core"], records[name])
            save()
    except LoweringMismatch:
        gates["G4"] = {"passed": False, "lowered_sha256": shared.hashes}
        save()
        return False
    gates["G4"] = {"passed": shared.calls == 3 and len(set(shared.hashes)) == 1,
                   "lowered_sha256": shared.hashes, "python_float_dt0": list(steps),
                   "compiled_calls": shared.calls}
    save()
    if not gates["G4"]["passed"]:
        return False

    original_dir = output / "PC-M2"
    records["PC-M2"] = original_harness(cell, original, original_dir)
    report["run_3_environment"] = environment(records["PC-M2"])
    old_stream = original_dir / "attempts.jsonl.gz"
    old_endpoint = records["PC-M2"].get("endpoint_sha256")
    report["TC"] = {
        "run3_vs_frozen": trajectory(old_stream, frozen_stream, old_endpoint, frozen_meta.get("endpoint_sha256")),
        "run3_vs_run2": trajectory(old_stream, output / "port-0" / "attempts.jsonl.gz",
                                  old_endpoint, records["port-0"]["endpoint_sha256"]),
    }
    save()

    k1 = replace(cell, nk="K1")
    records["K1-core"] = record_core(k1, output / "K1-core")
    save()
    records["K1-port"] = SharedPort((0.01,)).record(k1, output / "K1-port")
    report["K1_core_vs_port"] = compare_core(records["K1-core"], records["K1-port"])
    save()

    if (cell.method, cell.rtol) == ("cn", 1e-4):
        subprocess.run(
            [sys.executable, "-u", "-m", "benchmarks.pc_c1_a4", "repeat", cell.method, str(cell.rtol),
             str(output / "repeat")],
            check=True,
        )
        records["repeat"] = load(output / "repeat" / "trajectory.json")
        a, b = records["port-0"]["stream_sha256"], records["repeat"]["stream_sha256"]
        gates["G2"] = {"passed": a == b, "port_sha256": a, "repeat_sha256": b}
    else:
        gates["G2"] = {"applicable": False}

    with np.load(output / "port-0" / "endpoint.npz", allow_pickle=False) as data:
        reference = dict(data)
    distinct, k0 = {}, {}
    spread = {}
    for name, record in records.items():
        digest = record["endpoint_sha256"]
        distinct.setdefault(digest, []).append(name)
        if name == "repeat" or name.startswith("K1-"):
            continue
        k0.setdefault(digest, []).append(name)
        spread[name] = summarize(output / name, reference, stream=name != "core")
    report["distinct_endpoints"] = distinct
    report["spread"] = spread
    report["spread_groups"] = {"within_one_executable": list(names), "all_distinct_K0_realizations": k0}
    report["passed"] = gates["G4"]["passed"] and gates["G2"].get("passed", True)
    save()
    return report["passed"]


def analyze(artifacts, output):
    report = {}
    for folder in sorted(artifacts.glob("pc-c1-a4-cell-*")):
        gate = load(folder / "fidelity_a4.json")
        for path in sorted(folder.glob("*/attempts.jsonl.gz")):
            if path.parent.name == "PC-M2":
                continue
            rows = list(read_rows(path))
            dt, *_ = logged_inputs(rows)
            differences = [{"attempt": row["id"], "field": "proposal.pre_hook",
                            "logged": row["proposal"]["pre_hook"], "reconstructed": float(rebuilt)}
                           for row, rebuilt in zip(rows, dt, strict=True)
                           if row["proposal"]["pre_hook"] != rebuilt]
            key = f"{gate['cell']}/{path.parent.name}"
            report[key] = {"attempts": len(rows), "exact_matches": len(rows) - len(differences),
                           "differences": differences}
    if len(report) != 17:
        raise ValueError(f"expected 17 port streams, found {len(report)}")
    output.mkdir(parents=True, exist_ok=True)
    dump(output / "pre_hook_comparison_a4.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    steps = parser.add_subparsers(dest="step", required=True)
    cell = steps.add_parser("cell")
    cell.add_argument("original", type=Path)
    cell.add_argument("frozen", type=Path)
    for command in (cell, steps.add_parser("repeat")):
        command.add_argument("method", choices=("cn", "bdf2"))
        command.add_argument("rtol", type=float, choices=(1e-4, 1e-6))
        command.add_argument("output", type=Path)
    analysis = steps.add_parser("analysis")
    analysis.add_argument("artifacts", type=Path)
    analysis.add_argument("output", type=Path)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    if args.step == "analysis":
        analyze(args.artifacts, args.output)
        return 0
    config = Cell(64, args.method, args.rtol)
    if args.step == "repeat":
        SharedPort((0.01,)).record(config, args.output)
        return 0
    return 0 if run_cell(config, args.original, args.frozen, args.output) else 1


if __name__ == "__main__":
    raise SystemExit(main())
