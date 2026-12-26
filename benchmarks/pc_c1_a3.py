"""Run one A3 Stage 0 fidelity cell, or analyze its recorded proposals."""

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import jax
import numpy as np

from benchmarks import pc_c1_observer as observer
from benchmarks.pc_c1_fidelity import lower_python_steps, rounding_level
from benchmarks.pc_c1_hook_check import logged_inputs, offline
from benchmarks.pc_c1_problem import Cell
from benchmarks.pc_c1_reference import relative_inf
from benchmarks.pc_c1_run import (
    FROZEN,
    ORIGINAL,
    cpu_model,
    different_field,
    dump,
    read_rows,
    run_baseline,
    run_core,
    sha,
)
from moljax.core import stepping as st
from moljax.core.fft_solvers import extract_interior

FIELDS = ("core_status", "accepted", "rejected", "final_time", "endpoint_sha256")
OLD_CORE_PINS = {
    "newton_krylov": "938e230f5d3561ef4229be4d458dc8c98bf4b7e961c673c02f8cf6b449b246dc",
    "stepping": "860a9084b5d8f36d5b515e14ee52a44123eabd092f98217cd06672e409de7546",
}


class LoweringMismatch(Exception):
    pass


class SharedPort:
    """Hold one executable while routing its host callbacks to the current observer."""

    def __init__(self, steps):
        self.steps = steps
        self.build_driver = observer.build_driver
        self.driver = None
        self.executable = None
        self.hashes = []
        self.calls = 0

    def scalar(self, *args):
        return self.current.scalar(*args)

    def store(self, *args):
        return self.current.store(*args)

    def snapshot(self, *args):
        return self.current.snapshot(*args)

    def build(self, model, method, max_steps, save_every, pid, preconditioner, params, watch, **kwargs):
        self.current = watch
        if hasattr(self, "targets") and hasattr(watch, "targets"):
            watch.targets = self.targets
        self.grid = model.grid
        if self.driver is None:
            self.driver = self.build_driver(
                model, method, max_steps, save_every, pid, preconditioner, params, self, **kwargs,
            )
        return self.run

    def run(self, y0, t0, end, _dt0):
        if self.executable is None:
            lowering, self.hashes = lower_python_steps(self.driver, y0, t0, end, self.steps)
            if len(set(self.hashes)) != 1:
                raise LoweringMismatch("the initial steps did not lower to the same executable")
            self.executable = lowering.compile()
        dt0 = self.steps[self.calls]
        self.result = self.executable(y0, t0, end, dt0)
        self.calls += 1
        return self.result

    def record(self, cell, output):
        with patch.object(observer, "build_driver", self.build):
            result = run_baseline(cell, output)
        endpoint(output, self.result.y_final, self.grid)
        initial = next(read_rows(output / "attempts.jsonl.gz"))["h"]
        result["requested_dt0"] = self.steps[self.calls - 1]
        result["attempted_dt0"] = initial
        if initial != result["requested_dt0"]:
            raise ValueError(f"{cell.key}: first attempted step differs from the requested dt0")
        dump(output / "trajectory.json", result)
        return result


def endpoint(output, state, grid):
    np.savez(output / "endpoint.npz", **{
        field: np.asarray(extract_interior(value, grid)) for field, value in state.items()
    })


def record_core(cell, output):
    output.mkdir(parents=True, exist_ok=True)
    adaptive_integrate = st.adaptive_integrate
    captured = {}

    def record(model, *args, **kwargs):
        result = adaptive_integrate(model, *args, **kwargs)
        captured.update(result=result, grid=model.grid)
        return result

    start = perf_counter()
    with patch.object(st, "adaptive_integrate", record):
        metadata = run_core(cell)
    metadata["seconds"] = perf_counter() - start
    endpoint(output, captured["result"].y_final, captured["grid"])
    dump(output / "result.json", metadata)
    return metadata


def old_port(cell, output):
    if subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() != ORIGINAL:
        raise ValueError("run 4 needs a PC-M2 worktree")
    observer.CORE_SHA256 = {
        module: OLD_CORE_PINS[module.__name__.rsplit(".", 1)[-1]] for module in observer.CORE_SHA256
    }
    observer.check_core()
    build = observer.build_driver
    captured = {}

    def record(model, *args, **kwargs):
        driver = build(model, *args, **kwargs)

        def wrapped(*arguments):
            result = driver(*arguments)
            captured.update(result=result, grid=model.grid)
            return result
        return wrapped

    with patch.object(observer, "build_driver", record):
        run_baseline(cell, output)
    endpoint(output, captured["result"].y_final, captured["grid"])


def compare_streams(left, right):
    return rounding_level(
        (observer.projection(row) for row in read_rows(left)),
        (observer.projection(row) for row in read_rows(right)),
    )


def compare_core(core, port):
    fields = {key: port[key] for key in FIELDS}
    first = different_field({key: core[key] for key in FIELDS}, fields)
    return {"core": {key: core[key] for key in FIELDS}, "port": fields,
            "bitwise_equal": first is None, "first_difference": first}


def summarize(path, reference, stream=True):
    with np.load(path / "endpoint.npz", allow_pickle=False) as data:
        summary = {"endpoint_relative_inf": {name: relative_inf(data[name], reference[name])
                                             for name in reference}}
    if not stream:
        return summary
    rows = list(read_rows(path / "attempts.jsonl.gz"))
    labels = [r["cause"] or "A" for r in rows]
    source = offline()
    causes = Counter(source.s_cause(r["primary"], r["auxiliary"]) for r in rows if r["cause"] == "S")
    pairs = source.episode_pairs(labels, np.asarray([float(r["h"]) for r in rows]))
    count_s = labels.count("S")
    return summary | {
        "attempts": len(rows), "accepted": labels.count("A"), "S": count_s, "E": labels.count("E"),
        "jvps": sum(r[role]["jvps"] for r in rows for role in ("primary", "auxiliary")),
        "S_causes": {key: {"count": causes[key], "share": causes[key] / count_s if count_s else None}
                     for key in ("S_aux", "S_pri", "S_both")},
        "S_episode_pairs": len(pairs),
        "gap_one_share": sum(gap == 1 for gap, _, _ in pairs) / len(pairs) if pairs else None,
        "anchor_ratio_median": float(np.median([ratio for _, ratio, _ in pairs])) if pairs else None,
    }


def invoke(tree, *arguments):
    subprocess.run(
        [sys.executable, "-u", str(Path(__file__).resolve()), *map(str, arguments)], cwd=tree,
        env={**os.environ, "PYTHONPATH": str(tree)}, check=True,
    )


def run_cell(cell, original, old_worktree, frozen, output):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    expected = FROZEN[cell.method, cell.rtol]
    if sha(frozen) != expected:
        raise ValueError("the input PC-M2 stream does not match the frozen SHA-256")
    initial = float(np.nextafter(0.01, np.inf))
    steps = (0.01, initial, float(np.nextafter(initial, np.inf)))
    names = ("port-0", "port-1", "port-2")
    records, gates = {}, {}
    report = {
        "cell": cell.key, "cpu_model": cpu_model(), "passed": False, "records": records, "gates": gates,
        "provenance": {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                       "workflow_run": os.environ.get("GITHUB_RUN_ID"),
                       "python": sys.version.split()[0],
                       "packages": {name: version(name) for name in ("jax", "jaxlib", "numpy", "scipy")}},
    }

    def save():
        dump(output / "fidelity.json", report)

    save()
    records["core"] = record_core(cell, output / "core")
    save()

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
    helper = Path(__file__).with_name("pc_c1_a3_original.py").resolve()
    subprocess.run(
        [sys.executable, "-u", str(helper), cell.legacy_id, str(original_dir)], cwd=original,
        env={**os.environ, "PYTHONPATH": str(original)}, check=True,
    )
    records["PC-M2"] = json.loads((original_dir / "trajectory.json").read_text())
    actual = sha(original_dir / "attempts.jsonl.gz")
    comparison = ({"outcome": "identical", "k_star": None, "differences": []} if actual == expected
                  else compare_streams(frozen, original_dir / "attempts.jsonl.gz"))
    gates["G1"] = {"passed": actual == expected or comparison["outcome"] == "rounding realization",
                   "frozen_sha256": expected, "stream_sha256": actual, "RL": comparison,
                   "cross_host_realization": comparison["outcome"] == "rounding realization"}
    save()
    if not gates["G1"]["passed"]:
        return False

    old_dir = output / "old-port"
    invoke(old_worktree, "old-port", cell.method, cell.rtol, old_dir)
    records["old-port"] = json.loads((old_dir / "trajectory.json").read_text())
    g3 = compare_streams(original_dir / "attempts.jsonl.gz", old_dir / "attempts.jsonl.gz")
    gates["G3"] = {"passed": g3["outcome"] != "STOP", "RL": g3}
    cross = compare_streams(old_dir / "attempts.jsonl.gz", output / "port-0" / "attempts.jsonl.gz")
    report["old_port_vs_port"] = {key: cross[key] for key in ("k_star", "differences")}
    save()
    if not gates["G3"]["passed"]:
        return False

    if (cell.method, cell.rtol) == ("cn", 1e-4):
        invoke(Path.cwd(), "repeat", cell.method, cell.rtol, output / "repeat")
        records["repeat"] = json.loads((output / "repeat" / "trajectory.json").read_text())
        primary_sha = records["port-0"]["stream_sha256"]
        repeat_sha = records["repeat"]["stream_sha256"]
        gates["G2"] = {"passed": primary_sha == repeat_sha,
                       "port_sha256": primary_sha, "repeat_sha256": repeat_sha}
        save()
        if not gates["G2"]["passed"]:
            return False
    else:
        gates["G2"] = {"applicable": False}

    with np.load(output / "port-0" / "endpoint.npz", allow_pickle=False) as data:
        reference = dict(data)
    groups = {}
    spread = {}
    for name in ("core", *names, "PC-M2", "old-port"):
        groups.setdefault(records[name]["endpoint_sha256"], []).append(name)
        spread[name] = summarize(output / name, reference, stream=name != "core")
    report["distinct_endpoints"] = groups
    report["spread"] = spread
    report["spread_groups"] = {"within_one_executable": list(names),
                                "all_distinct_realizations": groups}
    report["passed"] = True
    save()
    return True


def analyze(artifacts, output):
    report = {}
    for folder in sorted(artifacts.glob("pc-c1-a3-cell-*")):
        gate = json.loads((folder / "fidelity.json").read_text())
        if not gate["passed"]:
            raise ValueError(f"{gate['cell']}: realization gates failed")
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
    dump(output / "pre_hook_comparison.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    steps = parser.add_subparsers(dest="step", required=True)
    cell = steps.add_parser("cell")
    cell.add_argument("original", type=Path)
    cell.add_argument("old_worktree", type=Path)
    cell.add_argument("frozen", type=Path)
    for command in (cell, steps.add_parser("old-port"), steps.add_parser("repeat")):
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
    if args.step == "old-port":
        old_port(config, args.output)
        return 0
    if args.step == "repeat":
        return 0 if SharedPort((0.01,)).record(config, args.output)["complete"] else 1
    return 0 if run_cell(config, args.original, args.old_worktree, args.frozen, args.output) else 1


if __name__ == "__main__":
    raise SystemExit(main())
