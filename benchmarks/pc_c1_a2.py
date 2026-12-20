"""Run the registered A2 diagnostics without modifying the Stage 0 harness."""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from benchmarks import pc_c1_a1 as a1

AMENDMENT_SHA256 = "68739494d7c9ea612925086f049e8638390c6ed3c2121ecc2da55f9ccd598c7e"
EXPECTED_ERROR = "2640ad32698ef9f2e6f1fcf8223fa4cea32431896b83bc3b540b305d48a21dc3"
EXPECTED_PRIMARY = "4366ee1ec3404ce0d0c152fda2db3e8a303e808137fa61e92fb26ebc791acd8c"
REFERENCE_V0 = {
    "core_status": 0, "accepted": 6293, "rejected": 6171, "final_time": 100.0,
    "endpoint_sha256": "583fa5f10d3ddc001d7fd9ff1d2972daf51dd409ebc86ecd76117b55f3703197",
}
FIELDS = tuple(REFERENCE_V0)


def load(path):
    return json.loads(path.read_text())


def record_d1(output):
    import jax
    import jax.numpy as jnp
    import numpy as np

    from benchmarks import pc_c1_observer as observer
    from benchmarks.pc_c1_problem import Cell
    from moljax.core import Grid2D, state
    from moljax.core import stepping as st

    jax.config.update("jax_enable_x64", True)
    cell = Cell(64, "cn", 1e-4)
    pid = cell.pid()
    grid = Grid2D.uniform(64, 64, 0.0, 1.0, 0.0, 1.0)
    saved_inputs = {}

    def capture(error, primary):
        for label, fields in (("error", error), ("primary", primary)):
            saved_inputs[label] = {name: np.array(value, copy=True) for name, value in fields.items()}

    anchor = "            err_ratio = scaled_error_norm(err, y_new, model.grid, pid_params.atol, pid_params.rtol)\n"
    tap = (
        "            lax.cond(state.n_accepted + state.n_rejected == 2,\n"
        "                     lambda: jax.debug.callback(capture_d1, err, y_new, ordered=True),\n"
        "                     lambda: None)\n"
    )
    main_clone = observer.clone

    def capture_clone(function, replacements=(), **bindings):
        if function is st._build_adaptive_driver:
            replacements = [*replacements, (anchor, anchor + tap)]
            bindings["capture_d1"] = capture
        return main_clone(function, replacements, **bindings)

    # The tap is confined to the scratch D1 process and sees the actual norm input.
    observer.clone = capture_clone
    a1.END = 2
    prefix = output / "d1-capture.json"
    a1.execute_prefix("port", prefix)
    if sorted(saved_inputs) != ["error", "primary"]:
        raise RuntimeError("D1 did not capture both states at attempt 2")
    np.savez(
        output / "d1-inputs.npz",
        **{f"{label}_{name}": field for label, fields in saved_inputs.items() for name, field in fields.items()},
    )
    error, primary = [jax.tree.map(jnp.asarray, saved_inputs[name]) for name in ("error", "primary")]

    def norm(e, y):
        return state.scaled_error_norm(e, y, grid, pid.atol, pid.rtol)

    @jax.jit
    def in_loop(e, y, count):
        def step(carry):
            i, current_error, _ = carry
            return i + 1, y, norm(current_error, y)

        return jax.lax.while_loop(
            lambda carry: carry[0] < count, step, (jnp.int32(0), e, jnp.float64(0)),
        )

    @jax.jit
    def in_loop_with_output(e, y, count, independent):
        def step(carry):
            i, current_error, _, extra = carry
            return i + 1, y, norm(current_error, y), extra + i + 2.0

        return jax.lax.while_loop(
            lambda carry: carry[0] < count, step, (jnp.int32(0), e, jnp.float64(0), independent),
        )

    # The loop-carried error changes only after the norm is evaluated. A runtime
    # iteration bound prevents replacing the loop with one statically inlined call.
    eager = float(norm(error, primary))
    jitted = float(jax.jit(norm)(error, primary))
    count = jnp.int32(1)
    first = jax.block_until_ready(in_loop(error, primary, count))
    second = jax.block_until_ready(in_loop_with_output(error, primary, count, jnp.float64(3)))
    if int(first[0]) != 1 or int(second[0]) != 1 or float(second[3]) != 5.0:
        raise RuntimeError("D1 while-loop contexts did not execute exactly once")
    values = {
        "eager": eager,
        "jit": jitted,
        "jit_while_once": float(first[2]),
        "jit_while_once_with_output": float(second[2]),
    }
    error_hash = observer.digest(saved_inputs["error"])
    primary_hash = observer.digest(saved_inputs["primary"])
    captured = load(prefix)
    a1.write(output / "d1.json", {
        "attempt": 2, "grid": asdict(grid), "atol": pid.atol, "rtol": pid.rtol,
        "error_sha256": error_hash, "primary_sha256": primary_hash,
        "error_matches_A1": error_hash == EXPECTED_ERROR,
        "primary_matches_A1": primary_hash == EXPECTED_PRIMARY,
        "error_matches_capture_solutions": error_hash == captured["hashes"]["2"]["error_estimate"],
        "capture_error_ratio": captured["rows"][2]["error_ratio"],
        "V0_error_ratio": 70.35439848715527, "V1_error_ratio": 70.35439848715525,
        "values": values, "values_17_digits": {key: format(value, ".17g") for key, value in values.items()},
        "distinct_values": len(set(values.values())), "unrelated_while_output": float(second[3]),
    })


def record_d2(kind, output):
    import jax

    from benchmarks import pc_c1_observer as observer
    from benchmarks.pc_c1_problem import Cell
    from benchmarks.pc_c1_run import run_baseline, run_core

    jax.config.update("jax_enable_x64", True)
    # Pin relaxation applies only to the D1/D2 scratch worktree processes.
    observer.CORE_SHA256 = {module: a1.checksum(Path(module.__file__)) for module in observer.CORE_SHA256}
    output.mkdir(parents=True, exist_ok=True)
    cell = Cell(64, "cn", 1e-4)
    start = perf_counter()
    if kind == "core":
        result = run_core(cell)
        result["seconds"] = perf_counter() - start
    else:
        record = run_baseline(cell, output)
        result = {key: record[key] for key in (*FIELDS, "seconds", "stream_sha256")}
    result["kind"] = kind
    a1.write(output / "result.json", result)


def first_attempt(old, new):
    with gzip.open(old, "rt") as left, gzip.open(new, "rt") as right:
        for index, (a, b) in enumerate(itertools.zip_longest(left, right)):
            left_row = json.loads(a) if a is not None else None
            right_row = json.loads(b) if b is not None else None
            difference = a1.first_difference(left_row, right_row)
            if difference is not None:
                return {"attempt": index, **difference}
    return None


def targeted_facts(index, mode, output):
    a1.END = index
    a1.execute_prefix(mode, output)
    data = load(output)
    a1.write(output, {
        "attempt": index, "row": data["rows"][-1], "hashes": data["hashes"][str(index)],
        "zeros": data["zero_counts"][-1], "initial_dt": data["initial_dt"],
        "dt_min_predicates": data["dt_min_predicates"], "cast_dtypes": data["cast_dtypes"],
        "pivot_cycles_through_attempt": data["pivot_cycles"],
        "zero_pivots_through_attempt": data["zero_pivots"],
    })


def diagnostic(output, scratch):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    scratch = scratch.resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    repo = Path.cwd()
    amendment = scratch / "AMENDMENT_A2.md"
    amendment.write_bytes(subprocess.check_output(
        ["git", "show", "2ce9455229359e687689c9b71b779962b81b17e0:benchmarks/results/pc_c1/stage0/AMENDMENT_A2.md"]
    ))
    if a1.checksum(amendment) != AMENDMENT_SHA256:
        raise ValueError("A2 registration checksum differs")

    cpu = next(line.split(":", 1)[1].strip()
               for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name"))
    report = {
        "provenance": {
            "commit": a1.git("rev-parse", "HEAD").strip(), "amendment_sha256": AMENDMENT_SHA256,
            "runner_cpu_model": cpu, "workflow_run": os.environ.get("GITHUB_RUN_ID"),
            "python": platform.python_version(),
            "packages": {name: version(name) for name in ("jax", "jaxlib", "numpy", "scipy")},
        },
        "D1": None, "D2": {}, "decision": "incomplete", "continue": False,
    }
    destination = output / "driver_fidelity.json"
    a1.write(destination, report)

    def checkout(name, base):
        tree = scratch / name
        subprocess.run(["git", "worktree", "add", "--detach", str(tree), base], check=True)
        for path in (repo / "benchmarks").glob("pc_c1_*.py"):
            shutil.copyfile(path, tree / "benchmarks" / path.name)
        return tree

    def call(tree, *arguments):
        child_env = {**os.environ, "PYTHONPATH": str(tree)}
        subprocess.run([sys.executable, "-u", "-m", "benchmarks.pc_c1_a2", *map(str, arguments)],
                       check=True, cwd=tree, env=child_env)

    old = checkout("PC-M2-core", a1.OLD)
    call(old, "d1", output)
    report["D1"] = load(output / "d1.json")
    if report["D1"]["distinct_values"] == 1:
        report["decision"] = "D1 single value"
        a1.write(destination, report)
        return False

    current = checkout("release-core", a1.NEW)
    for label, tree, kind in (
        ("a", old, "core"), ("b", old, "port"), ("c", current, "core"), ("d", current, "port"),
    ):
        directory = output / label
        call(tree, "d2", kind, directory)
        report["D2"][label] = load(directory / "result.json") | {"core_revision": a1.git(
            "-C", str(tree), "rev-parse", "HEAD",
        ).strip()}
        a1.write(destination, report)

    def fields(label):
        return {key: report["D2"][label][key] for key in FIELDS}

    comparisons = {"a_vs_b": a1.first_difference(fields("a"), fields("b")),
                   "c_vs_d": a1.first_difference(fields("c"), fields("d")),
                   "b_vs_d": a1.first_difference(fields("b"), fields("d")),
                   "V0_vs_a": a1.first_difference(REFERENCE_V0, fields("a"))}
    report["comparisons"] = comparisons
    if comparisons["a_vs_b"] is not None or comparisons["c_vs_d"] is not None:
        report["decision"] = "R2"
    else:
        report["decision"] = "R1"
        report["continue"] = comparisons["b_vs_d"] is None
        if not report["continue"]:
            difference = first_attempt(output / "b/attempts.jsonl.gz", output / "d/attempts.jsonl.gz")
            report["first_b_vs_d_attempt_difference"] = difference
            a1.write(destination, report)
            if difference is not None:
                for label, tree, mode in (("b", old, "port"), ("d", current, "facts")):
                    path = output / f"{label}-first-difference-facts.json"
                    call(tree, "facts", difference["attempt"], mode, path)
                    report.setdefault("first_difference_path_facts", {})[label] = load(path)
                    a1.write(destination, report)
    a1.write(destination, report)
    return report["continue"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    steps = parser.add_subparsers(dest="step", required=True)
    run = steps.add_parser("run")
    run.add_argument("output", type=Path)
    run.add_argument("scratch", type=Path)
    d1 = steps.add_parser("d1")
    d1.add_argument("output", type=Path)
    d2 = steps.add_parser("d2")
    d2.add_argument("kind", choices=("core", "port"))
    d2.add_argument("output", type=Path)
    facts = steps.add_parser("facts")
    facts.add_argument("index", type=int)
    facts.add_argument("mode", choices=("port", "facts"))
    facts.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.step == "run":
        return 0 if diagnostic(args.output, args.scratch) else 1
    if args.step == "d1":
        record_d1(args.output)
    elif args.step == "d2":
        record_d2(args.kind, args.output)
    else:
        targeted_facts(args.index, args.mode, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
