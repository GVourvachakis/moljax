"""Run a Stage 0 baseline cell or the ordered S0.1/S0.6 gate."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import itertools
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

from benchmarks import pc_c1_observer as observer
from benchmarks.pc_c1_problem import MAX_STEPS, Cell, Problem
from moljax.core import stepping as st

ORIGINAL = "5a6d87b71bdd290ce01aac475d0ded88253acc03"
FROZEN = {
    ("cn", 1e-4): "9f9bcda0e150106ceb74ae6972f195725621c0f20431e6d19ddee161aa2aa8fe",
    ("cn", 1e-6): "e4f98dfddb50574d86e9f4604ed33c1242dc21c395048c38cf9388c534d4a8c7",
    ("bdf2", 1e-4): "fb5e8db3759d958bbff41c6b9db6d958b35cc3aafefd02c355a03da422dc4a39",
    ("bdf2", 1e-6): "dca6a89032ea18ca0666f6e62f1cef071089f3c98a80af63b931d19d52f5c818",
}


def cells64(seed=42):
    return [Cell(64, method, tol, seed) for method, tol in itertools.product(("cn", "bdf2"), (1e-4, 1e-6))]


def cpu_model():
    path = Path("/proc/cpuinfo")
    if path.exists():
        for line in path.read_text().splitlines():
            key, _, model = line.partition(":")
            if key.strip() == "model name":
                return model.strip()
    return "unavailable"


def canonical(row):
    return json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)


def dump(path, payload):
    tmp = path.with_suffix(path.suffix + ".next")
    tmp.write_text(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def compressed(raw):
    destination = raw.with_suffix(raw.suffix + ".gz")
    with raw.open("rb") as source, gzip.GzipFile(destination, "wb", mtime=0) as target:
        shutil.copyfileobj(source, target)
    raw.unlink()
    return destination


def result_fields(result):
    return {
        "core_status": int(result.status),
        "accepted": int(result.n_accepted),
        "rejected": int(result.n_rejected),
        "final_time": float(result.t_final),
        "endpoint_sha256": observer.digest(result.y_final),
    }


def nk_params(cell):
    return st.NKParams() if cell.nk == "K0" else st.NKParams(restart=50)


def run_core(cell, *, short=False):
    p = Problem(cell.size, cell.seed)
    limit = 64 if short else MAX_STEPS
    result = st.adaptive_integrate(
        p.model, p.y0, 0.0, 0.06 if short else 100.0, 0.01,
        method=cell.method_enum, max_steps=limit, save_every=limit,
        pid_params=cell.pid(), preconditioner=p.preconditioner, nk_params=nk_params(cell),
    )
    return result_fields(jax.block_until_ready(result))


def run_baseline(cell, output, *, short=False, instruments=True, observer_factory=None):
    """Run B only. The optional Stage 1 hooks are never enabled by this runner."""
    output.mkdir(parents=True, exist_ok=True)
    p = Problem(cell.size, cell.seed)
    limit = 64 if short else MAX_STEPS
    end = 0.06 if short else 100.0
    args = (p.y0, 0.0, end, 0.01)
    raw, progress = output / "attempts.jsonl", output / "progress.jsonl"
    counts, causes, solve_causes = Counter(), Counter(), Counter()
    shadow = {}
    snapshots = {}
    start = perf_counter()

    def save_snapshot(target, time, state):
        idx = len(snapshots)
        snapshots[str(target)] = {"index": idx, "time": time}
        file = output / f"snapshot-{idx}.npz"
        temp = file.with_suffix(".next")
        with temp.open("wb") as stream:
            np.savez(stream, **state)
        temp.replace(file)
        dump(output / "snapshots.json", snapshots)

    with raw.open("w", buffering=1) as stream, progress.open("w", buffering=1) as progress_log:
        def sink(row):
            stream.write(canonical(row) + "\n")
            counts["attempts"] += 1
            counts["accepted"] += row["accepted"]
            causes[row["cause"] or "A"] += 1
            for role in ("primary", "auxiliary"):
                solve = row[role]
                if solve is None:
                    continue
                counts["jvps"] += solve["jvps"]
                counts["residual_evaluations"] += solve["residual_evaluations"] + solve["rhs_setup"]
                if instruments:
                    solve_causes[solve["termination_cause"]] += 1
            if instruments:
                if "estimate" in row:
                    counts["estimator_attempts"] += 1
                for key, value in row.get("shadow", {}).items():
                    shadow.setdefault(key, Counter())["defined" if value is not None else "null"] += 1
            if counts["attempts"] % 1000 == 0:
                progress_log.write(canonical({
                    "attempts": counts["attempts"], "elapsed_seconds": perf_counter() - start,
                    "simulated_time": row["t"] + row["h"] if row["accepted"] else row["t"],
                }) + "\n")

        factory = observer_factory or observer.Observer
        watch = factory(sink, seed=cell.seed, save_snapshot=save_snapshot)
        driver = observer.build_driver(
            p.model, cell.method_enum, limit, limit, cell.pid(), p.preconditioner, nk_params(cell),
            watch, rho=lambda y: observer.reaction_radius(p, y), instruments=instruments,
        )
        result = jax.block_until_ready(driver(*args))
        jax.effects_barrier()
        watch.finish(result.status)
    elapsed = perf_counter() - start
    path = compressed(raw)
    compressed(progress)
    metadata = {
        "cell": asdict(cell) | {"key": cell.key},
        **result_fields(result),
        "complete": int(result.status) == st.StatusCode.SUCCESS and float(result.t_final) == end,
        "planned_time": end,
        "seconds": elapsed,
        "cpu_model": cpu_model(),
        "stream_sha256": sha(path),
        "counts": dict(counts),
        "causes": dict(causes),
        "termination_causes": dict(solve_causes),
        "shadow": shadow,
        "extra_rhs_evaluations": int(instruments and cell.method == "cn" and observer_factory is None),
        "instruments": instruments,
    }
    dump(output / "trajectory.json", metadata)
    return metadata


def different_field(old, new, prefix=""):
    if isinstance(old, dict) and isinstance(new, dict):
        for key in sorted(old.keys() | new.keys()):
            field = f"{prefix}.{key}" if prefix else key
            if key not in old or key not in new:
                return {"field": field, "old": old.get(key), "new": new.get(key),
                        "old_present": key in old, "new_present": key in new}
            diff = different_field(old[key], new[key], field)
            if diff is not None:
                return diff
    elif canonical(old) != canonical(new):
        return {"field": prefix, "old": old, "new": new}
    return None


def first_difference(old_path, new_path):
    for i, (old, new) in enumerate(itertools.zip_longest(read_rows(old_path), read_rows(new_path))):
        diff = different_field(
            observer.projection(old) if old is not None else None,
            observer.projection(new) if new is not None else None,
        )
        if diff is not None:
            return {"attempt": i, **diff}
    return None


def original_baseline(root, cell, output):
    head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if head != ORIGINAL:
        raise ValueError(f"PC-M2 checkout does not match {ORIGINAL}")
    subprocess.run(
        [sys.executable, "-m", "benchmarks.pc_m2_worker", "trajectory", cell.legacy_id, str(output.resolve())],
        cwd=root, env={**os.environ, "PYTHONPATH": str(root.resolve())}, check=True,
    )
    return json.loads((output / "trajectory.json").read_text())


def run_gate(original, output):
    output.mkdir(parents=True, exist_ok=True)
    report = {"cells": [], "passed": False, "determinism": None}
    for cell in cells64():
        folder = output / cell.key
        old, new = folder / "old", folder / "new"
        earlier = original_baseline(original, cell, old)
        current = run_baseline(cell, new)
        plain = run_core(cell)
        previous_file, current_file = (p / "attempts.jsonl.gz" for p in (old, new))
        difference = first_difference(previous_file, current_file)
        endpoint = different_field(earlier["endpoint_sha256"], current["endpoint_sha256"], "endpoint_sha256")
        core = different_field(plain, {key: current[key] for key in plain})
        ok = difference is None and endpoint is None and core is None and earlier["complete"] and current["complete"]
        record = {
            "cell": cell.key, "passed": ok, "projection_difference": difference,
            "endpoint_difference": endpoint, "core_difference": core, "core": plain,
            "old_complete": earlier["complete"], "new_complete": current["complete"],
            "frozen_sha_matches": sha(previous_file) == FROZEN[cell.method, cell.rtol],
            "original_sha256": sha(previous_file), "current_sha256": sha(current_file),
            "old_endpoint_sha256": earlier["endpoint_sha256"], "new_endpoint_sha256": current["endpoint_sha256"],
            "old_seconds": earlier["seconds"], "new_seconds": current["seconds"], "cpu_model": cpu_model(),
        }
        report["cells"].append(record)
        dump(output / "gate.json", report)
        if not ok:
            off = folder / "instruments-off"
            replay = run_baseline(cell, off, instruments=False)
            quiet_file = off / "attempts.jsonl.gz"
            record["attribution"] = {
                "old_vs_off": first_difference(previous_file, quiet_file),
                "off_vs_on": first_difference(quiet_file, current_file),
                "off_endpoint": replay["endpoint_sha256"],
            }
            dump(output / "gate.json", report)
            return False

    cell = Cell(64, "cn", 1e-4)
    repeat = run_baseline(cell, output / cell.key / "repeat")
    reference = next(row["current_sha256"] for row in report["cells"] if row["cell"] == cell.key)
    report["determinism"] = {
        "cell": cell.key, "reference_sha256": reference, "repeat_sha256": repeat["stream_sha256"],
        "passed": reference == repeat["stream_sha256"],
    }
    report["passed"] = report["determinism"]["passed"]
    dump(output / "gate.json", report)
    return report["passed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    baseline = sub.add_parser("baseline")
    baseline.add_argument("size", type=int, choices=(64, 128))
    baseline.add_argument("seed", type=int, choices=(42, 43, 44))
    baseline.add_argument("method", choices=("cn", "bdf2"))
    baseline.add_argument("rtol", type=float, choices=(1e-4, 1e-6))
    baseline.add_argument("nk", choices=("K0", "K1"))
    baseline.add_argument("output", type=Path)
    gate = sub.add_parser("gate")
    gate.add_argument("original", type=Path)
    gate.add_argument("output", type=Path)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    if args.command == "baseline":
        cell = Cell(args.size, args.method, args.rtol, args.seed, args.nk)
        return 0 if run_baseline(cell, args.output)["complete"] else 1
    return 0 if run_gate(args.original, args.output) else 1


if __name__ == "__main__":
    raise SystemExit(main())
