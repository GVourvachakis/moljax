"""Run and classify the registered S0.1b prefixes in separate scratch worktrees."""

import argparse
import ast
import hashlib
import itertools
import json
import os
import platform
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

OLD = "5a6d87b71bdd290ce01aac475d0ded88253acc03"
NEW = "fcdc38c42cf8e599080c543d6c0834587de30cbf"
END = 10
STOP = "PC_C1_A1_ATTEMPT_10_CAPTURED"
CORE = Path("moljax/core")
CANDIDATES = ("wrms", "residual-casts", "predictor-cast", "zero-pivot", "initial-clip", "dt-min")
FILES = {
    "wrms": "state.py", "residual-casts": "newton_krylov.py", "predictor-cast": "stepping.py",
    "zero-pivot": "newton_krylov.py", "initial-clip": "stepping.py", "dt-min": "stepping.py",
}


def git(*args):
    return subprocess.check_output(["git", *args], text=True)


def function_span(source, name):
    lines = source.splitlines(keepends=True)
    (node,) = [node for node in ast.parse(source).body
               if isinstance(node, ast.FunctionDef) and node.name == name]
    return sum(map(len, lines[:node.lineno - 1])), sum(map(len, lines[:node.end_lineno]))


def function(source, name):
    start, end = function_span(source, name)
    return source[start:end]


def replace(source, old, new):
    if not old or source.count(old) != 1:
        raise ValueError(f"source anchor count differs from one: {old[:120]!r}")
    return source.replace(old, new, 1)


def apply_candidate(worktree, candidate, forward):
    filename = FILES[candidate]
    core = worktree / CORE
    path = core / filename
    source = path.read_text()
    old = git("show", f"{OLD}:{CORE / filename}")
    new = git("show", f"{NEW}:{CORE / filename}")
    names = {
        "wrms": ("scaled_error_norm",),
        "residual-casts": ("create_implicit_residual", "create_bdf2_residual"),
        "predictor-cast": ("_newton_start",),
    }
    start_source, end_source = (old, new) if forward else (new, old)
    for name in names.get(candidate, ()):
        source = replace(source, function(start_source, name), function(end_source, name))
    if candidate == "predictor-cast" and forward:
        source = replace(source, "    NKStats,\n", "    NKStats,\n    _rhs_like,\n")
    if candidate == "initial-clip":
        line = "        dt_init = jnp.clip(dt_init, pid_params.dt_min, pid_params.dt_max).astype(dtype)\n"
        anchor = "        # Allocate output buffers. +1 for the initial state at t0, +1 more for\n"
        current = function(source, "_build_adaptive_driver")
        updated = replace(current, anchor, line + "\n" + anchor) if forward else replace(current, line, "")
        source = replace(source, current, updated)
    if candidate == "zero-pivot":
        name = "_gmres_cycle"
        bounds = ("    # Solve the k-by-k triangular system", "    return x0 + y @ V[:m], k")
        snippets = []
        for version in (start_source, end_source):
            body = function(version, name)
            snippets.append(body[body.index(bounds[0]):body.index(bounds[1])])
        source = replace(source, *snippets)
    if candidate == "dt-min":
        old_predicate = "dt_reject <= pid_params.dt_min * 1.1,"
        new_predicate = "dt_clamped <= jnp.asarray(pid_params.dt_min).astype(dt_clamped.dtype),"
        name = "_build_adaptive_driver"
        current = function(source, name)
        before, after = (old_predicate, new_predicate) if forward else (new_predicate, old_predicate)
        source = replace(source, current, replace(current, before, after))
    path.write_text(source)
    if forward and candidate in ("residual-casts", "predictor-cast"):
        nk = core / "newton_krylov.py"
        nk_source = nk.read_text()
        if "\ndef _rhs_like(" not in nk_source:
            helper = function(git("show", f"{NEW}:{CORE / nk.name}"), "_rhs_like")
            anchor = "\ndef create_implicit_residual("
            nk.write_text(replace(nk_source, anchor, "\n" + helper + "\n" + anchor))


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    temporary = path.with_suffix(".next")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def execute_prefix(mode, output):
    import inspect

    import jax
    import numpy as np

    from moljax.core import newton_krylov as nk
    from moljax.core import stepping as st

    jax.config.update("jax_enable_x64", True)
    original = mode == "original"
    if original:
        from benchmarks import pc_m2_observer as observer
        from benchmarks import pc_m2_plan, pc_m2_worker

        row = pc_m2_plan.configs()["schnakenberg_64_periodic_cn_0.0001_D1"]
        problem, method, pid = pc_m2_worker.setup(row)
        limit = pc_m2_plan.MAX_STEPS
    else:
        from benchmarks import pc_c1_observer as observer
        from benchmarks.pc_c1_problem import MAX_STEPS, Cell, Problem

        # Relax the pin check in this process only, against the inspected scratch files.
        observer.CORE_SHA256 = {module: checksum(Path(module.__file__)) for module in observer.CORE_SHA256}
        cell = Cell(64, "cn", 1e-4)
        problem, method, pid, limit = Problem(64, 42), cell.method_enum, cell.pid(), MAX_STEPS

    attempts, hashes, predicates, zero_counts = [], {}, [], []
    cast_dtypes, pivots = set(), []
    if not original and hasattr(nk, "_rhs_like"):
        unobserved_cast = nk._rhs_like

        def cast_with_dtypes(rhs, state):
            result = unobserved_cast(rhs, state)
            frame = sys._getframe(1)
            for field in sorted(rhs):
                cast_dtypes.add((
                    Path(frame.f_code.co_filename).name, frame.f_code.co_name, frame.f_lineno,
                    field, str(rhs[field].dtype), str(state[field].dtype), str(result[field].dtype),
                ))
            return result

        nk._rhs_like = st._rhs_like = cast_with_dtypes

    if mode == "facts":
        def record_pivots(count):
            pivots.append(int(count))

        pivot_anchor = "    zero_pivot = jnp.diagonal(R) == 0\n"
        core = nk._gmres_cycle
        source = replace(
            inspect.getsource(core), pivot_anchor,
            pivot_anchor + "    jax.debug.callback(record_pivots, jnp.count_nonzero(zero_pivot), ordered=True)\n",
        )
        bindings = core.__globals__ | {"record_pivots": record_pivots}
        fresh = {}
        exec(compile(source, core.__code__.co_filename, "exec"), bindings, fresh)
        nk._gmres_cycle = fresh[core.__name__]

    class PrefixObserver(observer.Observer):
        def scalar(self, *args):
            super().scalar(*args)
            # The normal copy callback is already in the compiled loop. Enable it
            # for every prefix row without changing its inputs or the solve.
            return np.bool_(True)

        def store(self, start, previous, primary, auxiliary):
            row = self.pending
            index = row["id"]
            error = {name: np.asarray(primary[name]) - np.asarray(auxiliary[name]) for name in primary}
            hashes[index] = {
                "primary": observer.digest(primary), "auxiliary": observer.digest(auxiliary),
                "error_estimate": observer.digest(error),
            }
            if mode != "original":
                zero_error, zero_scale = 0, 0
                n = problem.grid.n_ghost
                for name, value in error.items():
                    region = (slice(n, -n), slice(n, -n))
                    scale = pid.atol + pid.rtol * np.abs(np.asarray(primary[name])[region])
                    zero_error += int(np.count_nonzero(value[region] == 0))
                    zero_scale += int(np.count_nonzero(scale == 0))
                zero_counts.append({"attempt": index, "zero_error": zero_error, "zero_scale": zero_scale})
                if not row["accepted"]:
                    predicates.append({
                        "attempt": index, "old": row["proposal"]["pre_hook"] <= pid.dt_min * 1.1,
                        "new": row["h"] <= pid.dt_min,
                    })
            if index == END:
                attempts.append(row)
                saved = attempts if original else [observer.projection(item) for item in attempts]
                write(output, {
                    "rows": saved, "hashes": hashes, "zero_counts": zero_counts,
                    "initial_dt": {"input": 0.01, "attempted": attempts[0]["h"],
                                   "dt_min": pid.dt_min, "dt_max": pid.dt_max},
                    "dt_min_predicates": predicates, "cast_dtypes": sorted(cast_dtypes),
                    "pivot_cycles": len(pivots), "zero_pivots": sum(pivots),
                })
                raise RuntimeError(STOP)
            super().store(start, previous, primary, auxiliary)

    watch = PrefixObserver(attempts.append, seed=42)
    driver = observer.build_driver(
        problem.model, method, limit, limit, pid, problem.preconditioner, st.NKParams(),
        watch, rho=lambda y: observer.reaction_radius(problem, y),
    )
    try:
        jax.block_until_ready(driver(problem.y0, 0.0, 100.0, 0.01))
        jax.effects_barrier()
    except jax.errors.JaxRuntimeError as exc:
        if STOP not in str(exc) or not output.is_file():
            raise
        return
    raise RuntimeError("The prefix did not stop in the capture callback")


def first_difference(left, right, path=""):
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(left.keys() | right.keys()):
            field = f"{path}.{key}" if path else key
            if key not in left or key not in right:
                return {"field": field, "left": left.get(key), "right": right.get(key),
                        "left_present": key in left, "right_present": key in right}
            result = first_difference(left[key], right[key], field)
            if result is not None:
                return result
    elif json.dumps(left, sort_keys=True) != json.dumps(right, sort_keys=True):
        return {"field": path, "left": left, "right": right}
    return None


def compare(left, right, *, hashes=False):
    for index, (a, b) in enumerate(zip(left["rows"], right["rows"], strict=True)):
        difference = first_difference(a, b)
        if difference is not None:
            return {"attempt": index, **difference}
        if hashes:
            difference = first_difference(left["hashes"][str(index)], right["hashes"][str(index)])
            if difference is not None:
                return {"attempt": index, **difference}
    return None


def metadata(worktree):
    return {
        str(path.relative_to(worktree)): checksum(path)
        for path in sorted((worktree / CORE).glob("*.py"))
    }


def run(output, scratch):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    scratch = scratch.resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    repo = Path.cwd()
    report = {"cell": "64-42-cn-0.0001-K0", "attempts": list(range(END + 1)),
              "variants": {}, "decision": "unresolved", "reason": "attribution incomplete"}
    cpu = next(line.split(":", 1)[1].strip()
               for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name"))
    report["provenance"] = {
        "commit": git("rev-parse", "HEAD").strip(), "runner_cpu_model": cpu,
        "workflow_run": os.environ.get("GITHUB_RUN_ID"),
        "amendment_sha256": "b5d7e8f776995d7e78282d0a34911ade4edd0ffcb4e2af26dea9a8613844c0d9",
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("jax", "jaxlib", "numpy", "scipy")},
    }
    destination = output / "attribution.json"

    def save():
        write(destination, report)

    def variant(name, base, mode, candidates=(), forward=False):
        worktree = scratch / name
        subprocess.run(["git", "worktree", "add", "--detach", str(worktree), base], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if mode != "original":
            for path in (repo / "benchmarks").glob("pc_c1_*.py"):
                shutil.copyfile(path, worktree / "benchmarks" / path.name)
        for candidate in candidates:
            apply_candidate(worktree, candidate, forward)
        path = output / f"{name}.json"
        before = metadata(worktree)
        proc = subprocess.run(
            [sys.executable, str(repo / "benchmarks/pc_c1_a1.py"), "prefix", mode, str(path)],
            cwd=worktree, capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": str(worktree)},
        )
        if proc.returncode:
            locations = {str(repo): ".", str(scratch): "<worktrees>"}
            msg = proc.stderr
            for key, value in locations.items():
                msg = msg.replace(key, value)
            record = {"base": git("rev-parse", base), "hunks": list(candidates),
                      "core_sha256": before, "exit_code": proc.returncode}
            report["variants"][name] = record
            report["reason"] = f"{name} did not complete the prefix"
            (output / f"{name}-error.log").write_text(msg)
            save()
            raise RuntimeError(report["reason"])
        data = json.loads(path.read_text())
        if [row["id"] for row in data["rows"]] != list(range(END + 1)):
            raise ValueError(f"{name} did not record exactly the requested attempts")
        report["variants"][name] = {
            "base": git("rev-parse", base), "hunks": list(candidates),
            "direction": "applied" if forward else "reverted" if candidates else None,
            "core_sha256": before, "solution_hashes": data["hashes"],
        }
        if name != "V0":
            report["variants"][name]["first_difference_from_V0"] = compare(reference, data, hashes=True)
        save()
        return data

    reference = variant("V0", OLD, "original")
    prior = variant("V1", OLD, "port")
    current = variant("V2", NEW, "port")
    port_difference = compare(reference, prior, hashes=True)
    current_difference = compare(reference, current)
    report["V2_projection_difference"] = current_difference
    facts = variant("V2-facts", NEW, "facts")
    fact_difference = compare(current, facts, hashes=True)
    report["path_facts"] = {
        **{key: facts[key] for key in ("zero_counts", "initial_dt", "dt_min_predicates",
                                     "cast_dtypes", "pivot_cycles", "zero_pivots")},
        "diagnostic_difference": fact_difference,
    }
    if port_difference is not None:
        report.update(decision="port defect", reason="V1 differs from V0", port_difference=port_difference)
        save()
        return False
    save()
    reversions = {}
    singles = [(name,) for name in CANDIDATES]
    for width in range(1, len(CANDIDATES) + 1):
        choices = singles if width == 1 else itertools.combinations(CANDIDATES, width)
        for candidates in choices:
            name = "revert-" + "-and-".join(candidates)
            data = variant(name, NEW, "port", candidates)
            if compare(reference, data, hashes=True) is None:
                reversions[candidates] = name
        if reversions:
            break

    path = report["path_facts"]
    if current_difference is None or fact_difference is not None or not reversions:
        report["reason"] = (
            "V2 has no projection difference" if current_difference is None else
            "diagnostic V2 changes the prefix" if fact_difference is not None else
            "no reversion restores equality through attempt 10"
        )
        save()
        return False

    def inactive(candidate):
        if candidate == "wrms":
            return all(row["zero_scale"] == 0 for row in path["zero_counts"])
        if candidate in ("residual-casts", "predictor-cast"):
            if candidate == "predictor-cast":
                calls = [record for record in path["cast_dtypes"] if record[1] == "_newton_start"]
            else:
                calls = [record for record in path["cast_dtypes"] if record[0] == "newton_krylov.py"]
            return bool(calls) and all(a == b == c for _, _, _, _, a, b, c in calls)
        if candidate == "initial-clip":
            return path["initial_dt"]["input"] == path["initial_dt"]["attempted"]
        if candidate == "dt-min":
            return all(row["old"] == row["new"] for row in path["dt_min_predicates"])
        return path["pivot_cycles"] > 0 and path["zero_pivots"] == 0

    active = False
    for candidates in reversions:
        name = "forward-" + "-and-".join(candidates)
        applied = variant(name, OLD, "port", candidates, forward=True)
        diff = compare(reference, applied)
        report["variants"][name]["first_projection_difference_from_V0"] = diff
        report["variants"][name]["reproduces_V2_difference"] = diff == current_difference
        save()
        if diff == current_difference:
            if all(inactive(candidate) for candidate in candidates):
                report.update(decision="neutral", reason="minimal reversion and forward check agree",
                              culprit=list(candidates))
                save()
                return True
            active = True
    if active:
        report.update(decision="semantic", reason="a reproducing hunk changes a value or branch")
    else:
        report["reason"] = "no forward check reproduced the V2 first difference"
    save()
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    launch = sub.add_parser("run")
    launch.add_argument("output", type=Path)
    launch.add_argument("scratch", type=Path)
    prefix = sub.add_parser("prefix")
    prefix.add_argument("mode", choices=("original", "port", "facts"))
    prefix.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "prefix":
        execute_prefix(args.mode, args.output)
        return 0
    return 0 if run(args.output, args.scratch) else 1


if __name__ == "__main__":
    raise SystemExit(main())
