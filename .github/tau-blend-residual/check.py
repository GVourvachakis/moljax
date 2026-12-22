"""Replay the R4 comparisons with the Arnoldi factorization residual on and off."""

import argparse
import dataclasses
import functools
import json
import os
import re
import struct
import subprocess
import time
from collections import defaultdict
from pathlib import Path

CASES = json.loads(Path(__file__).with_name("r4_cases.json").read_text())
ARCHIVE = Path("benchmarks/results/pme_dst_tau_blend_pseudospectral_runtime_estimator.json")
COUNTS = ("operator_applications", "forward_adjoint_pairs", "forward_applications", "adjoint_applications")


def snapshot(value):
    import numpy as np

    if isinstance(value, dict):
        return {key: snapshot(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [snapshot(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return {"f64": struct.pack(">d", float(value)).hex()}
    if isinstance(value, (complex, np.complexfloating)):
        return {"c128": struct.pack(">dd", float(value.real), float(value.imag)).hex()}
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        array = np.asarray(value)
        return {"shape": list(array.shape), "dtype": array.dtype.str, "values": snapshot(array.tolist())}
    return value


class Trace:
    def __init__(self, check):
        self.check = check
        self.current = None
        self.override_default = False
        self.normal_steps = 0
        self.events = defaultdict(list)

    def wrap_arnoldi(self, module):
        original = module._arnoldi_with_matvec_count

        @functools.wraps(original)
        def run(*args, **kwargs):
            if self.override_default:
                kwargs["check_residual"] = self.check
            elif kwargs.get("check_residual") is not self.check:
                raise RuntimeError(f"Incorrect residual flag in {self.current}")
            return original(*args, **kwargs)

        module._arnoldi_with_matvec_count = run

    def wrap(self, module, name):
        original = getattr(module, name)

        @functools.wraps(original)
        def run(*args, **kwargs):
            start = self.normal_steps
            result = original(*args, **kwargs)
            if self.current is None:
                return result
            counts, delta = {}, {}
            if dataclasses.is_dataclass(result):
                payload = dataclasses.asdict(result)
                payload.pop("elapsed_seconds")
                counts = {key: payload.pop(key) for key in COUNTS if key in payload}
                if name == "estimate_sigma_min_matrix_free":
                    self.normal_steps += result.arnoldi_steps
                steps = self.normal_steps - start
                delta = {key: (4 if key == "operator_applications" else 2) * steps for key in counts}
            elif name == "_matrix_free_ritz_values_with_count":
                values, steps, _, products = result
                payload = (values, steps)
                counts = {"ritz_operator_applications": products}
                delta = {"ritz_operator_applications": 2 * steps}
            elif name == "estimate_operator_norm":
                value, products, _ = result
                payload = value
                counts = {"operator_applications": products}
                delta = {"operator_applications": 0}
            else:
                payload = result[:2]
            self.events[self.current].append({
                "function": name, "numerics": snapshot(payload), "counts": counts, "expected_delta": delta,
            })
            return result

        setattr(module, name, run)


def r4_nodeid(nodeid):
    nodeid = re.sub(r"\[check-(on|off)\]$", "", nodeid)
    nodeid = re.sub(r"\[check-(on|off)-", "[", nodeid)
    return re.sub(r"-check-(on|off)\]$", "]", nodeid)


class R4Tests:
    def __init__(self, trace):
        self.trace = trace
        self.labels = {}

    def pytest_collection_modifyitems(self, config, items):
        keep, drop = [], []
        for item in items:
            label = r4_nodeid(item.nodeid)
            call = getattr(item, "callspec", None)
            params = call.params if call else {}
            explicit_check = "check_residual" in params
            if label in CASES and (not explicit_check or params["check_residual"] is self.trace.check):
                self.labels[item.nodeid] = (label, not explicit_check)
                keep.append(item)
            else:
                drop.append(item)
        config.hook.pytest_deselected(items=drop)
        items[:] = keep
        if sorted(label for label, _ in self.labels.values()) != sorted(k for k in CASES if "::" in k):
            raise RuntimeError("The collected test labels do not match the R4 comparison cases")

    def pytest_runtest_logstart(self, nodeid, location):
        self.trace.current, self.trace.override_default = self.labels[nodeid]

    def pytest_runtest_logfinish(self, nodeid, location):
        self.trace.current = None
        self.trace.override_default = False


def replay_archive(trace):
    import pme_dst_tau_blend_pseudospectral_runtime_estimator as bench

    from benchmarks import tau_blend_runtime_count_erratum as erratum

    archive = erratum._verified_json(ARCHIVE, erratum.ARCHIVE_SHA256)
    corrections = erratum.derive(ARCHIVE)
    config = bench.RuntimeEstimatorConfig(**archive["config"])
    spectra = bench._stored_spectral_records(config)
    grid = bench.NodeCenteredDirichletGrid.uniform(config.nx, config.x_min, config.x_max)
    records, mismatches, historical_differences = [], [], []
    for index, row in enumerate(archive["records"]):
        trace.current = f"archive/{index}"
        m, method = row["m"], row["method"]
        spectral = spectra[m, method]
        operator = bench._operator(bench._state(grid, m, config), grid, m, method, config)
        scale = row["operator_norm_scale"]["matrix_free_estimate_with_safety_factor"]
        estimates = bench._connectivity_estimates(
            operator, bench._complex_values(spectral["eigenvalues"]),
            float(spectral["spectrum"]["minimum_singular_value"]), scale, m, config,
            check_residual=trace.check,
        )
        paths = {}
        for mode, value in zip(erratum.PATH_FIELDS, estimates, strict=True):
            stored = corrections["records"][index]["paths"][mode]
            expected = {
                **stored["corrected"],
                **{name: stored[name] for name in ("sigma_min_evaluations", "origin_propack_operator_applications")},
            }
            if mode == erratum.PROVISIONAL:
                ritz = corrections["records"][index]["ritz_prepass"]
                expected["ritz_arnoldi_steps"] = ritz["ritz_arnoldi_steps"]
                expected["ritz_operator_applications"] = ritz["corrected_ritz_operator_applications"]
            paths[mode] = {key: value[key] for key in expected}
            if trace.check:
                for key, archived in expected.items():
                    if value[key] != archived:
                        mismatches.append([index, mode, key, value[key], archived])
                for key in erratum.REPLAY_FIELDS:
                    if key not in expected and value[key] != row[mode][key]:
                        historical_differences.append([index, mode, key, value[key], row[mode][key]])
        records.append({"m": m, "method": method, "paths": paths})
        for offset, point in enumerate(row["sigma_min_validation"]["points"]):
            bench.estimate_sigma_min_matrix_free(
                operator, complex(*point["point"]), arnoldi_steps=config.sigma_arnoldi_steps,
                operator_norm_scale=scale, seed=20261030 + offset, refine_with_propack=True,
                check_residual=trace.check,
            )
        print(f"Recorded {trace.current} with check_residual={trace.check}", flush=True)
    trace.current = None
    return records, mismatches, historical_differences


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def record(output, check):
    import jax
    import pytest

    from moljax.experimental import pseudospectral_criterion_matrix_free as matrix_free

    started = time.monotonic()
    jax.config.update("jax_enable_x64", True)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if not Path(matrix_free.__file__).resolve().is_relative_to(Path.cwd()):
        raise RuntimeError("The estimator was imported outside the checked-out tree")
    trace = Trace(check)
    trace.wrap_arnoldi(matrix_free)
    for name in (
        "estimate_sigma_min_matrix_free", "assess_targeted_pseudospectral_connectivity",
        "_matrix_free_ritz_values_with_count", "matrix_free_ritz_values", "estimate_operator_norm",
    ):
        trace.wrap(matrix_free, name)
    files = sorted({key.split("::")[0] for key in CASES if "::" in key})
    outcome = pytest.main(["-q", "-p", "no:cacheprovider", *files], plugins=[R4Tests(trace)])
    records, mismatches, historical_differences = replay_archive(trace)
    write(output, {
        "commit": revision, "backend": jax.default_backend(), "wall_seconds": time.monotonic() - started,
        "check_residual": check, "test_exit": int(outcome), "trace": dict(trace.events),
        "archive_counts": records, "archive_replay_mismatches": mismatches,
        "historical_archive_differences": historical_differences,
    })


def numeric_difference(a, b):
    if a == b:
        return 0.0
    if isinstance(a, dict) and isinstance(b, dict) and set(a) == set(b):
        if set(a) == {"f64"}:
            return abs(struct.unpack(">d", bytes.fromhex(a["f64"]))[0]
                       - struct.unpack(">d", bytes.fromhex(b["f64"]))[0])
        if set(a) == {"c128"}:
            return abs(complex(*struct.unpack(">dd", bytes.fromhex(a["c128"])))
                       - complex(*struct.unpack(">dd", bytes.fromhex(b["c128"]))))
        return max((numeric_difference(a[key], b[key]) for key in a), default=0.0)
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return max((numeric_difference(x, y) for x, y in zip(a, b, strict=True)), default=0.0)
    return 0.0


def compare(output, on_path, off_path):
    on, off = (json.loads(p.read_text()) for p in (on_path, off_path))
    details = {}
    mismatches = []
    for label in sorted(CASES.keys() | on["trace"].keys() | off["trace"].keys()):
        before, after = on["trace"].get(label, []), off["trace"].get(label, [])
        if len(before) != len(after) or len(before) != CASES.get(label):
            mismatches.append({"label": label, "on_calls": len(before), "off_calls": len(after),
                               "expected_calls": CASES.get(label)})
        equal, counts_equal = True, True
        for index, (a, b) in enumerate(zip(before, after, strict=False)):
            if (a["function"], a["numerics"]) != (b["function"], b["numerics"]):
                equal = False
                mismatches.append({"label": label, "index": index, "on": a, "off": b,
                                   "maximum_absolute_numerical_difference": numeric_difference(
                                       a["numerics"], b["numerics"],
                                   )})
            delta = {key: value - b["counts"][key] for key, value in a["counts"].items()}
            if delta != a["expected_delta"] or delta != b["expected_delta"]:
                counts_equal = False
                mismatches.append({"label": label, "index": index, "on": a, "off": b, "observed_delta": delta})
        details[label] = {"calls": len(before), "bit_identical": equal, "expected_application_deltas": counts_equal}
    passed = (
        not mismatches and not on["archive_replay_mismatches"] and on["commit"] == off["commit"]
        and not on["test_exit"] and not off["test_exit"]
    )
    write(output, {
        "status": "pass" if passed else "stop", "run_id": os.environ.get("GITHUB_RUN_ID"),
        "commit": on["commit"], "wall_seconds": on["wall_seconds"] + off["wall_seconds"],
        "comparisons": details, "mismatches": mismatches,
        "archived_count_check": not on["archive_replay_mismatches"],
        "archive_replay_mismatches": on["archive_replay_mismatches"],
        "historical_archive_differences": on["historical_archive_differences"],
        "archive_counts": {"on": on["archive_counts"], "off": off["archive_counts"]},
        "pytest_exits": {"on": on["test_exit"], "off": off["test_exit"]},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("on", "off", "compare"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--on", type=Path)
    parser.add_argument("--off", type=Path)
    args = parser.parse_args()
    if args.mode == "compare":
        compare(args.output, args.on, args.off)
    else:
        record(args.output, args.mode == "on")


if __name__ == "__main__":
    main()
