"""Compare the R4 numerical outputs and count records on one CPU runner."""

import argparse
import dataclasses
import functools
import hashlib
import json
import os
import struct
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

TEST_FILES = [
    "tests/test_pseudospectra.py",
    "tests/test_pseudospectral_criterion_matrix_free.py",
    "tests/test_tau_blend_origin_budget.py",
    "tests/test_tau_blend_active_block.py",
    "tests/test_tau_blend_runtime_count_erratum.py",
]
REGRESSIONS = (
    "test_origin_replacement_counts_the_original_arnoldi_evaluation",
    "test_replacement_spends_budget_without_advancing_cache_seed",
    "test_checkpoints_keep_startup_identity_after_script_changes",
    "test_count_erratum_defaults_to_stdout_without_overwriting_the_record",
    "test_arnoldi_count_does_not_inherit_the_steps_integer_type",
    "test_forward_residual_uses_one_real_and_one_imaginary_batch",
    "test_four_step_breakdown_has_seventeen_products_per_direction",
    "test_propack_applications_include_both_final_residual_products",
)
ARCHIVE = Path("benchmarks/results/pme_dst_tau_blend_pseudospectral_runtime_estimator.json")
COUNTS = ("operator_applications", "forward_adjoint_pairs", "sigma_min_evaluations",
          "origin_propack_operator_applications", "ritz_operator_applications", "ritz_arnoldi_steps")
TIMES = {"wall_seconds", "elapsed_seconds", "ritz_seconds"}


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def snapshot(value):
    import numpy as np

    if dataclasses.is_dataclass(value):
        return snapshot(dataclasses.asdict(value))
    if hasattr(value, "_asdict"):
        return snapshot(value._asdict())
    if isinstance(value, dict):
        return {key: snapshot(item) for key, item in value.items() if key not in TIMES}
    if isinstance(value, (tuple, list)):
        return [snapshot(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return {"f64": struct.pack(">d", float(value)).hex()}
    if isinstance(value, (complex, np.complexfloating)):
        return {"c128": struct.pack(">dd", float(value.real), float(value.imag)).hex()}
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        array = np.ascontiguousarray(value)
        return {
            "shape": list(value.shape), "dtype": array.dtype.str,
            "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
        }
    return value


class Cases:
    def __init__(self, names=None, audit=None):
        self.names = None if names is None else set(names)
        self.audit = audit
        self.outcomes = {}
        self.collected = []

    def pytest_collection_modifyitems(self, config, items):
        if self.names is not None:
            skipped = [item for item in items if item.nodeid not in self.names]
            items[:] = [item for item in items if item.nodeid in self.names]
            config.hook.pytest_deselected(items=skipped)
        self.collected = [item.nodeid for item in items]

    def pytest_runtest_logstart(self, nodeid, location):
        if self.audit is not None:
            self.audit.current = nodeid

    def pytest_runtest_logreport(self, report):
        if report.when == "call" or report.failed:
            self.outcomes[report.nodeid] = {"outcome": report.outcome}
            if report.failed:
                self.outcomes[report.nodeid]["detail"] = report.longreprtext


class Audit:
    def __init__(self):
        self.current = None
        self.path = None
        self.events = defaultdict(list)
        self.evaluations = defaultdict(list)

    def wrap(self, module, name, project=lambda value: value):
        original = getattr(module, name)

        @functools.wraps(original)
        def record(*args, **kwargs):
            previous_path = self.path
            if name == "assess_targeted_pseudospectral_connectivity":
                self.path = (
                    "exact_spectrum_sparse_paths" if kwargs.get("exact_spectrum_points")
                    else "fully_matrix_free_runtime_estimate"
                )
            try:
                result = original(*args, **kwargs)
            finally:
                self.path = previous_path
            if self.current is not None:
                self.events[self.current].append([name, snapshot(project(result))])
            return result

        setattr(module, name, record)

    def watch_replacements(self, estimator):
        original = estimator.evaluate

        @functools.wraps(original)
        def evaluate(instance, point, **kwargs):
            before = instance.cache.get(instance._key(point))
            result = original(instance, point, **kwargs)
            if self.current and self.current.startswith("archive/"):
                if result is None or result is not before:
                    self.evaluations[self.current].append({
                        "point": snapshot(complex(point)), "path": self.path,
                        "solver": result.solver if result is not None else None,
                        "replaced_computed": before is not None and before.solver != "exact_eigenvalue",
                        "capped": result is None, "limit": instance.maximum_evaluations,
                    })
            return result

        estimator.evaluate = evaluate


def archive_replay(audit):
    import pme_dst_tau_blend_pseudospectral_runtime_estimator as bench

    from benchmarks import tau_blend_runtime_count_erratum as erratum

    archive = erratum._verified_json(ARCHIVE, erratum.ARCHIVE_SHA256)
    corrections = erratum.derive(ARCHIVE)
    config = bench.RuntimeEstimatorConfig(**archive["config"])
    spectra = bench._stored_spectral_records(config)
    grid = bench.NodeCenteredDirichletGrid.uniform(config.nx, config.x_min, config.x_max)
    cases = []
    for index, row in enumerate(archive["records"]):
        audit.current = f"archive/{index}"
        m, method = row["m"], row["method"]
        spectral = spectra[m, method]
        operator = bench._operator(bench._state(grid, m, config), grid, m, method, config)
        scale = row["operator_norm_scale"]["matrix_free_estimate_with_safety_factor"]
        exact, provisional = bench._connectivity_estimates(
            operator, bench._complex_values(spectral["eigenvalues"]),
            float(spectral["spectrum"]["minimum_singular_value"]), scale, m, config,
        )
        paths = {}
        for mode, value in zip(erratum.PATH_FIELDS, (exact, provisional), strict=True):
            stored = corrections["records"][index]["paths"][mode]
            expected = {
                **stored["corrected"],
                **{name: stored[name] for name in ("sigma_min_evaluations", "origin_propack_operator_applications")},
            }
            if mode == erratum.PROVISIONAL:
                expected["ritz_operator_applications"] = (
                    corrections["records"][index]["ritz_prepass"]["corrected_ritz_operator_applications"]
                )
            paths[mode] = {
                "numerics": snapshot(value),
                "counts": {name: value[name] for name in COUNTS if name in value},
                "matches_archived_corrected_counts": {
                    name: value[name] == count for name, count in expected.items()
                },
                "verdict": value["verdict"],
                "evaluations_capped": value["evaluation_budget_exhausted"],
            }
        validation = []
        for offset, point in enumerate(row["sigma_min_validation"]["points"]):
            estimate = bench.estimate_sigma_min_matrix_free(
                operator, complex(*point["point"]), arnoldi_steps=config.sigma_arnoldi_steps,
                operator_norm_scale=scale, seed=20261030 + offset, refine_with_propack=True,
            )
            validation.append(snapshot(estimate))
        cases.append({
            "record": index, "m": m, "method": method, "paths": paths,
            "validation": validation, "evaluations": audit.evaluations[audit.current],
        })
        print(f"Recorded archive case {index}: {m} {method}", flush=True)
    audit.current = None
    return cases


def count_probes():
    import jax.numpy as jnp
    import numpy as np

    from moljax.conditioning import LinearizedOperator
    from moljax.experimental.pseudospectral_criterion_matrix_free import (
        assess_targeted_pseudospectral_connectivity,
        estimate_sigma_min_matrix_free,
    )

    diag = jnp.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])

    def action(x):
        return diag * x

    replacement = assess_targeted_pseudospectral_connectivity(
        LinearizedOperator(action, action, diag.size), [0.0, 1.0, 2.0],
        spectrum_source="reduced diagonal spectrum", spectrum_complete=False,
        exact_spectrum_points=False, arnoldi_steps=4, operator_norm_scale=2.5,
        anchor_count=3, maximum_sigma_min_evaluations=4,
    )
    diag = jnp.linspace(1.0, 2.0, 48)
    width = {}
    for kind in (np.int8, int, np.int32, np.int64):
        result = estimate_sigma_min_matrix_free(
            LinearizedOperator(action, action, diag.size), 0.1 + 0.2j,
            arnoldi_steps=kind(40), operator_norm_scale=2.0,
        )
        width[kind.__name__] = int(result.operator_applications)
    return {
        "native_origin_replacement": {
            name: getattr(replacement, name)
            for name in ("sigma_min_evaluations", "operator_applications", "origin_propack_operator_applications")
        },
        "arnoldi_integer_widths": width,
    }


def record_tree(args):
    import jax
    import pytest

    from moljax.conditioning import pseudospectra
    from moljax.experimental import pseudospectral_criterion_matrix_free as matrix_free

    jax.config.update("jax_enable_x64", True)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if not Path(matrix_free.__file__).resolve().is_relative_to(Path.cwd()):
        raise RuntimeError("The estimator was imported outside the checked-out tree")
    started = time.monotonic()
    audit = Audit()
    for name in ("estimate_sigma_min_matrix_free", "assess_targeted_pseudospectral_connectivity"):
        audit.wrap(matrix_free, name)
    audit.wrap(matrix_free, "_matrix_free_ritz_values_with_count", lambda result: (*result[:2], result[3]))
    for name in ("estimate_operator_norm", "matrix_free_ritz_values"):
        audit.wrap(matrix_free, name, lambda result: result[:2])
    audit.wrap(pseudospectra, "arnoldi")
    audit.watch_replacements(matrix_free._CachedSigmaEstimator)
    names = read(args.reference)["existing"]["nodes"] if args.reference else None
    existing = Cases(names, audit)
    test_exit = pytest.main(["-q", "-p", "no:cacheprovider", *TEST_FILES], plugins=[existing])
    if names is not None and set(names) != set(existing.collected):
        raise RuntimeError("R4 did not collect every base test")
    archive = archive_replay(audit)
    probes = count_probes()
    additional = Cases()
    regression_exit = pytest.main([
        "-q", "-p", "no:cacheprovider", "--import-mode=importlib",
        "-k", " or ".join(REGRESSIONS),
        *(str(args.tests / f) for f in TEST_FILES if not f.endswith("test_tau_blend_origin_budget.py")),
    ], plugins=[additional])
    write(args.output, {
        "commit": revision, "backend": jax.default_backend(), "wall_seconds": time.monotonic() - started,
        "existing": {"exit": int(test_exit), "nodes": existing.collected, "outcomes": existing.outcomes},
        "archive": archive, "numerical_traces": dict(audit.events), "count_probes": probes,
        "regressions": {"exit": int(regression_exit), "outcomes": additional.outcomes},
    })


def compare_trees(args):
    base = read(args.reference)
    head = read(args.result)
    labels = sorted(base["numerical_traces"].keys() | head["numerical_traces"].keys())
    invariant = {
        label: {
            "equal": base["numerical_traces"].get(label) == head["numerical_traces"].get(label),
            "calls": len(head["numerical_traces"].get(label, [])),
        }
        for label in labels
    }
    changes = []
    cap_after_replacement = []
    for a, b in zip(base["archive"], head["archive"], strict=True):
        if a["paths"] != b["paths"] or a["validation"] != b["validation"]:
            changes.append(b["record"])
        for path, estimate in b["paths"].items():
            evaluations = [event for event in b["evaluations"] if event["path"] == path]
            replacements = [event for event in evaluations if event["replaced_computed"] and not event["capped"]]
            if replacements and estimate["counts"]["sigma_min_evaluations"] >= replacements[0]["limit"]:
                cap_after_replacement.append({"record": b["record"], "path": path})
    passed = (
        base["existing"]["exit"] == head["existing"]["exit"] == head["regressions"]["exit"] == 0
        and not changes and not cap_after_replacement and all(row["equal"] for row in invariant.values())
        and head["count_probes"]["native_origin_replacement"]["sigma_min_evaluations"] == 4
        and head["count_probes"]["native_origin_replacement"]["operator_applications"] == 119
        and head["count_probes"]["arnoldi_integer_widths"]["int8"] == 322
    )
    write(args.output, {
        "status": "pass" if passed else "stop", "run_id": os.environ.get("GITHUB_RUN_ID"),
        "base": base, "head": head, "bit_identity": invariant, "changed_archive_cases": changes,
        "archive_capped_after_replacement": cap_after_replacement,
        "wall_seconds": base["wall_seconds"] + head["wall_seconds"],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("record", "compare"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--result", type=Path)
    parser.add_argument("--tests", type=Path)
    args = parser.parse_args()
    (record_tree if args.mode == "record" else compare_trees)(args)


if __name__ == "__main__":
    main()
