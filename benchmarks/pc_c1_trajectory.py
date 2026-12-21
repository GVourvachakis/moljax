"""Report-only trajectory comparison for PC-C1 A4."""

import itertools
from collections import Counter

from benchmarks.pc_c1_fidelity import canonical

TRAJECTORY_FIELDS = ("id", "stage", "accepted", "cause", "status", "terminal_status", "t", "h")


def flatten(record, prefix=""):
    for name, value in record.items():
        field = f"{prefix}.{name}" if prefix else name
        if isinstance(value, dict):
            yield from flatten(value, field)
        else:
            yield field, value


def compare_trajectories(left, right, left_endpoint=None, right_endpoint=None):
    """Compare projected rows exactly on A4's trajectory fields and endpoint."""
    fields = Counter()
    float_maximum = {}
    differing = accepted = left_converged = right_converged = both_converged = 0

    def divergence(attempt, differences):
        return {"outcome": "different realization", "first_divergence": {
            "attempt": attempt, "fields": differences,
        }}

    for index, (a, b) in enumerate(itertools.zip_longest(left, right)):
        if a is None or b is None:
            present = a if a is not None else b
            return divergence(present.get("id", index), [
                {"field": "<row presence>", "left": a is not None, "right": b is not None},
            ])
        differences = [
            {"field": key, "left": a[key], "right": b[key]}
            for key in TRAJECTORY_FIELDS if canonical(a[key]) != canonical(b[key])
        ]
        if differences:
            return divergence(a["id"], differences)

        row_a, row_b = dict(flatten(a)), dict(flatten(b))
        changed = False
        for key in row_a.keys() | row_b.keys():
            x, y = row_a.get(key), row_b.get(key)
            if isinstance(x, float) and isinstance(y, float):
                scale = max(abs(x), abs(y))
                relative = abs(x - y) / scale if scale else 0.0
                float_maximum[key] = max(float_maximum.get(key, 0.0), relative)
            if key not in row_a or key not in row_b or canonical(x) != canonical(y):
                fields[key] += 1
                changed = True
        if changed:
            differing += 1
            accepted += a["accepted"]
            conv_a = all(a[role]["converged"] for role in ("primary", "auxiliary"))
            conv_b = all(b[role]["converged"] for role in ("primary", "auxiliary"))
            left_converged += conv_a
            right_converged += conv_b
            both_converged += conv_a and conv_b

    compared = left_endpoint is not None and right_endpoint is not None
    if compared and left_endpoint != right_endpoint:
        return divergence(None, [{"field": "endpoint_sha256", "left": left_endpoint, "right": right_endpoint}])
    return {
        "outcome": "same trajectory", "endpoint_compared": compared,
        "differing_rows": differing, "fields": dict(fields), "float_max_relative_difference": float_maximum,
        "accepted_differing_rows": accepted, "both_solves_converged_differing_rows": both_converged,
        "both_solves_converged_left": left_converged, "both_solves_converged_right": right_converged,
    }
