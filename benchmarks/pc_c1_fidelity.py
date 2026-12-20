"""Stage 0 rounding-level fidelity and single-executable checks."""

import hashlib
import itertools
import json
import math

FLOAT_FIELDS = {"t", "h", "h_prev", "error_ratio", "raw_error_ratio", "h_rho"}
SOLVES = {"primary", "auxiliary"}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def first_projection_difference(left, right):
    """Report the full first different row of two projected attempt streams."""
    for index, (a, b) in enumerate(itertools.zip_longest(left, right)):
        if canonical(a) == canonical(b):
            continue
        if a is None or b is None:
            return {"k_star": index, "left": a, "right": b,
                    "differences": [{"field": "<row presence>", "fails_rl": True}]}
        differences = list(field_differences(a, b))
        return {"k_star": a["id"], "left": a, "right": b, "differences": differences}
    return {"k_star": None, "differences": []}


def failure(path, values, present):
    field = path[-1]
    if field.endswith(("_sha256", "_checksum", "_digest", "_hash")):
        return False
    if not all(present):
        return True
    a, b = values
    if len(path) == 1 and field in FLOAT_FIELDS:
        if type(a) not in (int, float) or type(b) not in (int, float):
            return True
        return not math.isclose(a, b, rel_tol=1e-10, abs_tol=0.0)
    if path[0] in SOLVES and len(path) > 1:
        return not (isinstance(a, float) and isinstance(b, float))
    return True


def field_differences(a, b, prefix=()):
    for field in sorted(a.keys() | b.keys()):
        path = (*prefix, field)
        present = (field in a, field in b)
        left, right = a.get(field), b.get(field)
        if isinstance(left, dict) and isinstance(right, dict):
            yield from field_differences(left, right, path)
        elif not all(present) or canonical(left) != canonical(right):
            yield {"field": ".".join(path), "left": left, "right": right,
                   "left_present": present[0], "right_present": present[1],
                   "fails_rl": failure(path, (left, right), present)}


def rounding_level(left, right):
    result = first_projection_difference(left, right)
    if result["k_star"] is None:
        outcome = "identical"
    else:
        outcome = "STOP" if any(item["fails_rl"] for item in result["differences"]) else "rounding realization"
    return result | {"outcome": outcome}


def lower_python_steps(driver, y0, t0, end, dt_values):
    if not dt_values or any(type(dt) is not float for dt in dt_values):
        raise TypeError("each initial step must be a Python float")
    lowerings = [driver.lower(y0, t0, end, dt) for dt in dt_values]
    hashes = [hashlib.sha256(lowered.as_text().encode("utf-8")).hexdigest() for lowered in lowerings]
    return lowerings[0], hashes
