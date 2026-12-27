"""Assess sealed PC-E1 cells and publish a single self-contained summary."""

import math
from bisect import bisect_left


def usable_coordinate(run):
    error = run["epsilon"]
    return error is not None and math.isfinite(error) and error > 0 and run["jvps"] > 0


def unusable_reason(run):
    if not run["complete"]:
        return "incomplete"
    if not run["valid"]:
        return "invalid reference comparison"
    if not usable_coordinate(run):
        return "no log coordinate"
    return None


def estimator_curve(runs):
    if any(not usable_coordinate(run) for run in runs):
        return None
    knots = {}
    for run in sorted(runs, key=lambda row: (row["epsilon"], row["jvps"], float(row["rtol"]))):
        knots.setdefault(run["epsilon"], run)
    return list(knots.values())


def work_ratio(baseline, curve):
    reason = unusable_reason(baseline)
    if reason:
        return None, f"present estimate: {reason}", []
    if not curve:
        return None, "E interpolation brackets unverified", []
    error = baseline["epsilon"]
    if error < curve[0]["epsilon"] or error > curve[-1]["epsilon"]:
        return None, "error outside E's range", []
    index = bisect_left([run["epsilon"] for run in curve], error)
    upper = curve[index]
    points = [upper] if upper["epsilon"] == error else [curve[index - 1], upper]
    names = [run["id"] for run in points]
    for run in points:
        if reason := unusable_reason(run):
            return None, f"E {run['id']}: {reason}", names
    if len(points) == 1:
        return upper["jvps"] / baseline["jvps"], None, names
    lower = points[0]
    scale = lower["epsilon"]
    weight = math.log1p((error - scale) / scale) / math.log1p((upper["epsilon"] - scale) / scale)
    lower_ratio = lower["jvps"] / baseline["jvps"]
    upper_ratio = upper["jvps"] / baseline["jvps"]
    return lower_ratio * (upper_ratio / lower_ratio) ** weight, None, names
