"""Follow-up to the Stage 1 summary, section 5: two questions about the step estimates.

1. ``errors``: the early errors of the present estimate (B) and of the cheaper one (E),
   next to the number of steps that each rejects for error before t = 1.
2. ``replay``: the step proposals that the defect form would make on the attempts logged
   by arm E, when the controller carries the defect form's own previous ratio.

Nothing is integrated. ``errors`` reads the published JSON files of Stage 1. ``replay``
reads the attempt streams of arm E (``*/E/attempts.jsonl.gz`` under ``--streams``),
from the trajectory artifacts of Stage 1.
"""

import argparse
import gzip
import json
import math
from pathlib import Path

SAFETY, K_I, K_P, LOW, HIGH, FLOOR = 0.9, 0.7 / 2, 0.4 / 2, 0.2, 5.0, 1e-10
DT_MAX = 1.0
EARLY = (0.25, 0.5, 1.0)
COUNTS = (
    "attempts", "accepted", "undefined", "decisions_that_differ", "ratios_within_3_percent_of_1",
    "steps_that_differ_by_more_than_1_percent", "steps_that_differ_by_more_than_5_percent",
    "zero_estimates", "zero_estimates_with_growth_below_5",
    "zero_estimates_with_growth_below_5_and_previous_ratio_of_e", "factor_below_1_after_a_zero",
)
MAXIMA = ("largest_factor_ratio", "largest_formula_error", "largest_ratio_after_a_zero")
MINIMA = ("smallest_factor_ratio", "nearest_ratio_to_1")


def factor(ratio, previous):
    """Growth factor of ``pid_controller_dt`` for an accepted step (order 2)."""
    r, p = max(ratio, FLOOR), max(previous, FLOOR)
    return min(HIGH, max(LOW, SAFETY * r**-K_I * (p / r) ** K_P))


def replay_run(rows, count, largest, smallest):
    """Compare both estimates over one stream. Each carries its own previous ratio."""
    def high(name, value):
        largest[name] = max(largest[name], value)

    def low(name, value):
        smallest[name] = min(smallest[name], value)

    previous_e = previous_d = 1.0
    after_zero = False
    for row in rows:
        e, d = row["estimate"]["ratio_e"], row["estimate"]["ratio_d"]
        count["attempts"] += 1
        if e is None or d is None:
            count["undefined"] += 1
            continue
        if row["primary"]["converged"] and row["primary"]["finite"]:
            count["decisions_that_differ"] += (e <= 1.0) != (d <= 1.0)
            low("nearest_ratio_to_1", abs(e - 1.0))
            count["ratios_within_3_percent_of_1"] += abs(e - 1.0) <= 0.03
        if not row["accepted"]:
            continue
        count["accepted"] += 1
        zero = row["estimate"]["zero_estimate"]
        with_e, with_d = factor(e, previous_e), factor(d, previous_d)
        high("largest_formula_error",
             abs(min(DT_MAX, row["h"] * with_e) / row["proposal"]["controller"] - 1.0))
        if zero:
            count["zero_estimates"] += 1
            count["zero_estimates_with_growth_below_5"] += with_d < HIGH
            count["zero_estimates_with_growth_below_5_and_previous_ratio_of_e"] += (
                factor(d, previous_e) < HIGH)
        else:
            change = with_d / with_e
            high("largest_factor_ratio", change)
            low("smallest_factor_ratio", change)
            count["steps_that_differ_by_more_than_1_percent"] += abs(change - 1.0) > 0.01
            count["steps_that_differ_by_more_than_5_percent"] += abs(change - 1.0) > 0.05
        if after_zero:
            high("largest_ratio_after_a_zero", e)
            count["factor_below_1_after_a_zero"] += with_e < 1.0
        after_zero = zero
        previous_e, previous_d = e, d


def group_of(name):
    """(set, method, rtol) from the name of an artifact folder."""
    key = name.split("trajectory-", 1)[1]
    control = not key.startswith(("64-", "128-"))
    method = "bdf2" if "-bdf2-" in key else "cn"
    rtol = "1e-6" if "1e-06" in key else "1e-4"
    return ("controls" if control else "schnakenberg", method, rtol)


def replay(streams):
    groups = {}
    for path in sorted(streams.glob("*/E/attempts.jsonl.gz")):
        name = "/".join(group_of(path.parents[1].name))
        group = groups.setdefault(name, (
            {"runs": 0, **dict.fromkeys(COUNTS, 0)}, dict.fromkeys(MAXIMA, 0.0),
            dict.fromkeys(MINIMA, math.inf)))
        group[0]["runs"] += 1
        with gzip.open(path, "rt") as source:
            replay_run((json.loads(line) for line in source), *group)
    return {name: {**count, **largest, **smallest} for name, (count, largest, smallest) in groups.items()}


def errors(pilot, folder):
    estimator = json.loads((folder / "estimator_arm.json").read_text())
    points = [point for source in (pilot, folder)
              for point in json.loads((source / "accuracy.json").read_text())["points"]]
    realizations = json.loads((folder / "realizations.json").read_text())
    rejected = {}
    for run in estimator["runs"]:
        if run["arm"] in ("B", "E") and "early_E" in run.get("counts", {}):
            rejected.setdefault(run["cell"], {}).setdefault(run["arm"], []).append(run["counts"]["early_E"])
    absolute = {}
    for point in points:
        if point["arm"] == "E" and point["target"] in EARLY and point.get("e_A") is not None:
            absolute[point["cell"], point["target"], point["field"]] = (
                point["e_A"] / point["e_A_over_e_B"], point["e_A"])
    rows = {}
    for item in realizations["reference"]:
        if item["arm"] != "E" or item["target"] not in EARLY or item["cell"] not in rejected:
            continue
        cell, target, field = item["cell"], item["target"], item["field"]
        if "B" not in rejected[cell] or "E" not in rejected[cell]:
            continue
        row = rows.setdefault(cell, {"rejected_B": sorted(set(rejected[cell]["B"])),
                                     "rejected_E": sorted(set(rejected[cell]["E"])), "times": {}})
        entry = row["times"].setdefault(str(target), {})
        pair = absolute.get((cell, target, field))
        entry[field] = {"error_B": pair and pair[0], "error_E": pair and pair[1],
                        "ratio_minimum": item["minimum"], "ratio_maximum": item["maximum"]}
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--published", type=Path, required=True, help="Stage 1 result folder (holds 1b/)")
    parser.add_argument("--streams", type=Path, required=True, help="extracted trajectory artifacts")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {"errors": errors(args.published, args.published / "1b"), "replay": replay(args.streams)}
    args.output.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
