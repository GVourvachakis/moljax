"""Summarise the recorded ghost comparison without rerunning a solve."""

import argparse
import json
from pathlib import Path
from statistics import median, quantiles

LABEL = "Post hoc and descriptive: computed after the run from recorded fields. Not a registered quantity."
RESULTS = Path(__file__).resolve().parent / "results" / "ghost_matched"
SETTINGS = {"K0": 60, "K1": 50}
ARMS = ("S0", "S1", "S2", "S3")
RESIDUAL = "interior_relative_residual"
FIELDS = (RESIDUAL, "interior_relative_forward_error")
INTERIOR_STOP = 1e-6


def describe(values):
    return {"median": median(values), "min": min(values), "max": max(values)}


def describe_ratios(values):
    lo, _, hi = quantiles(values, method="inclusive") if len(values) > 1 else values * 3
    return describe(values) | {"iqr": [lo, hi], "below_one": sum(value < 1 for value in values)}


def summarise(pairs):
    return {
        "systems": len(pairs),
        "exit": {
            arm: {field: describe([arms[arm][field] for _, arms in pairs]) for field in FIELDS}
            for arm in ARMS
        },
        "ratios": {
            f"{arm}/S1": {
                field: describe_ratios([arms[arm][field] / arms["S1"][field] for _, arms in pairs])
                for field in FIELDS
            }
            for arm in ("S3", "S2", "S0")
        },
    }


def cap_check(pairs, cap):
    at_cap = [arms for _, arms in pairs if all(arms[a]["iterations_at_exit"] == cap for a in ("S0", "S1"))]
    return {
        "systems": len(at_cap),
        "fields": {
            field: {
                "exactly_equal": sum(arms["S0"][field] == arms["S1"][field] for arms in at_cap),
                "max_abs_ratio_minus_one": max(
                    (abs(arms["S0"][field] / arms["S1"][field] - 1) for arms in at_cap),
                    default=None,
                ),
            }
            for field in FIELDS
        },
    }


def report(systems):
    settings = {}
    for setting, cap in SETTINGS.items():
        pairs = [(s, {r["arm"]: r for r in s["solves"] if r["setting"] == setting}) for s in systems]
        if any(set(arms) != set(ARMS) for _, arms in pairs):
            raise ValueError(f"{setting} must have one row for each of the four arms per system")
        selected = [(s, arms) for s, arms in pairs if all(arms[a][RESIDUAL] > INTERIOR_STOP for a in ARMS)]
        by_group = {}
        for system, arms in selected:
            by_group.setdefault((system["method"], system["cohort"]), []).append((system, arms))
        recorded = [(s, arms) for s, arms in pairs if not any(r["reached"] for r in arms.values())]
        settings[setting] = {
            "overall": summarise(selected),
            "by_method_cohort": [
                {"method": method, "cohort": cohort, **summarise(rows)}
                for (method, cohort), rows in sorted(by_group.items())
            ],
            "s0_s1_at_cap": cap_check(selected, cap),
            "interior_reached": {
                a: sum(arms[a][RESIDUAL] <= INTERIOR_STOP for _, arms in pairs) for a in ARMS
            },
            "all_arms_reached_interior": sum(
                all(arms[a][RESIDUAL] <= INTERIOR_STOP for a in ARMS) for _, arms in pairs
            ),
            "no_arm_reached_recorded_stop": len(recorded),
        }
        if len(recorded) != len(selected):
            settings[setting]["recorded_stop_comparison"] = {
                "cohorts": {
                    c: sum(s["cohort"] == c for s, _ in recorded)
                    for c in sorted({s["cohort"] for s, _ in recorded})
                },
                "S3/S1": summarise(recorded)["ratios"]["S3/S1"],
            }
    return {
        "label": LABEL,
        "population": "All four recomputed interior relative residuals exceed 1e-6 at exit.",
        "input_systems": len(systems),
        "settings": settings,
    }


def range_text(s):
    return f"{s['median']:.9g} [{s['min']:.9g}, {s['max']:.9g}]"


def ratio_text(s):
    lo, hi = s["iqr"]
    return f"{s['median']:.12g} [{lo:.12g}, {hi:.12g}] [{s['min']:.12g}, {s['max']:.12g}] ({s['below_one']})"


def render(doc):
    output = [LABEL, "", doc["population"]]
    for setting, data in doc["settings"].items():
        groups = [("Overall", data["overall"])]
        groups.extend((f"{g['method'].upper()} {g['cohort']}", g) for g in data["by_method_cohort"])
        output.extend([
            "", f"## {setting}", "",
            "| Group | Systems | Arm | Residual median [range] | Forward error median [range] |",
            "| --- | ---: | --- | ---: | ---: |",
        ])
        for name, group in groups:
            for arm, fields in group["exit"].items():
                output.append(
                    f"| {name} | {group['systems']} | {arm} | "
                    + " | ".join(range_text(fields[field]) for field in FIELDS) + " |"
                )
        output.extend([
            "", "| Group | Systems | Pair | Residual median [IQR] [range] (below 1) | "
            "Forward error median [IQR] [range] (below 1) |",
            "| --- | ---: | --- | ---: | ---: |",
        ])
        for name, group in groups:
            for pair, fields in group["ratios"].items():
                output.append(
                    f"| {name} | {group['systems']} | {pair} | "
                    + " | ".join(ratio_text(fields[field]) for field in FIELDS) + " |"
                )
        check = data["s0_s1_at_cap"]
        output.extend([
            "", f"S0 and S1 both reached the iteration cap on {check['systems']} selected systems.", "",
            "| Field | Exactly equal exits | Maximum absolute deviation of S0/S1 from 1 |",
            "| --- | ---: | ---: |",
        ])
        for field in FIELDS:
            row = check["fields"][field]
            deviation = row["max_abs_ratio_minus_one"]
            output.append(
                f"| {field} | {row['exactly_equal']} | "
                f"{f'{deviation:.9g}' if deviation is not None else '—'} |"
            )
        if "recorded_stop_comparison" in data:
            cmp = data["recorded_stop_comparison"]
            output.extend([
                "", f"Using each arm's recorded stop instead leaves {data['no_arm_reached_recorded_stop']} systems. "
                "S0's stop tests the padded residual.", "",
                "| Pair | Residual median [IQR] [range] (below 1) | Forward error median [IQR] [range] (below 1) |",
                "| --- | ---: | ---: |",
                "| S3/S1 | " + " | ".join(ratio_text(cmp["S3/S1"][field]) for field in FIELDS) + " |",
            ])
    return "\n".join(output) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    source = args.results / "ghost_matched.json"
    doc = report(json.loads(source.read_text())["systems"])
    (args.results / "ghost_matched_posthoc.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    (args.results / "GHOST_MATCHED_POSTHOC.md").write_text(render(doc))


if __name__ == "__main__":
    main()
