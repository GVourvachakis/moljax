"""S1-A1 decision rules on already measured and paired quantities."""

import math
from statistics import median

from benchmarks.pc_c1_stage1_plan import CAPS, METHODS, TOLERANCES, cell_key

SAVING = 0.85
COST = 1 / SAVING


def ratio(a, b):
    return a / b if a is not None and b is not None and b > 0 else None


def finite_values(*values):
    return all(value is not None and math.isfinite(value) for value in values)


def reference_resolved(increments, baseline, *, finest=8):
    first, middle, last = (increments.get(f"e{level}") for level in range(finest - 3, finest))
    return (
        finite_values(first, middle, last, baseline)
        and first > middle > last
        and middle >= 2 * last
        and last <= baseline / 10
    )


def point_test(target, candidate, baseline, at_candidate, at_baseline, guard, *, finest=8):
    tau = 1.38 if target == 2.0 else 1.21
    reference_valid = (
        finite_values(candidate, baseline)
        and reference_resolved(at_candidate, baseline, finest=finest)
        and reference_resolved(at_baseline, baseline, finest=finest)
    )
    if reference_valid:
        test, passed = "reference", candidate <= tau * baseline
    elif guard and guard["valid"]:
        test, passed = "B-prime", guard["d_A"] <= 2 * guard["m"]
    else:
        test, passed = None, None
    return {
        "target": target, "E_A": candidate, "E_B": baseline, "E_A_over_E_B": ratio(candidate, baseline),
        "increments_at_A": at_candidate, "increments_at_B": at_baseline,
        "tau": tau, "guard": guard, "test": test, "passed": passed,
    }


def accuracy_outcome(points):
    valid = [point for point in points if point["test"] is not None]
    references = sum(point["test"] == "reference" for point in valid)
    if any(not point["passed"] for point in valid):
        label = "FAIL"
    elif len(valid) == 8:
        label = {0: "PASS-B′", 8: "PASS-R"}.get(references, "PASS-M")
    else:
        label = "INCONCLUSIVE" if valid else "NOT ASSESSED"
    return {"verdict": label, "valid_points": len(valid), "reference_valid_points": references}


def pre_bind(snapshot_time, bind_time):
    return snapshot_time is not None and (bind_time is None or snapshot_time <= bind_time)


def control_outcome(arm, baseline, fields):
    fields = {
        name: values | {
            "valid": (
                finite_values(values["e2"], values["e3"], values["E_B"], values["E_A"])
                and values["e2"] >= 2 * values["e3"]
                and values["e3"] <= values["E_B"] / 10
            )
        }
        for name, values in fields.items()
    }
    for values in fields.values():
        values["failed"] = values["valid"] and values["E_A"] > 1.21 * values["E_B"]
    complete = arm["complete"] and baseline["complete"]
    r = ratio(arm["jvps"], baseline["jvps"]) if complete else None
    inert = arm["bind_count"] == 0
    failed = any(values["failed"] for values in fields.values())
    if not complete:
        label = "INCOMPLETE"
    elif r is None:
        label = "WORK NOT ASSESSED"
    elif r > COST:
        label = "LOSS"
    elif inert:
        label = "NO LOSS (inert)"
    elif failed:
        label = "LOSS"
    elif all(values["valid"] for values in fields.values()):
        label = "NO LOSS"
    else:
        label = "NO WORK LOSS, ACCURACY NOT ASSESSED"
    return {
        "verdict": label, "r": r, "work_limit": COST, "tau": 1.21,
        "A_complete": arm["complete"], "B_complete": baseline["complete"],
        "JVP_A": arm["jvps"], "JVP_B": baseline["jvps"], "bind_count": arm["bind_count"],
        "fields": fields, "design_warning": label == "NO LOSS (inert)" and failed,
    }


def condition_three(rows):
    verdicts = [row["verdict"] for row in rows]
    if "LOSS" in verdicts:
        outcome = "not met"
    elif len(verdicts) != 6 or any(v in {"INCOMPLETE", "WORK NOT ASSESSED"} for v in verdicts):
        outcome = "not assessed"
    elif "NO WORK LOSS, ACCURACY NOT ASSESSED" in verdicts:
        outcome = "partly met"
    else:
        outcome = "met"
    return {"outcome": outcome, "verdicts": verdicts}


def choose_cap(cells):
    eligibility = {}
    for cap, dt in CAPS.items():
        reasons = []
        ratios = []
        saving = False
        for key, arms in cells.items():
            row = arms.get(cap)
            if row is None:
                reasons.append({"cell": key, "reason": "Unassessable"})
                continue
            saving |= row["work"] == "Saving"
            if row["work"] not in {"Saving", "Within noise"}:
                reasons.append({"cell": key, "reason": row["work"]})
            if row["accuracy"] == "FAIL":
                reasons.append({"cell": key, "reason": "FAIL"})
            ratios.extend(row["replicates"])
        if not saving:
            reasons.append({"reason": "no Saving"})
        eligible = not reasons
        eligibility[cap] = {
            "eligible": eligible, "reasons": reasons, "dt_max": dt, "ratios": ratios,
            "selection_median": median(row["r"] for row in ratios) if eligible else None,
        }
    chosen = min(
        (cap for cap, row in eligibility.items() if row["eligible"]),
        key=lambda cap: (eligibility[cap]["selection_median"], -CAPS[cap]),
        default=None,
    )
    return {"C_star": chosen, "eligibility": eligibility}


def same_gain(ratios):
    if len(ratios) < 2 or any(value is None for value in ratios):
        return "unassessable"
    if all(value <= SAVING for value in ratios):
        return "M better"
    if all(value >= COST for value in ratios):
        return "C* better"
    return "same gain"


def comparison(arm, cap, expected_replicates):
    pairs = []
    left, right = ({r["replicate"]: r for r in row["replicates"]} for row in (arm, cap))
    for k in expected_replicates:
        a, b = left.get(k, {}), right.get(k, {})
        value = ratio(a.get("jvps"), b.get("jvps")) if a.get("complete") and b.get("complete") else None
        pairs.append({
            "replicate": k, "q_k": value, "arm": a, "cap": b,
            "split_half": bool(a and b and a["job"] != b["job"]),
        })
    return {"outcome": same_gain([row["q_k"] for row in pairs]), "pairs": pairs, "accuracy": arm["accuracy"]}


def cap_comparison(cells, cap, arm_name):
    rows = {}
    for key, arms in cells.items():
        default = {"replicates": [], "work": "Unassessable", "accuracy": "NOT ASSESSED"}
        arm, fixed = arms.get(arm_name, default), arms[cap]
        if any(row["work"] == "Saving" and row["accuracy"] != "FAIL" for row in (arm, fixed)):
            rows[key] = comparison(arm, fixed, [row["replicate"] for row in fixed["replicates"]])
    better = [row for row in rows.values() if row["outcome"] == "M better"]
    prefer_memory = (
        2 * len(better) > len(rows)
        and all(row["outcome"] != "C* better" for row in rows.values())
        and all(row["accuracy"] in {"PASS-R", "PASS-M"} for row in better)
    )
    recommendation = (arm_name if prefer_memory else cap) if rows else None
    return {"cells": rows, "recommendation": recommendation, "assessable": bool(rows)}


def deferred_cells(nk, chosen):
    return [
        {"cell": cell_key(128, 42, method, tolerance, nk), "replicates": [0, 1, 2], "arm": chosen}
        for method in METHODS for tolerance in TOLERANCES if chosen is not None
    ]
