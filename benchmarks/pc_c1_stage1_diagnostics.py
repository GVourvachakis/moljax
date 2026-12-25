"""Descriptive S1-A2 summaries from already sealed attempt streams."""

import math
import re
from collections import defaultdict

import numpy as np

from benchmarks.pc_c1_stage1_analysis import table
from benchmarks.pc_c1_stage1_estimator import zero_followups
from benchmarks.pc_c1_stage1_plan import write_json
from benchmarks.pc_c1_stage1_verdict import COST
from moljax.core.dt_policy import PIDParams

THRESHOLD = 1 + math.sqrt(2)


def step_ratios(rows):
    count = high = streak = longest = 0
    best, total = -math.inf, 0.0
    start = end = best_start = best_length = None
    for row in rows:
        if not row["accepted"] or row["stage"] != "bdf2":
            continue
        omega = row["h"] / row["h_prev"]
        large = omega >= THRESHOLD
        high += large
        streak = streak + 1 if large else 0
        longest = max(longest, streak)
        if count == 0 or total < 0:
            total, start, end = 0.0, row["t"], 0
        total += math.log(omega * omega / (1 + 2 * omega))
        end += 1
        if total > best:
            best, best_start, best_length = total, start, end
        count += 1
    try:
        product = math.exp(best) if count else None
    except OverflowError:
        product = "Infinity"
    return dict(steps=count, at_or_above=high, share=high/count if count else None,
                longest_run=longest, maximum=product, log_maximum=best if count else None,
                window_start=best_start, window_length=best_length)


def spread(values):
    defined = [x for x in values if x is not None]
    return dict(defined=len(defined), minimum=min(defined) if len(defined) >= 2 else None,
                maximum=max(defined) if len(defined) >= 2 else None)


def baseline_spreads(replicates):
    groups = defaultdict(list)
    for row in replicates:
        part = re.sub(r"-r\d+(?=-|$)", "", row["job"], count=1)
        if row.get("complete_B", row["complete"]):
            groups[part].append(row["jvps_B"])
        else:
            groups[part].append(None)
    out = {}
    for part, values in groups.items():
        stats = spread(values)
        lo, hi = stats["minimum"], stats["maximum"]
        out[part] = stats | {"max_over_min": hi / lo if lo is not None and lo > 0 else None}
    return out


def disagreement(replicates):
    base = next((r["r"] for r in replicates if r["replicate"] == 0), None)
    others = [r["r"] for r in replicates if r["replicate"] != 0 and r["r"] is not None]
    return None if base is None or not others else any((r > COST) != (base > COST) for r in others)


def reference_spreads(points):
    groups = defaultdict(list)
    for p in points:
        key = (p["cell"], p["arm"], p["target"], p["field"])
        groups[key].append({"replicate": p.get("replicate", 0), "ratio": p["E_A_over_E_B"], "job": p["job"]})
    return [
        dict(cell=k[0], arm=k[1], target=k[2], field=k[3], records=rows,
             **spread([r["ratio"] for r in rows]))
        for k, rows in sorted(groups.items())
    ]


def holds_up(nk, rows, control, *, omitted=False):
    ours = [row for row in rows if row["cell"]["nk"] == nk and row["arm"] == "E"]
    if omitted or not ours:
        failures = ["accuracy failure"] if any(row["accuracy"] == "FAIL" for row in ours) else []
        return {
            "outcome": "does not hold up" if failures else "not assessed",
            "failures": failures, "missing": ["E omitted or unavailable"],
        }
    failures, missing = [], []
    if any(row["accuracy"] == "FAIL" for row in ours):
        failures.append("accuracy failure")
    if any(row["work"] == "Cost" for row in ours):
        failures.append("work cost")
    if any(row["work"] == "Unassessable" for row in ours):
        missing.append("work unassessable")
    elif not any(row["work"] == "Saving" for row in ours):
        failures.append("no saving")
    for row in ours:
        if row["cell"]["size"] == 64 and row["work"] == "Saving":
            reference_limited = (row.get("accuracy_record") or {}).get("reference_limited", False)
            if reference_limited and row["accuracy"] in {"PASS-B′", "NOT ASSESSED", "INCONCLUSIVE"}:
                missing.append(f'{row["cell"]["key"]}: reference not resolved')
            elif row["accuracy"] == "NOT ASSESSED" and not all(r["complete"] for r in row["replicates"]):
                missing.append(f'{row["cell"]["key"]}: accuracy unavailable')
            elif row["accuracy"] not in ("PASS-R", "PASS-M"):
                failures.append(f'{row["cell"]["key"]}: accuracy is {row["accuracy"]}')
    outcome = (control or {}).get("outcome", "not assessed")
    if outcome == "not met":
        failures.append("control condition 3")
    elif outcome == "not assessed":
        missing.append("control condition 3")
    label = "does not hold up" if failures else "not assessed" if missing else "holds up"
    return dict(outcome=label, failures=failures, missing=missing)


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def quotient(a, b):
    if finite(a) and finite(b) and a >= 0 and b > 0:
        q = a / b
        return q if math.isfinite(q) else None
    return None


def distribution(values):
    defined = [value for value in values if value is not None]
    q = np.percentile(defined, (25, 50, 75)).tolist() if defined else [None] * 3
    return dict(defined=len(defined), missing=len(values) - len(defined), q25=q[0], median=q[1], q75=q[2])


def diagnostic_values(rows, cell):
    phase = defaultdict(lambda: defaultdict(list))
    counts = dict(S_P=0, S_A=0, N=0, early_E=0, early_E_fh_pass=0)
    pid = PIDParams(rtol=cell["rtol"], atol=0.01 * cell["rtol"])
    previous = 1.0
    for row in rows:
        p = row["primary"]
        if not row["accepted"]:
            if not p["converged"] or not p["finite"]:
                counts["S_P"] += 1
            elif (a := row["auxiliary"]) is not None and (not a["converged"] or not a["finite"]):
                counts["S_A"] += 1
            counts["N"] += row["cause"] == "N"
        early = row["t"] < 1
        counts["early_E"] += early and row["cause"] == "E"
        if "estimate" not in row:
            continue
        es = row["estimate"]
        values = phase["early" if early else "settled"]
        e, d, fh, fm = (es[f"ratio_{name}"] for name in ("e", "d", "fh", "fm"))
        for name, value in (("fh_over_e", fh), ("fm_over_e", fm), ("d_over_e", d)):
            values[name].append(quotient(value, e))
        finite_pair = finite(e) and finite(fh)
        values["filter_e_rejects"].append(int(e > 1 >= fh) if finite_pair else None)
        values["filter_fh_rejects"].append(int(fh > 1 >= e) if finite_pair else None)
        c = 1 if row["stage"] == "bdf2" else 2
        bound = c * es["r_int"] / (pid.atol * math.sqrt(2) * cell["size"]) if finite(es["r_int"]) else None
        values["discrepancy_over_bound"].append(quotient(abs(e-d) if finite(e) and finite(d) else None, bound))
        omega = row["h"] / row["h_prev"]
        if cell["method"] == "cn" and es["r_int_prev"] is not None:
            v = es["r_int_prev"]
            values["cn_residual_term"].append(quotient(2 * omega * v if finite(v) else None, es["e_int_norm"]))
        values["padded_over_interior"].append(quotient(p["final_res_norm"], es["r_int"]))
        if early and row["cause"] == "E" and finite(fh) and fh <= 1:
            counts["early_E_fh_pass"] += 1
        if row["accepted"]:
            if es["zero_estimate"]:
                factor = proposal = None
                if finite(d):
                    error = max(d, 1e-10)
                    raw = pid.safety * (1 / error) ** (pid.kI/2) * (max(previous, 1e-10) / error) ** (pid.kP/2)
                    factor = min(pid.max_factor, max(pid.min_factor, raw))
                    proposal = min(pid.dt_max, max(pid.dt_min, row["h"] * factor)) / row["h"]
                values["defect_zero"].append(d if finite(d) else None)
                values["defect_factor"].append(factor)
                values["defect_below_max"].append(int(factor < pid.max_factor) if factor is not None else None)
                values["defect_proposal_ratio"].append(proposal)
            previous = row["error_ratio"]
    return counts, dict(phase)


def describe(groups):
    output = {}
    for phase, values in groups.items():
        output[phase] = {}
        for label, sequence in values.items():
            item = distribution(sequence)
            if label in ("filter_e_rejects", "filter_fh_rejects", "defect_below_max"):
                item["count"] = sum(x for x in sequence if x is not None)
            if label == "discrepancy_over_bound":
                item["maximum"] = max((x for x in sequence if x is not None), default=None)
            output[phase][label] = item
    return output


def report_estimator(output, pairs, pilot, controls, work, refs, omitted):
    from benchmarks.pc_c1_run import read_rows

    pooled = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    records, ratios = [], []
    if pilot is not None:
        previous = pilot / "estimator_arm.json"
        if previous.is_file():
            from benchmarks.pc_c1_stage1_plan import read_json

            saved = read_json(previous)
            records.extend(saved["runs"])
            ratios.extend(read_json(pilot / "step_ratio.json")["runs"])
            for cell, phases in saved["pooled_values"].items():
                for phase, fields in phases.items():
                    for label, values in fields.items():
                        pooled[cell][phase][label].extend(values)
    references = defaultdict(list)
    for row in refs:
        if row["arm"] == "E" and row["target"] in (0.25, 0.5, 1.0):
            for point in row["records"]:
                references[point["job"]].append(point | {"target": row["target"], "field": row["field"]})
    controls_by_job = {r["job"]: r for r in controls if r["arm"] == "E"}

    for job, directory in pairs:
        cell = job["cell"]
        reports = {}
        for arm in job["order"]:
            if arm == "fidelity":
                continue
            path = directory / arm / "attempts.jsonl.gz"
            identity = dict(job=job["id"], cell=cell["key"], replicate=job["replicate"], arm=arm)
            if not path.is_file():
                if cell["method"] == "bdf2":
                    ratios.append(identity | {"diagnostic": None})
                continue
            counts, diagnostics = diagnostic_values(read_rows(path), cell)
            artifact = job["runs"][arm].get("stream_sha256")
            report = identity | dict(counts=counts, stream_sha256=artifact, diagnostics=describe(diagnostics))
            if arm == "E":
                for phase, fields in diagnostics.items():
                    for label, values in fields.items():
                        pooled[cell["key"]][phase][label].extend(values)
                report["zero_estimate"] = zero_followups(read_rows(path))
                report["early_reference_ratios"] = references.get(job["id"], [])
                if job["id"] in controls_by_job:
                    report["endpoint_reference_ratios"] = controls_by_job[job["id"]]["reference_ratios"]
            reports[arm] = report
            if cell["method"] == "bdf2":
                ratios.append(identity | {"diagnostic": step_ratios(read_rows(path))})
        if "E" in reports and "B" in reports:
            reports["E"]["matched_B_early_E"] = reports["B"]["counts"]["early_E"]
        records.extend(reports.values())
    condition = {}
    if work is not None:
        from benchmarks.pc_c1_stage1_verdict import condition_three

        control = condition_three([r for r in controls if r["arm"] == "E" and r["replicate"] == 0])
        condition = {nk: holds_up(nk, work, control, omitted=omitted) for nk in ("K0", "K1")}
    report = {"runs": records, "pooled": {key: describe(values) for key, values in pooled.items()},
              "summary": condition}
    if pilot is None:
        report["pooled_values"] = pooled
    write_json(output / "estimator_arm.json", report)
    write_json(output / "step_ratio.json", {"runs": ratios})
    write_json(output / "realizations.json", {"reference": refs, "work": work, "controls": controls})


def spread_table(rows):
    return table(("Cell", "Arm", "Defined work ratios", "Min", "Max", "B max/min by part"), (
        (row["cell"]["key"], row["arm"], row["spread"]["defined"], row["spread"]["minimum"],
         row["spread"]["maximum"], {part: s["max_over_min"] for part, s in row["baseline_spread"].items()})
        for row in rows
    ))
