"""Registered S0.7 comparisons, decision labels and report tables."""

from collections import Counter, defaultdict
from math import log2

from benchmarks.pc_c1_alignment import compare
from benchmarks.pc_c1_problem import FIELDS
from benchmarks.pc_c1_run import read_rows, sha

METRICS = ("raw", "aligned")
TOLERANCE_LABELS = {1e-4: "1e-4", 1e-6: "1e-6"}
REFERENCE_TIMES = (0.25, 0.5, 1.0, 2.0, 5.0)
RESOLUTION_TIMES = REFERENCE_TIMES[:-1]
RELATIVE_BINS = ("≤ 1e-15", "≤ 1e-12", "≤ 1e-6", "> 1e-6")


def ladder_at(levels):
    pairs = [compare(fine, coarse) for coarse, fine in zip(levels[:-1], levels[1:], strict=True)]
    orders = [{
        metric: {
            f: log2(before[metric][f] / after[metric][f]) if before[metric][f] and after[metric][f] else None
            for f in FIELDS
        }
        for metric in METRICS
    } for before, after in zip(pairs[:-1], pairs[1:], strict=True)]
    return {"indicators": pairs, "orders": orders}


def translation_decision(settled):
    checks = [
        row | {"passed": {f: row["aligned"][f] <= row["raw"][f] / 100 for f in FIELDS}}
        for row in settled
    ]
    holds = all(all(row["passed"].values()) for row in checks)
    return {"holds": holds, "metric": "aligned" if holds else "raw", "checks": checks}


def resolution_decision(ladder, wave2_errors, metric):
    by_target = defaultdict(list)
    for row in wave2_errors:
        by_target[row["size"], row["seed"], row["target"]].append(row)
    checks = []
    resolved = {(row["size"], row["seed"]): [] for row in ladder}
    for row in ladder:
        if row["target"] not in RESOLUTION_TIMES:
            continue
        key = row["size"], row["seed"], row["target"]
        runs = by_target[key]
        indicator = row["indicators"][3][metric]
        smallest = {f: min(run[metric][f] for run in runs) for f in FIELDS}
        passed = {f: indicator[f] <= smallest[f] / 10 for f in FIELDS}
        ok = all(passed.values())
        if ok:
            resolved[key[:2]].append(row["target"])
        checks.append({
            "size": row["size"], "seed": row["seed"], "target": row["target"],
            "wave2_runs": len(runs), "e3": indicator, "smallest_b_error": smallest,
            "passed": passed, "resolved": ok,
        })
    branch = "reference-based" if all(len(times) >= 2 for times in resolved.values()) else "reference-free"
    return {
        "metric": metric, "branch": branch, "checks": checks,
        "resolved_times": [
            {"size": size, "seed": seed, "targets": times} for (size, seed), times in sorted(resolved.items())
        ],
    }


def yardstick_ranges(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["cell"], row["target"]].append(row)
    result = []
    for (cell, target), values in sorted(groups.items()):
        span = {}
        for metric in METRICS:
            span[metric] = {}
            for f in FIELDS:
                errors = [row[metric][f] for row in values]
                low, high = min(errors), max(errors)
                span[metric][f] = {"min": low, "max": high, "max_over_min": high / low if low else None}
        result.append({"cell": cell, "target": target, "realizations": len(values), **span})
    return result


def error_bin(value):
    for limit, label in zip((1e-15, 1e-12, 1e-6), RELATIVE_BINS[:3], strict=True):
        if value <= limit:
            return label
    return RELATIVE_BINS[-1]


def pre_hook_report(stage, fidelity):
    outcome = ("accepted", "rejected")
    previous = ("first attempt", *outcome)
    counts = Counter({(a, b, label): 0 for a in outcome for b in previous for label in RELATIVE_BINS})
    by_stream = {}
    for key, differences in fidelity["pre_hook_differences"].items():
        case, name = key.split("/")
        record = fidelity["cells"][case]["records"][name]
        method, tolerance = record["cell"]["method"], record["cell"]["rtol"]
        artifact = f"pc-c1-a4-cell-{method}-{TOLERANCE_LABELS[tolerance]}"
        stream = stage / "streams" / artifact / name / "attempts.jsonl.gz"
        if sha(stream) != record["stream_sha256"]:
            raise ValueError(f"{key} does not match the recorded attempt stream")

        pending = {entry["attempt"]: entry for entry in differences}
        if len(pending) != len(differences):
            raise ValueError(f"{key} has duplicate mismatch IDs")
        prev = "first attempt"
        for index, row in enumerate(read_rows(stream)):
            if row["id"] != index:
                raise ValueError(f"{key} attempt IDs are not consecutive")
            accepted = "accepted" if row["accepted"] else "rejected"
            if entry := pending.pop(index, None):
                logged = row["proposal"]["pre_hook"]
                if entry["field"] != "proposal.pre_hook" or entry["logged"] != logged:
                    raise ValueError(f"{key} mismatch entry disagrees with row {index}")
                relative = abs(logged - entry["reconstructed"]) / abs(logged)
                counts[accepted, prev, error_bin(relative)] += 1
            prev = accepted
        if pending or len(differences) != fidelity["pre_hook_comparison"][key]["mismatches"]:
            raise ValueError(f"{key} does not account for its recorded mismatches")
        by_stream[key] = len(differences)
    if sum(counts.values()) != 3348:
        raise ValueError("the pre-hook cross-tab does not account for all 3,348 mismatches")
    return {
        "total": sum(counts.values()), "by_stream": by_stream,
        "cross_tab": [
            {"outcome": a, "previous": b, "size_bin": label, "count": n}
            for (a, b, label), n in counts.items()
        ],
    }


def table(columns, rows):
    return "\n".join([
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
        *("| " + " | ".join(map(str, row)) + " |" for row in rows),
    ])


def value(number):
    return "—" if number is None else f"{number:.9g}"


def pair(fields):
    return " / ".join(value(fields[name]) for name in FIELDS)


def row_label(row):
    return row["size"], row["seed"], f"{row['target']:g}"


def errors_table(rows):
    return table(("Run", "Source", "Target", "Actual t", "Raw u / v", "Aligned u / v", "‖s‖"), (
        (row["cell"], row["source"], f"{row['target']:g}", value(row["time"]),
         pair(row["raw"]), pair(row["aligned"]), value(row["shift_norm"]))
        for row in rows
    ))


def render_report(result):
    rt, rref = result["R-T"], result["R-ref"]
    sections = [
        "## S0.7 reference adequacy under A5 revision 1",
        f"R-T {'passed' if rt['holds'] else 'failed'}. Metric M is **{rt['metric']}**. "
        f"R-ref selected the **{rref['branch']}** branch.",
        "### Reference ladder",
        table(("N", "Seed", "Target", "Pair", "Raw u / v", "Aligned u / v", "‖s‖", "Raw p u / v", "Aligned p u / v"), (
            (*row_label(row), f"L{k}–L{k + 1}", pair(entry["raw"]), pair(entry["aligned"]),
             value(entry["shift_norm"]), pair(row["orders"][k]["raw"]) if k < len(row["orders"]) else "—",
             pair(row["orders"][k]["aligned"]) if k < len(row["orders"]) else "—")
            for row in result["ladder"] for k, entry in enumerate(row["indicators"])
        )),
        "### R-T at the settled times",
        table(("N", "Seed", "Target", "L0–L1 raw u / v", "Aligned u / v", "‖s‖", "Pass u", "Pass v"), (
            (*row_label(row), pair(row["raw"]), pair(row["aligned"]), value(row["shift_norm"]),
             *(row["passed"][f] for f in FIELDS))
            for row in rt["checks"]
        )),
        "### Wave-2 B errors against L4",
        errors_table(result["wave2_errors"]),
        "### R-ref at the early targets",
        table(("N", "Seed", "Target", "Wave-2 runs", "e3 u / v", "Smallest B error u / v", "Pass u", "Pass v",
               "Resolves"), (
            (*row_label(row), row["wave2_runs"], pair(row["e3"]), pair(row["smallest_b_error"]),
             *(row["passed"][f] for f in FIELDS), row["resolved"])
            for row in rref["checks"]
        )),
        "### Yardstick realizations",
        errors_table(result["yardstick_errors"]),
        "### Yardstick ranges",
        table(("Cell", "Target", "Realizations", "Metric", "Field", "Minimum", "Maximum", "Max/min"), (
            (row["cell"], f"{row['target']:g}", row["realizations"], metric, f,
             *(value(row[metric][f][key]) for key in ("min", "max", "max_over_min")))
            for row in result["yardstick_ranges"] for metric in METRICS for f in FIELDS
        )),
        "### S0.7 host flags",
        table(("Job", "CPU", "avx2", "avx512f", "avx512dq", "avx512vl", "fma"), (
            (job, row["cpu_model"], *(row["flags"][flag] for flag in ("avx2", "avx512f", "avx512dq", "avx512vl", "fma")))
            for job, row in sorted(result["hosts"].items())
        )),
        "### Pre-hook mismatches",
        table(("Producing outcome", "Previous outcome", "Relative-size bin", "Count"), (
            (row["outcome"], row["previous"], row["size_bin"], row["count"])
            for row in result["pre_hook"]["cross_tab"]
        )),
    ]
    return "\n\n".join(sections) + "\n"
