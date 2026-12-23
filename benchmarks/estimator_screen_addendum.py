"""Summarise the frozen Stage 0 streams using the first screen's populations."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
STREAM_ROOT = ROOT / "benchmarks/results/pc_c1/stage0/streams"
OUTPUT = ROOT / "benchmarks/results/estimator_screen"
LABEL = (
    "Post hoc addendum, specified after reading the first screen. Descriptive: "
    "counterfactual acceptances would change the trajectories. Not evidence for any rule."
)
POPULATIONS = (
    "BDF2 excludes start-up. CN starts after the first acceptance. S_aux is an attempt "
    "with cause S and a converged primary solve whose auxiliary solve is unconverged "
    "or non-finite. Pooling counts the logged attempts from every stream, including repeats."
)
CANDIDATES = {"bdf2": ("bdf2_pred", "s"), "cn": ("ee_raw", "ab2", "ab2/6", "ab2_vs")}
RATIO_CANDIDATES = {"s", "ee_raw", "ab2/6", "ab2_vs"}
CELL_FIELDS = ("n", "seed", "method", "rtol", "nk")


class Attempt(NamedTuple):
    accepted: bool
    time: float
    error: float | None
    newton_zero: bool
    candidates: tuple


def defined_number(value):
    if value is None:
        return None
    number = float(value)
    return None if math.isnan(number) else number


def candidates(row, method):
    h = float(row["h"])
    previous = float(row["h_prev"])
    if not (math.isfinite(h) and math.isfinite(previous) and h > 0 and previous > 0):
        raise ValueError(f"Invalid step pair at attempt {row['id']}: {h}, {previous}")
    shadow = row["shadow"]
    if method == "bdf2":
        prediction = defined_number(shadow["bdf2_pred"])
        omega = h / previous
        return prediction, None if prediction is None else prediction * omega / (1 + omega)

    ee = defined_number(shadow["ee_raw"])
    ab2 = defined_number(shadow["ab2"])
    if ab2 is None:
        return ee, None, None, None
    return ee, ab2, ab2 / 6, ab2 / (3 * (1 + previous / h))


def read_stream(source):
    path = STREAM_ROOT / source["stream"]
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != source["sha256"]:
        raise ValueError(f"Stream checksum differs from the first screen: {source['stream']}")
    attempts = []
    seen_acceptance = False
    count = 0
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for count, line in enumerate(stream, start=1):
            row = json.loads(line)
            method = source["method"]
            ready = row["stage"] == "bdf2" if method == "bdf2" else seen_acceptance
            accepted = row["accepted"]
            seen_acceptance |= accepted
            if not ready:
                continue
            s_aux = row["cause"] == "S" and row["primary"]["converged"] and (
                not row["auxiliary"]["converged"] or not row["auxiliary"]["finite"]
            )
            if accepted or s_aux:
                attempts.append(Attempt(
                    accepted, float(row["t"]), defined_number(row["raw_error_ratio"]),
                    row["primary"]["newton_iters"] == 0, candidates(row, method),
                ))
    if count != source["attempts"]:
        raise ValueError(f"Attempt count differs from the first screen: {source['stream']}")
    return attempts


def share(count, total):
    return count / total if total else None


def distribution(values):
    if not values:
        return {"count": 0, "median": None, "iqr": None, "range": None}
    q1, q3 = quantiles(values, method="inclusive")[::2] if len(values) > 1 else values * 2
    return {
        "count": len(values), "median": median(values),
        "iqr": [q1, q3], "range": [min(values), max(values)],
    }


def candidate_summary(name, index, accepted, s_aux):
    a_values = [(row, row.candidates[index]) for row in accepted if row.candidates[index] is not None]
    s_values = [row.candidates[index] for row in s_aux if row.candidates[index] is not None]
    over_times = [row.time for row, value in a_values if value > 1]
    at_most_one = sum(value <= 1 for value in s_values)
    result = {
        "s_aux_defined": len(s_values), "s_aux_at_most_one": at_most_one,
        "s_aux_share_at_most_one": share(at_most_one, len(s_values)),
        "accepted_defined": len(a_values), "accepted_over_one": len(over_times),
        "accepted_share_over_one": share(len(over_times), len(a_values)),
        "exceedance_time": {
            "min": min(over_times, default=None), "median": median(over_times) if over_times else None,
            "max": max(over_times, default=None), "t_lt_1": sum(t < 1 for t in over_times),
            "t_lt_2_5": sum(t < 2.5 for t in over_times),
        },
    }
    if name in RATIO_CANDIDATES:
        valid = [
            (value / row.error, value != 0, row.error > 0.1)
            for row, value in a_values
            if row.error is not None and 0 < row.error < math.inf and math.isfinite(value)
        ]
        result["accepted_ratio"] = {
            "positive_error": distribution([ratio for ratio, _, _ in valid]),
            "nonzero_candidate": distribution([ratio for ratio, nonzero, _ in valid if nonzero]),
            "error_over_0_1": distribution([ratio for ratio, _, binds in valid if binds]),
        }
    return result


def zero_counts(rows):
    return {
        "predictor_zero": sum(r.candidates[0] == 0 for r in rows),
        "primary_newton_zero": sum(r.newton_zero for r in rows),
        "both_zero": sum(r.candidates[0] == 0 and r.newton_zero for r in rows),
    }


def summarise(attempts, method):
    accepted = [row for row in attempts if row.accepted]
    s_aux = [row for row in attempts if not row.accepted]
    errors = [row.error for row in accepted if row.error is not None and math.isfinite(row.error)]
    high = sum(error > 0.1 for error in errors)
    very_high = sum(error > 0.5 for error in errors)
    result = {
        "accepted": len(accepted), "s_aux": len(s_aux),
        "candidates": {
            name: candidate_summary(name, index, accepted, s_aux)
            for index, name in enumerate(CANDIDATES[method])
        },
        "accepted_raw_error": {
            "count": len(errors), "median": median(errors) if errors else None,
            "p90": quantiles(errors, n=10, method="inclusive")[-1] if len(errors) > 1 else next(iter(errors), None),
            "over_0_1": high, "share_over_0_1": share(high, len(errors)),
            "over_0_5": very_high, "share_over_0_5": share(very_high, len(errors)),
        },
    }
    if method == "bdf2":
        result["exact_zeros"] = {"accepted": zero_counts(accepted), "s_aux": zero_counts(s_aux)}
    return result


def verify_population(source, summary):
    for name, old in source["candidates"].items():
        current = summary["candidates"][name]
        for field in ("accepted_defined", "s_aux_defined", "accepted_over_one", "s_aux_at_most_one"):
            if current[field] != old[field]:
                raise ValueError(f"First screen differs for {source['stream']}, {name}, {field}")
        for field in ("accepted", "s_aux"):
            if summary[field] != old[field]:
                raise ValueError(f"First screen differs for {source['stream']}, {name}, {field}")


def report():
    screen = json.loads((OUTPUT / "estimator_screen.json").read_bytes())
    sources = screen["streams"]
    if screen["stream_revision"] != "6badc0d" or len(sources) != 41:
        raise ValueError("Unexpected first-screen inventory")
    paths = {source["stream"] for source in sources}
    if len(paths) != 41 or sum(path.startswith("pc-c1-b-") for path in paths) != 24:
        raise ValueError("Expected 17 A4 streams and 24 wave-2 streams")

    streams = []
    groups = {"by_cell": defaultdict(list), "across_seeds": defaultdict(list)}
    stream_counts = {name: defaultdict(int) for name in groups}
    for source in sources:
        key = tuple(source[field] for field in CELL_FIELDS)
        n, seed, method, tol, nk = key
        attempts = read_stream(source)
        summary = summarise(attempts, method)
        verify_population(source, summary)
        streams.append({k: v for k, v in source.items() if k != "candidates"} | summary)
        for group, group_key in (("by_cell", (n, seed, method, tol, nk)),
                                 ("across_seeds", (n, None, method, tol, nk))):
            groups[group][group_key].extend(attempts)
            stream_counts[group][group_key] += 1

    return {
        "label": LABEL,
        "first_screen": "5dbf7e6",
        "stream_revision": screen["stream_revision"],
        "populations": POPULATIONS,
        "formulas": {"s": "bdf2_pred * omega / (1 + omega), omega = h / h_prev",
                     "ab2_vs": "ab2 / (3 * (1 + h_prev / h))"},
        "statistics": (
            "Shares use defined non-NaN candidates, or finite raw errors for current-test shares. "
            "Ratio subsets use finite candidate values and positive finite raw_error_ratio. "
            "Subset (b) also requires a nonzero candidate. Subset (c) requires raw_error_ratio > 0.1. "
            "Quartiles and p90 use linear interpolation. Exceedance times use the recorded start-of-attempt t."
        ),
        "streams": streams,
        **{
            group: [
                dict(zip(CELL_FIELDS, key, strict=True))
                | {"streams": stream_counts[group][key]}
                | summarise(attempts, key[2])
                for key, attempts in sorted(cells.items())
            ]
            for group, cells in groups.items()
        },
    }


def number(value):
    return "—" if value is None else f"{value:.6g}"


def percentage(value):
    return "—" if value is None else f"{100 * value:.5g}%"


def interval(bounds):
    return "—" if bounds is None else f"[{number(bounds[0])}, {number(bounds[1])}]"


def table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in (
        headers, ["---"] * len(headers), *rows,
    ))


def format_group(rows):
    zero_rows, threshold_rows, ratio_rows, time_rows, error_rows = [], [], [], [], []
    for row in rows:
        cell = (
            f"{row['n']}² / {row['seed'] or 'all'} / {row['method'].upper()} / "
            f"{row['rtol']} / {row['nk']}"
        )
        for population, counts in row.get("exact_zeros", {}).items():
            zero_rows.append((
                cell, population, row[population], counts["predictor_zero"],
                counts["primary_newton_zero"], counts["both_zero"],
            ))
        for name, stats in row["candidates"].items():
            if name in {"s", "ab2_vs"}:
                threshold_rows.append((
                    cell, name, f"{stats['s_aux_at_most_one']} / {stats['s_aux_defined']}",
                    percentage(stats["s_aux_share_at_most_one"]),
                    f"{stats['accepted_over_one']} / {stats['accepted_defined']}",
                    percentage(stats["accepted_share_over_one"]),
                ))
            for subset, d in zip(("a", "b", "c"), stats.get("accepted_ratio", {}).values(), strict=False):
                ratio_rows.append((cell, name, subset, d["count"], number(d["median"]),
                                   interval(d["iqr"]), interval(d["range"])))
            t = stats["exceedance_time"]
            time_rows.append((
                cell, name, stats["accepted_over_one"], number(t["min"]), number(t["median"]),
                number(t["max"]), t["t_lt_1"], t["t_lt_2_5"],
            ))
        e = row["accepted_raw_error"]
        error_rows.append((
            cell, row["streams"], e["count"], number(e["median"]), number(e["p90"]),
            e["over_0_1"], percentage(e["share_over_0_1"]), e["over_0_5"], percentage(e["share_over_0_5"]),
        ))

    return "\n\n".join((
        "### BDF2 exact zeros",
        table(("Cell", "Population", "Attempts", "Predictor zero", "Primary Newton zero", "Both"), zero_rows),
        "### Scaled candidate thresholds",
        table(("Cell", "Candidate", "S_aux ≤ 1 / defined", "Share", "Accepted > 1 / defined", "Share"),
              threshold_rows),
        "### Accepted candidate / raw error",
        table(("Cell", "Candidate", "Subset", "Count", "Median", "IQR", "Range"), ratio_rows),
        "### Accepted exceedances",
        table(("Cell", "Candidate", "Count above 1", "Min t", "Median t", "Max t", "t < 1", "t < 2.5"),
              time_rows),
        "### Current error test on accepted attempts",
        table(("Cell", "Streams", "Defined", "Median", "P90", "Count > 0.1", "Share > 0.1",
               "Count > 0.5", "Share > 0.5"), error_rows),
    ))


def main():
    data = report()
    markdown = "\n\n".join((
        LABEL, POPULATIONS,
        "The 41 inputs comprise 17 A4 streams and 24 wave-2 streams. "
        "Cells are listed as resolution / seed / method / rtol / NK.",
        "The scaled candidates are `s = bdf2_pred * omega / (1 + omega)` with `omega = h / h_prev`, "
        "and `ab2_vs = ab2 / (3 * (1 + h_prev / h))`.",
        data["statistics"],
        "(a) All defined ratios with positive raw error. (b) The nonzero candidate subset of (a). "
        "(c) The subset of (a) with raw error above 0.1.",
        "## By Stage 0 cell", format_group(data["by_cell"]),
        "## Pooled across seeds", format_group(data["across_seeds"]),
    )) + "\n"
    (OUTPUT / "estimator_screen_addendum.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    (OUTPUT / "ESTIMATOR_SCREEN_ADDENDUM.md").write_text(markdown, encoding="utf-8")


if __name__ == "__main__":
    main()
