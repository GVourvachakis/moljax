"""Measure logged estimator work without reevaluating any solve."""

import gzip
import hashlib
import json
from collections import Counter, defaultdict
from statistics import median

from benchmarks.estimator_screen_addendum import (
    CELL_FIELDS,
    OUTPUT,
    POPULATIONS,
    STREAM_ROOT,
    candidates,
    number,
    share,
    table,
)

LABEL = (
    "Post hoc and descriptive, specified after reading the screen and its addendum. "
    "Pooled counts include repeated realizations of the same configuration. Not evidence for any rule."
)
DEFINITIONS = (
    POPULATIONS,
    "s = bdf2_pred * omega / (1 + omega), with omega = h / h_prev. "
    "ab2_vs = ab2 / (3 * (1 + h_prev / h)).",
    "JVPs sum primary.jvps and auxiliary.jvps. An absent auxiliary record contributes zero JVPs. "
    "Work shares use all logged attempts. The other tables use the scoped populations above.",
    "Times are recorded attempt start times. Unspecified resolutions and seeds are pooled.",
)
MODELS = {"bdf2": "s", "cn": "ee_raw"}


def stream_rows(source):
    path = STREAM_ROOT / source["stream"]
    with path.open("rb") as stream:
        checksum = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
        if checksum.hexdigest() != source["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {source['stream']}")
        stream.seek(0)
        with gzip.open(stream, "rt", encoding="utf-8") as rows:
            yield from map(json.loads, rows)


def new_work():
    return dict.fromkeys(("attempts", "with_auxiliary", "without_auxiliary", "jvps", "auxiliary_jvps", "s_aux_jvps"), 0)


def ranges(values):
    return [min(values), max(values)] if values else None


def disagreement_rows(samples):
    times, errors, ratios = zip(*samples, strict=True) if samples else ((), (), ())
    return {
        "count": len(samples),
        "time_range": ranges(times),
        "raw_error_ratio_range": ranges(errors),
        "candidate_over_error_range": ranges(ratios),
    }


def summarise(sources, read_rows=stream_rows):
    work = defaultdict(new_work)
    rejections = defaultdict(lambda: Counter(cause_s=0, s_aux=0, primary_unconverged=0))
    early = defaultdict(lambda: Counter(accepted=0, over_0_1=0))
    settled = defaultdict(list)
    disagreements = defaultdict(list)
    zero_errors = []
    cn_zero = Counter(accepted=0, primary_newton_zero=0)

    for source in sources:
        cell = tuple(source[field] for field in CELL_FIELDS)
        _, _, method, rtol, nk = cell
        totals = work[method, rtol, nk]
        scoped_s = rejections[method]
        early_method = early[method]
        late = settled[method, rtol]
        mismatches = disagreements[cell]
        seen_acceptance = False
        count = 0

        for row in read_rows(source):
            count += 1
            primary, auxiliary = row["primary"], row.get("auxiliary")
            s_aux = row["cause"] == "S" and primary["converged"] and auxiliary is not None and (
                not auxiliary["converged"] or not auxiliary["finite"]
            )
            aux_jvps = auxiliary["jvps"] if auxiliary is not None else 0
            jvps = primary["jvps"] + aux_jvps
            totals["attempts"] += 1
            totals["with_auxiliary"] += auxiliary is not None
            totals["without_auxiliary"] += auxiliary is None
            totals["jvps"] += jvps
            totals["auxiliary_jvps"] += aux_jvps
            totals["s_aux_jvps"] += jvps if s_aux else 0

            accepted = row["accepted"]
            ready = row["stage"] == "bdf2" if method == "bdf2" else seen_acceptance
            seen_acceptance |= accepted
            if not ready:
                continue
            if row["cause"] == "S":
                scoped_s["cause_s"] += 1
                scoped_s["s_aux"] += s_aux
                scoped_s["primary_unconverged"] += not primary["converged"]
            if not accepted:
                continue

            time = float(row["t"])
            error = float(row["raw_error_ratio"])
            if time < 1:
                early_method["accepted"] += 1
                early_method["over_0_1"] += error > 0.1
            else:
                late.append(error)
            raw, *scaled = candidates(row, method)
            candidate = scaled[0] if method == "bdf2" else raw
            if candidate is not None and candidate > 1:
                mismatches.append((time, error, candidate / error))
            if raw == 0:
                if method == "bdf2":
                    zero_errors.append(error)
                else:
                    cn_zero["accepted"] += 1
                    cn_zero["primary_newton_zero"] += primary["newton_iters"] == 0

        if count != source["attempts"]:
            raise ValueError(f"Attempt count mismatch for {source['stream']}")

    return {
        "label": LABEL,
        "definitions": DEFINITIONS,
        "stream_revision": "6badc0d",
        "inputs": sources,
        "solver_failure_rejections": dict(sorted(rejections.items())),
        "work": [
            {
                "method": method, "rtol": rtol, "nk": nk, **total,
                "auxiliary_share": share(total["auxiliary_jvps"], total["jvps"]),
                "s_aux_share": share(total["s_aux_jvps"], total["jvps"]),
            }
            for (method, rtol, nk), total in sorted(work.items())
        ],
        "auxiliary_records": {
            name: sum(total[name] for total in work.values())
            for name in ("attempts", "with_auxiliary", "without_auxiliary")
        },
        "early_disagreement_by_cell": [
            dict(zip(CELL_FIELDS, cell, strict=True))
            | {"candidate": MODELS[cell[2]]}
            | disagreement_rows(samples)
            for cell, samples in sorted(disagreements.items())
        ],
        "early_disagreement_pooled": {
            method: disagreement_rows([
                sample for cell, samples in disagreements.items() if cell[2] == method for sample in samples
            ])
            for method in sorted(rejections)
        },
        "early_window": dict(sorted(early.items())),
        "zero_estimates": {
            "bdf2": {
                "accepted": len(zero_errors),
                "maximum_raw_error_ratio": max(zero_errors, default=None),
                "over_1e_3": sum(error > 1e-3 for error in zero_errors),
            },
            "cn": cn_zero,
        },
        "settled_phase": [
            {
                "method": method, "rtol": rtol, "accepted": len(errors),
                "over_0_1": over, "share_over_0_1": share(over, len(errors)),
                "median_raw_error_ratio": median(errors) if errors else None,
            }
            for (method, rtol), errors in sorted(settled.items())
            for over in (sum(error > 0.1 for error in errors),)
        ],
    }


def format_ranges(row):
    return tuple(
        "–".join(number(value) for value in row[key]) if row[key] is not None else "—"
        for key in ("time_range", "raw_error_ratio_range", "candidate_over_error_range")
    )


def markdown(report):
    aux = report["auxiliary_records"]
    zero = report["zero_estimates"]
    early = report["early_window"]
    bdf2 = zero["bdf2"]
    cn = zero["cn"]
    return "\n\n".join((
        LABEL, *DEFINITIONS,
        f"Auxiliary records are present in {aux['with_auxiliary']:,} of {aux['attempts']:,} "
        f"logged attempts and absent in {aux['without_auxiliary']:,}.",
        "## Solver-failure rejections",
        table(("Method", "Cause S", "S_aux", "Primary unconverged"), [
            (method.upper(), row["cause_s"], row["s_aux"], row["primary_unconverged"])
            for method, row in report["solver_failure_rejections"].items()
        ]),
        "## Work shares",
        table(("Method", "rtol", "NK", "JVPs", "Auxiliary JVPs", "S_aux JVPs", "Auxiliary share", "S_aux share"), [
            (row["method"].upper(), row["rtol"], row["nk"], row["jvps"], row["auxiliary_jvps"],
             row["s_aux_jvps"], number(row["auxiliary_share"]), number(row["s_aux_share"]))
            for row in report["work"]
        ]),
        "## Accepted attempts with candidate above 1",
        table(("Candidate", "Count", "t range", "Raw error ratio range", "Candidate / raw error ratio range"), [
            (MODELS[method], row["count"], *format_ranges(row))
            for method, row in report["early_disagreement_pooled"].items()
        ]),
        table(("N", "Seed", "Method", "rtol", "NK", "Candidate", "Count", "t range",
               "Raw error ratio range", "Candidate / raw error ratio range"), [
            (row["n"], row["seed"], row["method"].upper(), row["rtol"], row["nk"], row["candidate"],
             row["count"], *format_ranges(row))
            for row in report["early_disagreement_by_cell"]
        ]),
        "## Early window, t < 1",
        table(("Method", "Accepted", "Raw error ratio > 0.1"), [
            (method.upper(), row["accepted"], row["over_0_1"]) for method, row in early.items()
        ]),
        "## Zero estimates",
        table(("Candidate", "Accepted zeros", "Maximum raw error ratio", "Raw error ratio > 1e-3", "Primary Newton zero"), [
            ("BDF2 bdf2_pred", bdf2["accepted"], number(bdf2["maximum_raw_error_ratio"]), bdf2["over_1e_3"], "—"),
            ("CN ee_raw", cn["accepted"], "—", "—", cn["primary_newton_zero"]),
        ]),
        "## Settled phase, t ≥ 1",
        table(("Method", "rtol", "Accepted", "Raw error ratio > 0.1", "Share", "Median raw error ratio"), [
            (row["method"].upper(), row["rtol"], row["accepted"], row["over_0_1"],
             number(row["share_over_0_1"]), number(row["median_raw_error_ratio"]))
            for row in report["settled_phase"]
        ]),
    )) + "\n"


def main():
    screen = json.loads((OUTPUT / "estimator_screen.json").read_bytes())
    inputs = [{key: value for key, value in source.items() if key != "candidates"} for source in screen["streams"]]
    if screen["stream_revision"] != "6badc0d" or len({source["stream"] for source in inputs}) != 41 or len(inputs) != 41:
        raise ValueError("Expected the first screen's 41 frozen streams")
    report = summarise(inputs)
    (OUTPUT / "estimator_screen_work.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (OUTPUT / "ESTIMATOR_SCREEN_WORK.md").write_text(markdown(report), encoding="utf-8")


if __name__ == "__main__":
    main()
