"""Summarise the logged estimator candidates without running a solve."""

import gzip
import hashlib
import json
import math
import os
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median, quantiles

LABEL = (
    "Post hoc and descriptive: unfiltered candidates on logged attempts. "
    "A counterfactual acceptance would change the trajectory. Not evidence for any rule."
)
BASE = "76ce34b"
STREAM_REVISION = "6badc0d"
STREAM_ROOT = Path("benchmarks/results/pc_c1/stage0/streams")
OUTPUT = Path("benchmarks/results/estimator_screen")
CANDIDATES = {"bdf2": {"bdf2_pred": ("bdf2_pred", 1)}, "cn": {
    "ee_raw": ("ee_raw", 1), "ab2": ("ab2", 1), "ab2/6": ("ab2", 6),
}}


@dataclass
class Stats:
    s_aux: int = 0
    s_aux_defined: int = 0
    s_aux_at_most_one: int = 0
    accepted: int = 0
    accepted_defined: int = 0
    accepted_over_one: int = 0
    ratios: list = field(default_factory=list)

    def add(self, value, accepted, recorded):
        if accepted:
            self.accepted += 1
        else:
            self.s_aux += 1
        if value is None or math.isnan(value):
            return
        if accepted:
            self.accepted_defined += 1
            self.accepted_over_one += value > 1
            if math.isfinite(value) and math.isfinite(recorded) and recorded > 0:
                self.ratios.append(value / recorded)
        else:
            self.s_aux_defined += 1
            self.s_aux_at_most_one += value <= 1

    def pool(self, other):
        self.s_aux += other.s_aux
        self.s_aux_defined += other.s_aux_defined
        self.s_aux_at_most_one += other.s_aux_at_most_one
        self.accepted += other.accepted
        self.accepted_defined += other.accepted_defined
        self.accepted_over_one += other.accepted_over_one
        self.ratios.extend(other.ratios)

    def record(self):
        q = self.ratios
        interval = quantiles(q, method="inclusive")[::2] if len(q) > 1 else q * 2
        return {
            "s_aux": self.s_aux, "s_aux_defined": self.s_aux_defined,
            "s_aux_at_most_one": self.s_aux_at_most_one,
            "s_aux_share_at_most_one": self.s_aux_at_most_one / self.s_aux_defined if self.s_aux_defined else None,
            "accepted": self.accepted, "accepted_defined": self.accepted_defined,
            "accepted_over_one": self.accepted_over_one,
            "accepted_share_over_one": self.accepted_over_one / self.accepted_defined if self.accepted_defined else None,
            "accepted_ratio_count": len(q), "accepted_ratio_median": median(q) if q else None,
            "accepted_ratio_iqr": interval or None,
        }


def metadata(path):
    ident = path.parent.name
    if wave := re.fullmatch(r"pc-c1-b-(64|128)-(\d+)-(cn|bdf2)-(1e-\d+)-(K[01])", ident):
        n, seed, method, tol, k = wave.groups()
        return int(n), int(seed), method, tol, k
    match = re.fullmatch(r"pc-c1-a4-cell-(cn|bdf2)-(1e-\d+)", path.parent.parent.name)
    if match is None or not re.fullmatch(r"K1-port|port-[0-2]|repeat", ident):
        raise ValueError(f"Unknown input stream {path.relative_to(STREAM_ROOT)}")
    method, tol = match.groups()
    return 64, 42, method, tol, "K1" if ident == "K1-port" else "K0"


def summarise(path, method):
    fields = CANDIDATES[method]
    seen_acceptance = False
    counts = {name: Stats() for name in fields}
    attempts = 0
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            attempts += 1
            row = json.loads(line)
            ready = row["stage"] == "bdf2" if method == "bdf2" else seen_acceptance
            accepted = row["accepted"]
            seen_acceptance |= accepted
            if not ready:
                continue
            s_aux = row["cause"] == "S" and row["primary"]["converged"] and (
                not row["auxiliary"]["converged"] or not row["auxiliary"]["finite"]
            )
            if not (accepted or s_aux):
                continue
            for name, (key, divisor) in fields.items():
                value = row["shadow"][key]
                counts[name].add(
                    float(value) / divisor if value is not None else None, accepted, float(row["error_ratio"]),
                )
    return attempts, counts


def identify(key):
    n, seed, method, rtol, k = key
    return {"n": n, "seed": seed, "method": method, "rtol": rtol, "nk": k}


def statistics(values):
    return {name: stats.record() for name, stats in values.items()}


def as_rows(groups):
    return [
        identify(key) | {"streams": len(data["streams"]), "candidates": statistics(data["candidates"])}
        for key, data in groups.items()
    ]


def add_group(groups, key, stream, counts):
    instance = groups[key]
    instance["streams"].append(stream)
    for name, stats in counts.items():
        instance["candidates"].setdefault(name, Stats()).pool(stats)


def extract():
    paths = sorted(p for p in STREAM_ROOT.rglob("attempts.jsonl.gz") if p.parent.name != "PC-M2")
    assert len(paths) == 41
    assert sum(p.parent.name.startswith("pc-c1-b-") for p in paths) == 24
    streams = []
    cells = defaultdict(lambda: {"streams": [], "candidates": {}})
    pooled = defaultdict(lambda: {"streams": [], "candidates": {}})
    for path in paths:
        key = metadata(path)
        n, _, method, tol, k = key
        attempts, counts = summarise(path, method)
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        rel = str(path.relative_to(STREAM_ROOT))
        streams.append(identify(key) | {
            "stream": rel, "sha256": digest, "attempts": attempts, "candidates": statistics(counts),
        })
        add_group(cells, key, rel, counts)
        add_group(pooled, (n, None, method, tol, k), rel, counts)
    return {
        "label": LABEL, "base": BASE, "stream_revision": STREAM_REVISION,
        "generator_commit": os.environ.get("GITHUB_SHA"),
        "method": {
            "BDF2": "Stage bdf2 only.",
            "CN": "Attempts after the first accepted step.",
            "s_aux": "Cause S with a converged primary and an unconverged or non-finite auxiliary.",
            "thresholds": "Shares use defined non-NaN candidates. Infinity counts in threshold comparisons.",
            "ratios": "Quantiles use finite candidate-to-positive-finite-error ratios and linear interpolation.",
            "pooling": "Rows are pooled across all logged streams in a group, including repeats.",
        },
        "streams": streams, "by_cell": as_rows(cells), "across_seeds": as_rows(pooled),
    }


def pct(value):
    return "—" if value is None else f"{100 * value:.4g}%"


def format_table(rows):
    lines = [
        "| N | Seed | Method | rtol | NK | Streams | Candidate | S_aux ≤1 / defined | "
        "Share | Accepted >1 / defined | Share | Accepted candidate/error median [IQR] |",
        "| ---: | ---: | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in sorted(rows, key=lambda x: (x["n"], x["seed"] or 0, x["method"], x["rtol"], x["nk"])):
        for name, s in row["candidates"].items():
            median_ratio = s["accepted_ratio_median"]
            interval = s["accepted_ratio_iqr"]
            ratio = "—" if median_ratio is None else f"{median_ratio:.6g} [{interval[0]:.6g}, {interval[1]:.6g}]"
            lines.append(
                f"| {row['n']} | {row['seed'] or 'all'} | {row['method'].upper()} | {row['rtol']} | "
                f"{row['nk']} | {row['streams']} | {name} | {s['s_aux_at_most_one']} / {s['s_aux_defined']} | "
                f"{pct(s['s_aux_share_at_most_one'])} | {s['accepted_over_one']} / {s['accepted_defined']} | "
                f"{pct(s['accepted_share_over_one'])} | {ratio} |"
            )
    return "\n".join(lines)


def main():
    report = extract()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "estimator_screen.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (OUTPUT / "ESTIMATOR_SCREEN.md").write_text(
        LABEL + "\n\n"
        "The 41 inputs comprise 17 A4 streams and 24 wave-2 streams. Pooled rows count all logged attempts "
        "from the listed streams, including repeats. BDF2 excludes start-up. CN starts after the first acceptance. "
        "The denominator for a share is the number of defined candidate measurements.\n\n"
        "## By Stage 0 cell\n\n" + format_table(report["by_cell"])
        + "\n\n## Pooled across seeds\n\n" + format_table(report["across_seeds"]) + "\n"
    )


if __name__ == "__main__":
    main()
