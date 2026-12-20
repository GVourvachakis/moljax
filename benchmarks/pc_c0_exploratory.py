"""Post hoc summaries of the four frozen 64² PC-C0 streams."""

import argparse
import gzip
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks import pc_c0_replay as replay

NOTICE = "Post hoc and descriptive. Not registered, and not evidence for any rule."
ROLES = ("primary", "auxiliary")
ATTEMPT_CLASSES = ("A", "S_aux", "S_both", "S_pri")
SOLVE = np.dtype([
    ("newton_iters", "i8"),
    ("first_krylov_iterations", "i8"),
    ("exhausted_corrections", "i8"),
    ("krylov_budget_exhausted", "?"),
    ("finite", "?"),
    ("line_search_trials", "i8"),
    ("jvps", "i8"),
])
ROW = np.dtype([
    ("t", "f8"), ("h", "f8"), ("h_prev", "f8"),
    ("accepted", "?"), ("solver_rejected", "?"), ("attempt_class", "U10"),
    ("primary", SOLVE), ("auxiliary", SOLVE),
])


def read_attempts(path):
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for index, row in enumerate(map(json.loads, source)):
            if row["id"] != index:
                raise ValueError(f"{path.name}: nonconsecutive attempt ID at row {index}")
            solver_rejected = row["cause"] == "S"
            if solver_rejected:
                label = replay.s_cause(row["primary"], row["auxiliary"])
            else:
                label = "A" if row["accepted"] else row["cause"]
            primary, auxiliary = (tuple(row[role][key] for key in SOLVE.names) for role in ROLES)
            rows.append((row["t"], row["h"], row["h_prev"], row["accepted"],
                         solver_rejected, label, primary, auxiliary))
    result = np.array(rows, dtype=ROW)
    if not len(result) or not np.all(np.isfinite(result["t"])) or np.any(np.diff(result["t"]) < 0):
        raise ValueError(f"{path.name}: expected a nonempty stream with nondecreasing times")
    for field in ("h", "h_prev"):
        if not np.all(np.isfinite(result[field]) & (result[field] > 0)):
            raise ValueError(f"{path.name}: invalid {field}")
    return result


def solve_table(rows):
    groups = (("S_aux", "auxiliary"), ("S_both", "primary"), ("S_both", "auxiliary"),
              ("A", "primary"), ("A", "auxiliary"))
    result = []
    for label, role in groups:
        selected = rows[role][rows["attempt_class"] == label]
        n = len(selected)
        iters = selected["newton_iters"]
        counts = {
            "0": int(np.count_nonzero(iters == 0)),
            "1–3": int(np.count_nonzero((iters >= 1) & (iters <= 3))),
            "4–9": int(np.count_nonzero((iters >= 4) & (iters <= 9))),
            "10": int(np.count_nonzero(iters == 10)),
        }
        counts["other"] = n - sum(counts.values())
        result.append(dict(
            attempt_class=label, role=role, solves=n, newton_iterations=counts,
            first_krylov_60_share=float(np.mean(selected["first_krylov_iterations"] == 60)) if n else None,
            exhausted_corrections_median=float(np.median(selected["exhausted_corrections"])) if n else None,
            krylov_budget_exhausted_share=float(np.mean(selected["krylov_budget_exhausted"])) if n else None,
            not_finite_share=float(np.mean(~selected["finite"])) if n else None,
            line_search_trials_median=float(np.median(selected["line_search_trials"])) if n else None,
        ))
    return result


def runs(mask):
    """Return half-open index intervals of contiguous true entries."""
    transitions = np.diff(np.r_[False, mask, False].astype(np.int8))
    return np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)


def quartiles(values):
    if not len(values):
        return dict(median=None, iqr=None)
    low, middle, high = map(float, np.percentile(values, [25, 50, 75]))
    return dict(median=middle, iqr=[low, high])


def cycle_table(rows, final_time):
    accepted = rows["accepted"]
    start, end = runs(~accepted)
    is_s = rows["solver_rejected"][start]
    anchors = start[is_s]
    episode_lengths = (end - start)[is_s]
    accepted_prefix = np.r_[0, np.cumsum(accepted)]
    accepted_between = np.diff(accepted_prefix[anchors])
    h = rows["h"][anchors]
    qualifying = (accepted_between == 1) & np.isclose(h[1:] / h[:-1], 1.125, atol=0, rtol=1e-9)
    run_start, run_end = runs(qualifying)
    first, last = anchors[run_start], anchors[run_end]
    total_time = final_time - rows["t"][0]
    total_accepted = int(accepted.sum())
    inside_time = float(np.sum(rows["t"][last] - rows["t"][first]))
    inside_accepted = int(np.sum(accepted_prefix[last] - accepted_prefix[first]))
    ratios = [float(h[i:j + 1].max() / h[i:j + 1].min()) for i, j in zip(run_start, run_end, strict=True)]
    lengths = run_end - run_start
    result = dict(
        episodes=len(anchors),
        episode_lengths={"1": int(np.count_nonzero(episode_lengths == 1)),
                         "2": int(np.count_nonzero(episode_lengths == 2)),
                         "3+": int(np.count_nonzero(episode_lengths >= 3))},
        sawtooth=dict(runs=len(lengths), qualifying_pairs=int(qualifying.sum()),
                      pairs_per_run=quartiles(lengths) | {"maximum": int(lengths.max()) if len(lengths) else None},
                      max_over_min_anchor_median=float(np.median(ratios)) if ratios else None),
        coverage=dict(accepted_inside=inside_accepted, accepted_outside=total_accepted - inside_accepted,
                      accepted_inside_share=inside_accepted / total_accepted,
                      accepted_outside_share=(total_accepted - inside_accepted) / total_accepted,
                      time_inside=inside_time, time_outside=total_time - inside_time,
                      time_inside_share=inside_time / total_time,
                      time_outside_share=(total_time - inside_time) / total_time),
        accepted_h=quartiles(rows["h"][accepted]),
        anchor_h=quartiles(h),
    )
    return result, h


def work_table(rows):
    table = []
    for label in ATTEMPT_CLASSES:
        selected = rows[rows["attempt_class"] == label]
        primary, auxiliary = (selected[role]["jvps"] for role in ROLES)
        row = dict(attempt_class=label, attempts=len(selected))
        for name, cost in (("total", primary + auxiliary), ("primary", primary), ("auxiliary", auxiliary)):
            row[name] = dict(mean=float(cost.mean()) if len(cost) else None,
                             median=float(np.median(cost)) if len(cost) else None)
        table.append(row)
    return table


def matched_h_table(rows, anchors):
    if not len(anchors):
        raise ValueError("Matched h requires S-episode anchors")
    lower, upper = float(anchors.min()), float(anchors.max())
    if lower == upper:
        raise ValueError("Matched h needs a nonzero S-anchor range")
    edges = np.linspace(np.log(lower), np.log(upper), 11)
    bounds = np.exp(edges)
    bounds[0], bounds[-1] = lower, upper
    h = rows["h"]
    in_range = (h >= lower) & (h <= upper)
    bin_id = np.clip(np.searchsorted(edges, np.log(h), side="right") - 1, 0, 9)
    grows = h / rows["h_prev"] >= 2
    result = []
    for i in range(10):
        for growth, name in ((True, "≥2"), (False, "<2")):
            mask = in_range & (bin_id == i) & (grows == growth)
            n = int(mask.sum())
            if n >= 50:
                s = int(np.count_nonzero(rows["solver_rejected"] & mask))
                result.append(dict(bin=i + 1, h_low=float(bounds[i]), h_high=float(bounds[i + 1]),
                                   h_over_h_prev=name, attempts=n, S=s, S_rate=s / n))
    return result


def analyse(rows, final_time):
    if not rows["accepted"].any() or final_time <= rows["t"][0]:
        raise ValueError("Expected accepted attempts and a positive simulated duration")
    clock = perf_counter()
    x1 = solve_table(rows)
    x1_seconds = perf_counter() - clock
    clock = perf_counter()
    x2, anchors = cycle_table(rows, final_time)
    x2_seconds = perf_counter() - clock
    clock = perf_counter()
    x3 = work_table(rows)
    mean_accepted_h = float(rows["h"][rows["accepted"]].mean())
    x3_seconds = perf_counter() - clock
    clock = perf_counter()
    x4 = matched_h_table(rows, anchors)
    x4_seconds = perf_counter() - clock
    return dict(X1=x1, X2=x2, X3=x3, X4=x4, mean_accepted_h=mean_accepted_h, final_time=final_time,
                seconds=dict(X1=x1_seconds, X2=x2_seconds, X3=x3_seconds, X4=x4_seconds))


def display(value, fmt=".6g"):
    return format(value, fmt) if value is not None else "—"


def show_quartiles(row):
    if row["median"] is None:
        return "—"
    return f"{display(row['median'])} [{display(row['iqr'][0])}, {display(row['iqr'][1])}]"


def render(report):
    cases = report["cases"]
    cycles = {case: data["X2"] for case, data in cases.items()}
    blocks = [
        ("Definitions", replay.markdown_table(("Item", "Definition"), (
            ("Sawtooth length", "Number of consecutive qualifying S-episode pairs"),
            ("Inside interval", "From first to last S-anchor time in a sawtooth run"),
            ("X4 bins", "Left-closed and right-open, with the final right edge included"),
            ("IQR", "25th and 75th percentiles"),
        ))),
        ("X1 · Recorded solve outcomes", replay.markdown_table(
            ("Case", "Class", "Role", "Solves", "Newton 0", "Newton 1–3", "Newton 4–9", "Newton 10",
             "Newton other", "First Krylov = 60", "Exhausted corrections, median",
             "Krylov budget exhausted", "Non-finite", "Line search trials, median"),
            ((case, row["attempt_class"], row["role"], row["solves"],
              *(row["newton_iterations"][key] for key in ("0", "1–3", "4–9", "10", "other")),
              display(row["first_krylov_60_share"], ".3%"), display(row["exhausted_corrections_median"]),
              display(row["krylov_budget_exhausted_share"], ".3%"), display(row["not_finite_share"], ".3%"),
              display(row["line_search_trials_median"]))
             for case, data in cases.items() for row in data["X1"]),
        )),
        ("X2 · Episodes and sawtooth runs", replay.markdown_table(
            ("Case", "Episodes", "Length 1", "Length 2", "Length ≥3", "Runs", "Pairs",
             "Pairs per run, median [IQR]", "Maximum pairs", "Max/min anchor, median"),
            ((case, row["episodes"], *row["episode_lengths"].values(), row["sawtooth"]["runs"],
              row["sawtooth"]["qualifying_pairs"], show_quartiles(row["sawtooth"]["pairs_per_run"]),
              display(row["sawtooth"]["pairs_per_run"]["maximum"]),
              display(row["sawtooth"]["max_over_min_anchor_median"]))
             for case, row in cycles.items()),
        )),
        ("X2 · Coverage and step sizes", replay.markdown_table(
            ("Case", "Accepted inside / outside", "Time inside / outside", "Accepted h, median [IQR]",
             "S-anchor h, median [IQR]"),
            ((case, f"{coverage['accepted_inside_share']:.3%} / {coverage['accepted_outside_share']:.3%}",
              f"{coverage['time_inside_share']:.3%} / {coverage['time_outside_share']:.3%}",
              show_quartiles(row["accepted_h"]), show_quartiles(row["anchor_h"]))
             for case, row in cycles.items()
             for coverage in (row["coverage"],)),
        )),
        ("X3 · JVPs per attempt", replay.markdown_table(
            ("Case", "Class", "Attempts", "Total mean / median", "Primary mean / median", "Auxiliary mean / median"),
            ((case, row["attempt_class"], row["attempts"],
              *(f"{display(row[role]['mean'])} / {display(row[role]['median'])}"
                for role in ("total", "primary", "auxiliary")))
             for case, data in cases.items() for row in data["X3"]),
        )),
        ("X3 · Accepted step sizes and horizon", replay.markdown_table(
            ("Case", "Mean accepted h", "final_time"),
            ((case, display(data["mean_accepted_h"]), data["final_time"]) for case, data in cases.items()),
        )),
        ("X4 · Matched step size", replay.markdown_table(
            ("Case", "Bin", "h low", "h high", "h/h_prev", "Attempts", "S", "S rate"),
            ((case, row["bin"], display(row["h_low"]), display(row["h_high"]), row["h_over_h_prev"],
              row["attempts"], row["S"], display(row["S_rate"], ".3%"))
             for case, data in cases.items() for row in data["X4"]),
        )),
    ]
    return NOTICE + "\n\n" + "\n\n".join(f"## {title}\n\n{table}" for title, table in blocks) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    versions = {name: version(name) for name in replay.EXPECTED_VERSIONS if name != "python"}
    versions["python"] = platform.python_version()
    if versions != replay.EXPECTED_VERSIONS:
        raise ValueError(f"PC-C0 exploratory analysis requires the PC-P1 environment: {versions}")
    clock = perf_counter()
    cases = {}
    for (size, method, tolerance), (expected_hash, expected_counts) in replay.STREAMS.items():
        if size != 64:
            continue
        read_start = perf_counter()
        name = f"schnakenberg_{size}_periodic_{method}_{tolerance}_D1"
        folder = args.history / f"pc-m2-trajectory-{name}"
        stream = folder / "attempts.jsonl.gz"
        digest = hashlib.sha256(stream.read_bytes()).hexdigest()
        if digest != expected_hash:
            raise ValueError(f"{name}: stream checksum mismatch")
        meta = json.loads((folder / "trajectory.json").read_text())
        if meta["id"] != name or not meta["complete"]:
            raise ValueError(f"{name}: expected metadata for the complete trajectory")
        rows = read_attempts(stream)
        if (len(rows), int(rows["solver_rejected"].sum())) != expected_counts:
            raise ValueError(f"{name}: unexpected attempt counts")
        read_seconds = perf_counter() - read_start
        result = analyse(rows, float(meta["final_time"]))
        result["seconds"]["read_and_verify"] = read_seconds
        cases[name] = result | dict(sha256=digest)
    report = dict(notice=NOTICE, registered=False, source_run=replay.SOURCE_RUN, versions=versions,
                  cases=cases, seconds=dict(analysis=perf_counter() - clock))
    args.output.mkdir(parents=True, exist_ok=True)
    render_start = perf_counter()
    (args.output / "EXPLORATORY.md").write_text(render(report), encoding="utf-8")
    report["seconds"]["render_tables"] = perf_counter() - render_start
    replay.dump(args.output / "exploratory.json", report)


if __name__ == "__main__":
    main()
