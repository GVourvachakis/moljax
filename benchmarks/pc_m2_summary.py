"""Deterministic PC-M2 results, with laptop calibration applied separately."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import median

from benchmarks import pc_m2_plan as plan

OPERATIONS = ("residual_evaluations", "jvps", "preconditioner_applies")
CAUSES = ("O-terminal", "S", "E", "O")
SOLVES = ("primary", "auxiliary")


def load(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as source:
        return (
            hashlib.file_digest(source, "sha256").hexdigest()
            if hasattr(hashlib, "file_digest")
            else _digest(source)
        )


def _digest(source):
    h = hashlib.sha256()
    for chunk in iter(lambda: source.read(1024 * 1024), b""):
        h.update(chunk)
    return h.hexdigest()


def verify(folder):
    expected = {}
    manifest = folder / "SHA256SUMS"
    for line in manifest.read_text().splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (\w[\w.-]*)", line)
        if not match or match[2] == "SHA256SUMS" or match[2] in expected:
            raise ValueError(f"{folder.name}: invalid manifest")
        expected[match[2]] = match[1]
    if set(expected) != {p.name for p in folder.iterdir()} - {"SHA256SUMS"}:
        raise ValueError(f"{folder.name}: files differ from manifest")
    for name, digest in expected.items():
        p = folder / name
        if not p.is_file() or p.is_symlink() or sha(p) != digest:
            raise ValueError(f"{folder.name}: checksum mismatch in {name}")
    return expected


def jsonl(path):
    reader = gzip.open if path.suffix == ".gz" else open
    with reader(path, "rt", encoding="utf-8") as rows:
        for line in rows:
            yield json.loads(line)


def describe(items):
    values = sorted(x for x in items if isinstance(x, (int, float)) and math.isfinite(x))
    if not values:
        return {"n": 0}
    out = {"n": len(values), "min": values[0], "median": median(values), "max": values[-1]}
    for q in (10, 25, 75, 90, 99):
        h = (len(values) - 1) * q / 100
        k = int(h)
        out[f"p{q}"] = values[k] + (h - k) * (values[math.ceil(h)] - values[k])
    return out


def attempt_summary(folder, meta):
    all_counts = {k: 0 for k in OPERATIONS}
    by_cause = {k: all_counts.copy() for k in ("accepted", *CAUSES)}
    reject = Counter(dict.fromkeys(CAUSES, 0))
    stats = {
        label: {
            "newton": Counter(),
            "krylov": Counter(),
            "line_candidates": Counter(),
            "exhausted": 0,
            "backtracked": 0,
            "gmres_cycles": 0,
            "corrections": 0,
            "rms_values": [],
            "invalid_rms": 0,
        }
        for label in SOLVES
    }
    hs, rhos = [], []
    path = folder / "attempts.jsonl.gz"
    count = 0
    for row in jsonl(path):
        if row["id"] != count:
            raise ValueError("non-consecutive attempt identity")
        count += 1
        label = "accepted" if row["accepted"] else row["cause"]
        if label == "accepted":
            rhos.append(row["h_rho"])
            hs.append(row["h"])
        else:
            reject[label] += 1
        for arm in SOLVES:
            solve = row[arm]
            for k in OPERATIONS:
                by_cause[label][k] += solve[k]
                all_counts[k] += solve[k]
            dst = stats[arm]
            dst["newton"][solve["newton_iters"]] += 1
            dst["krylov"][solve["lin_iters"]] += 1
            dst["line_candidates"][solve["line_search_trials"]] += 1
            dst["exhausted"] += solve["exhausted_corrections"]
            dst["corrections"] += solve["newton_iters"]
            dst["backtracked"] += solve["backtrack_calls"]
            dst["gmres_cycles"] += solve["gmres_cycles"]
            norm = solve["final_res_norm"]
            if isinstance(norm, (int, float)) and math.isfinite(norm):
                dst["rms_values"].append(norm / math.sqrt(meta["residual_entries"]))
            else:
                dst["invalid_rms"] += 1
    if len(hs) != meta["accepted"] or sum(reject.values()) != meta["rejected"]:
        raise ValueError("attempt log disagrees with returned counters")
    for values in stats.values():
        values["residual_rms"] = describe(values.pop("rms_values"))
        for k in ("exhausted", "backtracked"):
            values[f"{k}_share"] = (
                values[k] / values["corrections"] if values["corrections"] else None
            )
    return {
        "counts": all_counts,
        "by_cause_counts": by_cause,
        "h_rho": describe(rhos),
        "accepted_h": describe(hs),
        "nonfinite_h_rho": len(rhos) - describe(rhos)["n"],
        "causes": dict(reject),
        "cause_fractions": {
            k: v / meta["rejected"] if meta["rejected"] else None for k, v in reject.items()
        },
        "solves": stats,
    }


def ranks(items):
    order = sorted(range(len(items)), key=items.__getitem__)
    assigned = [0] * len(order)
    j = 0
    while j < len(order):
        k = j + 1
        while k < len(order) and items[order[k]] == items[order[j]]:
            k += 1
        for i in order[j:k]:
            assigned[i] = j + k + 1  # twice the mean of the one-based ranks
        j = k
    return assigned


def spearman(x, y):
    x, y = ranks(x), ranks(y)
    n = len(x)
    mean = n + 1
    uu = sum((a - mean) ** 2 for a in x)
    vv = sum((b - mean) ** 2 for b in y)
    uv = sum((a - mean) * (b - mean) for a, b in zip(x, y, strict=True))
    return uv / math.sqrt(uu * vv) if uu and vv else None


def h3(trajectory_rows, probe_rows):
    required = [
        x
        for x in trajectory_rows.values()
        if x["D"] == 1 and x["N"] == 64 and x["id"] == x["primary"]
    ]
    missing = [
        x["id"]
        for x in required
        if x["status"] != "complete"
        or set(x["selected_probes"]) != {p["id"] for p in probe_rows.get(x["id"], [])}
    ]
    probes = [p for x in required for p in probe_rows.get(x["id"], [])]
    sample = [p for p in probes if p["target"]["status"] in ("valid", "censored")]
    status = Counter(p["target"]["status"] for p in probes)
    y = [
        float("inf") if p["target"]["status"] == "censored" else p["target"]["iterations"]
        for p in sample
    ]
    out = {"n": len(sample), "missing": missing, "target_statuses": dict(status)}
    for arm in ("delta_fft", "fov"):
        predictions = [p[arm]["k"] for p in sample]
        n_abstain = predictions.count(None)
        x = [float("inf") if k is None else k for k in predictions]
        rho = None if missing or len(y) < 36 or n_abstain > 10 else spearman(x, y)
        out[arm] = {
            "status": "incomplete"
            if missing
            else "not_assessable"
            if rho is None
            else "pass"
            if rho >= 0.7
            else "fail",
            "abstentions": n_abstain,
            "rho": rho,
            "ratio_k_target": describe(
                [
                    k / t
                    for k, t in zip(predictions, y, strict=True)
                    if k is not None and 0 < t < float("inf")
                ]
            ),
        }
    d, f = out["delta_fft"]["rho"], out["fov"]["rho"]
    comparable = d is not None and f is not None
    out["worth_cost"] = f - d >= 0.10 if comparable else None
    out["cheap_suffices"] = bool(comparable and d >= 0.7 and f >= 0.7 and not out["worth_cost"])
    return out


def replicate(row, rep):
    if row["status"] != "complete" or rep["status"] != "complete":
        return {"status": "incomplete", "s": None}
    count = {k: abs(row[k] - rep[k]) / max(1, row[k]) for k in ("accepted", "rejected")}
    cause = {}
    for k in CAUSES:
        a, b = [v["cause_fractions"][k] for v in (row, rep)]
        cause[k] = abs(a - b) if a is not None and b is not None else None
    s0, s1 = (v.get("s") for v in (row, rep))
    s = abs(s0 - s1) if s0 is not None and s1 is not None else None
    numerics = [x for x in [*count.values(), *cause.values(), s] if x is not None]
    return {
        "status": "host_variable"
        if any(x > 0.10 for x in numerics)
        else "not_detected_on_available_metrics",
        "counts": count,
        "causes": cause,
        "s": s,
    }


def complete_group(rows):
    return "complete" if rows and all(r["status"] == "complete" for r in rows) else "incomplete"


def decision(data):
    rows = data["trajectories"]
    primary = [r for r in rows.values() if r["id"] == r["primary"]]
    d1 = [r for r in primary if r["D"] == 1]
    schn = [r for r in d1 if r["system"] == "schnakenberg"]
    rest = [r for r in d1 if r["system"] != "schnakenberg"]
    complete = complete_group(d1) == "complete"
    ceilings = complete and all(r.get("C") is not None for r in d1)
    ns = sum(r.get("C") is not None and r["C"] >= 0.25 for r in schn)
    nr = sum(r.get("C") is not None and r["C"] < 0.15 for r in rest)
    h1 = {
        "status": (
            "incomplete"
            if not complete or any(r.get("ceiling_status") == "incomplete" for r in d1)
            else "pending"
            if data["G_cost"]["status"] == "pending"
            else "not_assessable"
            if not ceilings
            else "pass"
            if nr == 28 and ns >= 4
            else "fail"
        ),
        "low_other": nr if ceilings else None,
        "high_schnakenberg": ns if ceilings else None,
    }
    counts = {k: sum(r.get("causes", {}).get(k, 0) for r in schn) for k in CAUSES}
    total = sum(counts.values())
    cause_status = complete_group(schn)
    fractions = {
        k: v / total if cause_status == "complete" and total else None for k, v in counts.items()
    }
    next_study = (
        "incomplete"
        if cause_status != "complete"
        else (
            "schnakenberg_newton_krylov"
            if (fractions["S"] or 0.0) > 0.5
            else "cn_bdf2_error_controller"
            if (fractions["E"] or 0.0) > 0.5
            else "both_open"
        )
    )
    data["H1"] = h1
    data["H2"] = {
        "status": complete_group(primary),
        "pooled_D1_schnakenberg_status": cause_status,
        "pooled_D1_schnakenberg_counts": counts,
        "pooled_D1_schnakenberg_fractions": fractions,
    }
    data["H4"] = {
        r["id"]: {
            "D1": r["id"],
            "D4": r["id"][:-1] + "4",
            "status": complete_group([r, rows[r["id"][:-1] + "4"]]),
        }
        for r in d1
    }
    data["H5"] = {
        "trajectory_status": complete_group(primary),
        "probe_status": ("incomplete" if data["H3"]["missing"] else "complete"),
    }
    data["replicates"] = {
        r["id"]: replicate(rows[r["primary"]], r) for r in rows.values() if r["id"] != r["primary"]
    }
    data["decision"] = {
        "validated_negative": h1["status"] == "pass",
        "H1_status": h1["status"],
        "next_study": next_study,
        "spectral": data["H3"]["fov"]["status"],
        "cheap_suffices": data["H3"]["cheap_suffices"],
    }


def build(history, request):
    configs = {
        tag: r | {"status": "excluded_by_budget" if tag in request["excluded"] else "missing"}
        for tag, r in plan.configs().items()
    }
    sources, replay_rows, probe_rows, artifact_log = {}, {}, {}, {}
    code = plan.code()
    for run in request["runs"]:
        for folder in sorted((history / str(run)).glob("pc-m2-*")):
            metadata = next(
                (p for p in (folder / "trajectory.json", folder / "follow.json") if p.exists()),
                None,
            )
            verify(folder)
            artifact_log[f"{run}/{folder.name}"] = sha(folder / "SHA256SUMS")
            if metadata is None:
                continue
            meta = load(metadata)
            if meta["short"] or meta["source"] != code or meta["id"] not in configs:
                raise ValueError(f"{folder.name}: unexpected artifact source")
            tag = meta["id"]
            r = configs[tag]
            if str(meta["environment"]["run_id"]) != str(run):
                raise ValueError(f"{folder.name}: unexpected run identity")
            if metadata.name == "trajectory.json":
                if r["status"] == "excluded_by_budget":
                    raise ValueError("measurement for an excluded trajectory")
                if r["status"] == "complete":
                    raise ValueError("duplicate or rerun of a completed trajectory")
                if not all(meta[k] == plan.configs()[tag][k] for k in plan.configs()[tag]):
                    raise ValueError("trajectory configuration differs")
                if len({i for cohort in meta["reservoirs"].values() for i in cohort}) != sum(
                    len(cohort) for cohort in meta["reservoirs"].values()
                ):
                    raise ValueError("repeated reservoir member")
                status = "complete" if meta["complete"] else "incomplete"
                r.update(meta, status=status, **attempt_summary(folder, meta))
                r["artifact_run"] = run
                if status == "complete":
                    sources[tag] = artifact_log[f"{run}/{folder.name}"]
                continue
            if tag not in sources or sources[tag] != meta["input"]:
                raise ValueError("follow-up source digest differs")
            kind = meta["kind"]
            exp = sorted(
                r["selected_probes"]
                if kind == "probe"
                else (r["reservoirs"]["R_S"] + r["reservoirs"]["R_A"])
            )
            current = list(jsonl(folder / (kind + ".jsonl")))
            if sorted(p["id"] for p in current) != exp or sorted(meta["expected"]) != exp:
                raise ValueError("missing or duplicate follow-up rows")
            dest = probe_rows if kind == "probe" else replay_rows
            if tag in dest:
                raise ValueError("duplicate or rerun of a complete follow-up")
            dest[tag] = [p | {"run": run} for p in current]
    for tag, r in configs.items():
        if r["status"] == "complete" and tag == r["primary"]:
            subset = [v for v in replay_rows.get(tag, []) if v["reservoir"] == "R_S"]
            expected = len(r["reservoirs"]["R_S"])
            rescued = sum(p["rescued"] for p in subset)
            r["S_replay"] = {
                "expected": expected,
                "observed": len(subset),
                "rescued": rescued,
                "f_S": rescued / expected if expected and len(subset) == expected else None,
            }
            r["ceiling_status"] = "incomplete" if expected != len(subset) else "waiting_for_cost"
    data = {
        "trajectories": configs,
        "replays": replay_rows,
        "probes": probe_rows,
        "excluded_by_budget": request["excluded"],
        "artifacts": artifact_log,
        "runs": request["runs"],
        "G_cost": {"status": "pending"},
        "H3": h3(configs, probe_rows),
        "protocol_sha256": code[plan.PROTOCOL],
    }
    decision(data)
    return data


def apply_costs(data, calibration):
    gate = calibration["G_cost"]
    data["G_cost"] = gate
    data["unit_costs"] = calibration["unit_costs"]
    if gate["status"] == "pass":
        for row in data["trajectories"].values():
            weights = calibration["unit_costs"].get(plan.case_key(row))
            if row["status"] != "complete" or not weights:
                continue

            def price(counts, keys):
                return sum(weights[k] * counts[k] for k in keys)

            w = price(row["counts"], OPERATIONS)
            k = price(row["counts"], OPERATIONS[1:])
            if w <= 0:
                continue
            row.update(
                W=w,
                s=k / w,
                rejected_work_share=(
                    sum(price(row["by_cause_counts"][c], OPERATIONS) for c in CAUSES) / w
                ),
            )
            if row.get("ceiling_status") == "waiting_for_cost":
                f = row["S_replay"]["f_S"]
                row["C"] = (k + (f or 0.0) * price(row["by_cause_counts"]["S"], OPERATIONS[:1])) / w
                row["ceiling_status"] = "complete"
    decision(data)
    return data


def _csv(path, fields, rows):
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write(data, out):
    out.mkdir(parents=True, exist_ok=True)
    (out / "pc_m2.json").write_text(
        json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    rows = list(data["trajectories"].values())
    _csv(
        out / "trajectories.csv",
        [
            "id",
            "status",
            "artifact_run",
            "accepted",
            "rejected",
            "seconds",
            "W",
            "s",
            "C",
            "rejected_work_share",
            *CAUSES,
        ],
        [r | r.get("causes", {}) for r in rows],
    )
    _csv(
        out / "probes.csv",
        [
            "trajectory",
            "id",
            "target_status",
            "target_iterations",
            "delta_fft_k",
            "fov_k",
            "pseudospectrum",
            "seconds",
        ],
        [
            p
            | {
                "trajectory": tag,
                "target_status": p["target"]["status"],
                "target_iterations": p["target"]["iterations"],
                "delta_fft_k": p["delta_fft"]["k"],
                "fov_k": p["fov"]["k"],
                "pseudospectrum": p["pseudospectrum"]["verdict"],
            }
            for tag, items in data["probes"].items()
            for p in items
        ],
    )
    _csv(
        out / "replays.csv",
        ["trajectory", "id", "reservoir", "rescued", "error_ratio", "failure", "seconds"],
        [p | {"trajectory": tag} for tag, items in data["replays"].items() for p in items],
    )
    lines = [
        "# PC-M2 results",
        "",
        f"G-cost: **{data['G_cost']['status']}**.",
        "",
        "| Quantity | Result |",
        "| --- | --- |",
    ]
    for k, value in (
        ("H1, ceiling", data["H1"]["status"]),
        ("H2, rejection causes", data["H2"]["status"]),
        ("H3, remainder", data["H3"]["delta_fft"]["status"]),
        ("H3, field of values", data["H3"]["fov"]["status"]),
        (
            "H4, joined D1/D4 configurations",
            str(sum(r["status"] == "complete" for r in data["H4"].values())),
        ),
        ("H5, observed trajectories", data["H5"]["trajectory_status"]),
        ("Next study", data["decision"]["next_study"]),
    ):
        lines += [f"| {k} | {value} |"]
    lines += [
        "",
        "Source: `pc_m2.json`, `/H1`–`/H5` and `/decision`.",
        "",
        "| Trajectory | Status | Accepted | Rejected | W | s | C |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        cells = [row.get(k) for k in ("id", "status", "accepted", "rejected", "W", "s", "C")]
        lines += [
            "| "
            + " | ".join(
                "—" if x is None else str(x) if not isinstance(x, float) else f"{x:.6g}"
                for x in cells
            )
            + " |"
        ]
    lines += [
        "",
        "Source: `pc_m2.json`, `/trajectories`.",
        "",
        "| Predictor | ρ | Abstentions | Status |",
        "| --- | ---: | ---: | --- |",
    ]
    for arm in ("delta_fft", "fov"):
        row = data["H3"][arm]
        lines += [
            f"| {arm} | {row['rho'] if row['rho'] is not None else '—'} | {row['abstentions']} | {row['status']} |"
        ]
    lines += ["", "Source: `pc_m2.json`, `/H3`.", ""]
    (out / "PC_M2_SUMMARY.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("history", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--calibration", type=Path)
    args = parser.parse_args()
    request = load(args.request)
    plan.validate(request)
    data = build(args.history, request)
    if args.calibration:
        apply_costs(data, load(args.calibration))
    write(data, args.output)


if __name__ == "__main__":
    main()
