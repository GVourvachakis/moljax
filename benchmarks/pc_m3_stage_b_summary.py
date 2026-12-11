"""Join Stage B records and apply the locked hypotheses without imputing data."""

import argparse
from pathlib import Path
from statistics import median

import numpy as np

from benchmarks import pc_m3_stage_b as st

ARMS = ("B0", "B1", "B2")
LOW = tuple(key for key in st.PRIMARY if st.CASES[key]["rtol"] == 1e-4)


def load_hosted(folder, revision):
    rows, fields = {}, {}
    for i, key in enumerate(st.JOBS):
        config, arm = key
        path = folder / f"{i:02}.npz"
        if not path.is_file():
            rows[key] = {"index": i, "config": config, "arm": arm, "status": "missing"}
            continue
        row, state = st.read_result(path)
        env = row["environment"]
        if (row["config"], row["arm"], row["index"]) != (*key, i):
            raise ValueError(f"incorrect output identity for {path.name}")
        if env["commit"] != revision or env["stage_b_protocol_sha256"] != st.sha(st.PROTOCOL):
            raise ValueError(f"inconsistent code or protocol for {path.name}")
        if str(env["run_id"]) != folder.name:
            raise ValueError(f"unexpected run ID for {path.name}")
        rows[key] = row | {"file": str(path.relative_to(st.ROOT)), "file_sha256": st.sha(path)}
        if row["status"] == "complete":
            if not state or not all(np.isfinite(v).all() for v in state.values()):
                raise ValueError(f"invalid completed state for {path.name}")
            fields[key] = state
    return rows, fields


def baseline_comparison(rows, baseline):
    result = {}
    for (config, arm), row in rows.items():
        if arm != "B0":
            continue
        old = baseline["trajectories"][config]
        if row["status"] != "complete" or old["status"] != "complete":
            result[config] = {"status": "not assessable"}
            continue
        solves = old["solves"].values()
        counts = old["counts"] | {
            "newton_iters": sum(s["corrections"] for s in solves),
            "exhausted_corrections": sum(s["exhausted"] for s in solves),
            "lin_iters": sum(int(k) * n for s in solves for k, n in s["krylov"].items()),
        }
        old_counts = {k: old[k] for k in ("accepted", "rejected")} | old["causes"] | counts
        current = {k: row[k] for k in ("accepted", "rejected")} | row["causes"] | row["counts"]
        differences = {
            k: {"PC_M2": v, "B0": current[k]} for k, v in old_counts.items() if current[k] != v
        }
        result[config] = {
            "status": "different" if differences else "exact",
            "differences": differences,
            "same_endpoint": old["endpoint_sha256"] == row["endpoint_sha256"],
            "accepted_h_PC_M2": {k: old["accepted_h"][k] for k in ("median", "p90")},
        }
    return result


def optional(path):
    return st.read(path) if path.is_file() else None


def unpack_timing(directory):
    result = {}
    projection = optional(directory / "projection.json") or {}
    for config in st.TIMED + st.CONTROLS:
        data = optional(directory / f"{config}.json") or {"records": []}
        repeat = (
            5
            if config in st.CONTROLS
            else (1 if config == st.TIMED[1] and projection.get("bdf2_reduced") else 3)
        )
        expected = ARMS if config in st.TIMED else ARMS[:2]
        assert [x["arm"] for x in data["records"]] == (list(expected) * repeat)[
            : len(data["records"])
        ]
        arms = {}
        for arm in expected:
            rows = [r for r in data["records"] if r["arm"] == arm]
            times = [r["seconds"] for r in rows if r["complete"]]
            summary = {"expected": repeat, "observed": len(rows), "complete": len(times) == repeat}
            if times:
                q1, q3 = np.quantile(times, [0.25, 0.75])
                summary |= {
                    "minimum": min(times),
                    "median": median(times),
                    "maximum": max(times),
                    "iqr": float(q3 - q1),
                }
            arms[arm] = summary
        result[config] = data | {"arms": arms}
    return result, projection


def error(fields, reference):
    if set(fields) != set(reference):
        raise ValueError("mismatched state fields")
    names = sorted(fields)
    if not all(fields[k].shape == reference[k].shape for k in names):
        raise ValueError("mismatched state shapes")
    y = np.concatenate([fields[k].ravel() for k in names])
    ref = np.concatenate([reference[k].ravel() for k in names])
    d = np.linalg.norm(ref)
    return float(np.linalg.norm(y - ref) / d) if d > 0 else None


def accuracy(fields):
    result = {}
    for key in LOW:
        high = key.replace("_0.0001_D1", "_1e-06_D1")
        result[key] = {
            ref: {
                arm: error(fields[key, arm], fields[high, ref])
                if (key, arm) in fields and (high, ref) in fields
                else None
                for arm in ARMS
            }
            for ref in ("B0", "B2")
        }
    return result


def state(ok):
    return "not assessable" if ok is None else "pass" if ok else "fail"


def comparisons(values, needed):
    if any(v is None for v in values.values()):
        return "not assessable"
    return state(sum(values.values()) >= needed)


def registered(rows, timing, errors):
    hypotheses = {}
    for arm, prime in (("B1", ""), ("B2", "′")):
        for hb, cutoff, path in (("HB1", 0.75, ("counts", "jvps")), ("HB2", 0.1, ("causes", "S"))):
            cells = {}
            for config in st.PRIMARY:
                a, b = rows[config, arm], rows[config, "B0"]
                cells[config] = (
                    a[path[0]][path[1]] <= cutoff * b[path[0]][path[1]]
                    if a["status"] == b["status"] == "complete"
                    else None
                )
            hypotheses[hb + prime] = {"status": comparisons(cells, 6), "comparisons": cells}
        cells = {}
        for config in st.TIMED:
            a, b = [timing[config]["arms"][a] for a in (arm, "B0")]
            cells[config] = a["maximum"] < b["minimum"] if a["complete"] and b["complete"] else None
        hypotheses["HB3" + prime] = {"status": comparisons(cells, 2), "comparisons": cells}
        references = {}
        for ref in ("B0", "B2"):
            tests, uninformative = {}, []
            for config in LOW:
                base, trial = [errors[config][ref][a] for a in ("B0", arm)]
                if base is not None and base >= 0.5:
                    uninformative.append(config)
                else:
                    tests[config] = (
                        trial <= 2 * base if base is not None and trial is not None else None
                    )
            references[ref] = {
                "status": comparisons(tests, 3) if len(tests) >= 3 else "not assessable",
                "comparisons": tests,
                "not_informative": uninformative,
            }
        statuses = [r["status"] for r in references.values()]
        hypotheses["HB4" + prime] = {
            "status": "fail"
            if "fail" in statuses
            else "not assessable"
            if "not assessable" in statuses
            else "pass",
            "references": references,
        }
    controls = {}
    for config in st.CONTROLS:
        a, b = [rows[config, arm] for arm in ("B1", "B0")]
        equal = (
            all(a[k] == b[k] for k in ("accepted", "rejected"))
            if a["status"] == b["status"] == "complete"
            else None
        )
        ta, tb = [timing[config]["arms"][arm] for arm in ("B1", "B0")]
        ratio = ta["median"] / tb["median"] if ta["complete"] and tb["complete"] else None
        controls[config] = {
            "counts_equal": equal,
            "median_ratio": ratio,
            "no_regression": ratio <= 1.10 if ratio is not None else None,
        }
    checks = [v for a in controls.values() for v in (a["counts_equal"], a["no_regression"])]
    hypotheses["HB5"] = {
        "status": state(False if False in checks else None if None in checks else True),
        "controls": controls,
    }
    return hypotheses


def decision(h):
    h1, h3, h4, h5 = (h[k]["status"] for k in ("HB1", "HB3", "HB4", "HB5"))
    if h1 == "fail":
        return "The registered table nominates a reaction-aware preconditioner design note. A shift to larger failed steps is not established by HB1 alone."
    if h1 == "pass" and h3 == "fail":
        return "The registered table nominates examining cheaper orthogonalization using M. The measurements do not identify the dominant wall-time cause."
    if h1 == h3 == h4 == "pass":
        if h5 == "pass":
            return "The registered table nominates a design note on restart-free GMRES within the budget, as a default or a documented setting."
        if any(c["no_regression"] is False for c in h["HB5"]["controls"].values()):
            return "The registered table nominates a per-model setting and a cheaper orthogonalization design note."
    return "No registered decision row is established by these outcomes."


def make_summary(folder, local, revision):
    rows, fields = load_hosted(folder, revision)
    timing, projection = unpack_timing(local)
    errors = accuracy(fields)
    h = registered(rows, timing, errors)
    return {
        "revision": revision,
        "protocol_sha256": st.sha(st.PROTOCOL),
        "hosted_run": int(folder.name),
        "route": "31 small endpoint-and-count NPZ bundles via GitHub Contents API commits on this branch",
        "counts": {f"{config}/{arm}": row for (config, arm), row in rows.items() if arm != "BX"},
        "BX": rows[st.TIMED[0], "BX"],
        "b0_reproducibility": baseline_comparison(rows, st.read(st.BASELINE)),
        "accuracy": errors,
        "timing": timing,
        "projection": projection,
        "laptop_window": optional(local / "browser.json"),
        "M": {str(n): optional(local / f"micro-{n}.json") for n in (64, 128)},
        "hypotheses": h,
        "decision": decision(h),
        "deviations": [
            "BX has no stock-core solve. Its smoke reference is the unchanged controller loop with the same exact LU corrections and no work-count observer.",
            "Accuracy uses the stored full final states, including periodic padding.",
            "Incomplete trajectories or timed repetitions do not support a hypothesis. HB5 reports count equality and the wall-time limit separately and does not support a general recommendation unless both hold.",
            "The decision table is read as selecting follow-up work. M does not isolate a causal wall-time share, failed work does not by itself establish a shift in failed step sizes, and BX is a descriptive counterfactual, not a universal bound.",
        ]
        + (
            ["The registered budget rule reduced the BDF2 session to one repetition per arm."]
            if projection.get("bdf2_reduced")
            else []
        ),
    }


def table(headers, rows, pointer):
    def cell(x):
        return "—" if x is None else f"{x:.6g}" if isinstance(x, float) else str(x)

    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(map(cell, row)) + " |" for row in rows),
        "",
        f"Source: `pc_m3_stage_b.json`, `{pointer}`.",
        "",
    ]


def hosted_counts(counts):
    rows = []
    for r in counts.values():
        vals = [r.get(k) for k in ("config", "arm", "status", "accepted", "rejected")]
        vals += [r.get("causes", {}).get(k) for k in st.CAUSES]
        vals += [r.get("counts", {}).get(k) for k in st.OPERATIONS]
        vals += [(r.get("accepted_h") or {}).get(k) for k in ("median", "p90")] + [
            r.get("runner_seconds"),
            r.get("environment", {}).get("cpu_model"),
        ]
        rows.append(vals)
    return table(
        [
            "Configuration",
            "Arm",
            "Status",
            "Accepted",
            "Rejected",
            *st.CAUSES,
            "JVPs",
            "P applies",
            "Residuals",
            "Krylov",
            "Exhausted",
            "Newton",
            "h median",
            "h p90",
            "Runner s",
            "Runner CPU model",
        ],
        rows,
        "/counts",
    )


def render(data):
    text = [
        "# PC-M3 Stage B",
        "",
        data["decision"],
        "",
        "Source: `pc_m3_stage_b.json`, `/hypotheses` and `/decision`.",
        "",
        "## Registered outcomes",
        "",
    ]
    text += table(
        ["Hypothesis", "Status"],
        [(k, v["status"]) for k, v in data["hypotheses"].items()],
        "/hypotheses",
    )
    text += ["## Hosted counts", ""]
    text += hosted_counts(data["counts"])
    text += ["## B0 comparison with PC-M2", ""]
    text += table(
        ["Configuration", "Counts", "Identical endpoint"],
        [(k, v["status"], v.get("same_endpoint")) for k, v in data["b0_reproducibility"].items()],
        "/b0_reproducibility",
    )
    text += ["## Laptop wall time", ""]
    text += table(
        ["Configuration", "Arm", "Records", "Min s", "Median s", "Max s", "IQR s"],
        [
            [c, a, *[v.get(k) for k in ("observed", "minimum", "median", "maximum", "iqr")]]
            for c, r in data["timing"].items()
            for a, v in r["arms"].items()
        ],
        "/timing",
    )
    text += ["## Accuracy on the rtol 1e-4 primary configurations", ""]
    text += table(
        ["Configuration", "Reference at rtol 1e-6", "e(B0)", "e(B1)", "e(B2)"],
        [
            [c, ref, *(e[a] for a in ARMS)]
            for c, r in data["accuracy"].items()
            for ref, e in r.items()
        ],
        "/accuracy",
    )
    text += ["## Descriptive cycle microbenchmark M", ""]
    text += table(
        ["N", "m", "k", "Median s", "IQR s", "Status"],
        [
            [n, *[r.get(k) for k in ("m", "k", "median", "iqr", "status")]]
            for n, result in data["M"].items()
            if result
            for r in result["records"]
        ],
        "/M",
    )
    x = data["BX"]
    text += [
        "## BX and execution notes",
        "",
        f"BX was {x['status']}. Runner wall time was {x.get('runner_seconds', '—')} s. "
        f"Accepted and rejected attempts were {x.get('accepted', '—')} and {x.get('rejected', '—')}.",
        "",
        "Source: `pc_m3_stage_b.json`, `/BX`.",
        "",
        *[f"- {d}" for d in data["deviations"]],
        "",
        "Source: `pc_m3_stage_b.json`, `/deviations`.",
        "",
    ]
    return "\n".join(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hosted", type=Path)
    parser.add_argument("laptop", type=Path)
    parser.add_argument("revision")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = make_summary(args.hosted, args.laptop, args.revision)
    st.dump(args.output / "pc_m3_stage_b.json", result)
    (args.output / "PC_M3_STAGE_B_SUMMARY.md").write_text(render(result))


if __name__ == "__main__":
    main()
