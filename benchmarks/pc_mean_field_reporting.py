"""A2 checkpoint analysis, using identical arithmetic on hosted and laptop runs."""

import json
from collections import Counter, defaultdict
from datetime import datetime

from benchmarks import pc_mean_field_analysis as a
from benchmarks import pc_mean_field_runner as r

SOLVE_FIELDS = (
    "iterations",
    "converged",
    "breakdown",
    "physical_relative_residual",
    "physical_converged",
    "classification",
    "status",
    "rhs_zero",
)
SPLITTINGS = ("point_after_fft", "fft_after_point")


def grouped(plan, pooled):
    rows = {}
    for key, step in plan["steps"].items():
        state = plan["states"][step["state"]]
        rows[key] = state | step | {"solves": defaultdict(dict)}
    for record in pooled.values():
        key, kind, arm, rhs = record["item"]
        row = rows[key]
        for field in ("fallback_modes", "covariates", "relative_frobenius_defect"):
            if field in record:
                row[field] = record[field]
        if kind == "solve":
            row["solves"][arm][rhs] = {f: record[f] for f in SOLVE_FIELDS}
        else:
            row.setdefault("fov", {})[arm] = record["fov"]
    result = []
    for row in rows.values():
        if not row["solves"]:
            continue
        for arm in (*r.ARMS, *SPLITTINGS):
            row["solves"].setdefault(arm, {})
        if set(row.get("fov", {})) != set(r.ARMS):
            row.pop("fov", None)
        result.append(row)
    return result


def requirements(plan):
    needs = {k: set() for k in ("H1", "H2", "H3", "H4", "H7", "H8a")}
    per_h2 = defaultdict(set)
    probes = {item[0] for item in plan["items"] if item[1] == "probe"}
    for item in plan["items"]:
        key, kind, arm, _ = item
        step = plan["steps"][key]
        s = plan["states"][step["state"]]
        ident = r.item_id(item)
        if kind == "probe" or (key in probes and arm in r.ARMS):
            needs["H7"].add(ident)
        if kind != "solve":
            continue
        if arm == a.MF and s["basis"] == "periodic":
            needs["H8a"].add(ident)
        if s["rtol"] is None:
            if arm == a.MF:
                needs["H1"].add(ident)
            continue
        if step["h_rho"] >= 1 and arm in r.ARMS:
            system = s["system"] + ("/dct" if s["basis"] == "dct" else "")
            needs["H2"].add(ident)
            per_h2[system].add(ident)
        if arm == a.MF and s["basis"] == "periodic" and step["step"] != "visited":
            needs["H3"].add(ident)
        if step["h_rho"] >= 3 and arm in (a.FFT, *SPLITTINGS):
            needs["H4"].add(ident)
    return needs, per_h2


def assessable_h8b(plan):
    groups = plan["triage"].get("H8b_eligible", [])
    return any(row["states"] >= 5 for row in groups)


def completion(need, pooled):
    missing = len(need - pooled.keys())
    return {
        "required": len(need),
        "missing": missing,
        "state": "incomplete" if missing else "complete",
    }


def hypotheses(plan, pooled, h6):
    rows = grouped(plan, pooled)
    complete, groups = requirements(plan)
    verdicts = a.assess(rows, [], True)
    ready = {k: completion(v, pooled) for k, v in complete.items()}
    for key in ("H1", "H3", "H4"):
        if ready[key]["missing"]:
            verdicts[key]["supported"] = None
    h5 = defaultdict(Counter)
    for row in plan["triage"].get("H5", []):
        key = row["system"] + ("/dct" if row["basis"] == "dct" else "")
        h5[key].update(visited=row["states"], ge_1=row["ge_1"])
    verdicts["H5"] = {"by_trajectory": plan["triage"].get("H5", []), "by_system": dict(h5)}
    by_system = verdicts["H2"]["by_system"]
    for system, ids in groups.items():
        entry = by_system.setdefault(system, {})
        entry.update(completion(ids, pooled))
        if entry["missing"]:
            entry["supported"] = None
        entry["visited"] = h5.get(system, {}).get("visited", 0)
        entry["visited_ge_1"] = h5.get(system, {}).get("ge_1", 0)

    without = a.assess(
        [row for row in rows if not any(row.get("fallback_modes", {}).values())], [], True
    )
    if ready["H1"]["missing"]:
        without["H1"]["supported"] = None
    for system, entry in without["H2"]["by_system"].items():
        if by_system[system]["missing"]:
            entry["supported"] = None
    verdicts["H1"]["without_fallback"] = without["H1"]
    verdicts["H2"]["without_fallback"] = without["H2"]
    verdicts["H8a"] = {
        "by_solve": verdicts["H8a"],
        "counts": dict.fromkeys(
            ("passed", "violation", "unassessable", "defective", "ineligible"), 0
        )
        | dict(Counter(verdicts["H8a"].values())),
    }
    if assessable_h8b(plan):
        # The fixed runner states have no qualifying group. Fail closed if a
        # different input tries to rely on the frozen A2.1 scope.
        raise ValueError("A2.1 H8b eligibility does not match the state snapshot")
    verdicts["H8b"] = {
        "state": "not assessable",
        "supported": None,
        "eligible_states": plan["triage"].get("H8b_eligible", []),
    }
    verdicts["H7"] = {
        label: entry for label, entry in verdicts["H7"].items() if entry["comparison"]["pairs"]
    }

    verdicts["H6"] = {"state": "laptop"}
    verdicts["decision"] = {"state": "laptop"}
    supported = [
        system
        for system, entry in by_system.items()
        if "/" not in system and entry.get("supported")
    ]
    if h6 is not None:
        digest = r.sha_bytes((r.canonical(plan) + "\n").encode())
        if (
            [v["session"] for v in h6] != [1, 2]
            or any(v["plan_sha256"] != digest for v in h6)
            or (
                datetime.fromisoformat(h6[1]["started_utc"])
                - datetime.fromisoformat(h6[0]["started_utc"])
            ).total_seconds()
            < 1800
        ):
            raise ValueError("H6 inputs are not the two pinned, separated sessions")
        timings = {}
        for payload in h6:
            h = a.assess(rows, [], True, laptop_costs=payload)["H6"]
            expected = {a.timing_key(s, a.MF) for s in plan["states"].values()}
            index = a.laptop_timing_index(payload)
            missing_timing = sum(k not in index or (*k[:3], a.FFT) not in index for k in expected)
            apply_ratio = (
                a.median(
                    [
                        index[k]["apply"]["median"] / index[(*k[:3], a.FFT)]["apply"]["median"]
                        for k in sorted(expected)
                    ]
                )
                if not missing_timing
                else None
            )
            apply_pass = apply_ratio <= 1.5 if apply_ratio is not None else None
            costs = {
                k: value
                for k, value in h["median_estimated_time_ratios_on_H2_systems"].items()
                if by_system[k.rsplit("/", 2)[0]].get("supported")
            }
            if ready["H2"]["missing"]:
                time_state, time_pass = "incomplete", None
            elif not any(entry.get("supported") for entry in by_system.values()):
                time_state, time_pass = "vacuous", True
            elif missing_timing:
                time_state, time_pass = "incomplete", None
            else:
                time_state = "complete"
                time_pass = bool(costs) and all(v is not None and v <= 1 for v in costs.values())
            timings[str(payload["session"])] = {
                "median_apply_ratio": apply_ratio,
                "apply_supported": apply_pass,
                "time_to_solution": costs,
                "time_state": time_state,
                "time_supported": time_pass,
                "missing_apply_configurations": missing_timing,
                "supported": (apply_pass and time_pass)
                if None not in (apply_pass, time_pass)
                else None,
            }
        values = [d["supported"] for d in timings.values()]
        h6_complete = None not in values
        verdicts["H6"] = {
            "state": "complete" if h6_complete else "incomplete",
            "supported": all(values) if h6_complete else None,
            "sessions": timings,
        }
        any_missing = len(plan["items"]) != len(pooled)
        decision = not any_missing and h6_complete
        design = bool(
            verdicts["H1"]["supported"]
            and verdicts["H3"]["supported"]
            and verdicts["H6"]["supported"]
            and len(supported) >= 2
        )
        verdicts["decision"] = {
            "state": "complete" if decision else "incomplete",
            "design_note_gate": design if decision else None,
            "systems_supporting_H2": supported,
            "H5_context": dict(h5),
        }
    return verdicts, ready, rows


def table(title, cols, rows, pointer):
    text = [
        f"## {title}",
        "",
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for row in rows:
        text.append("| " + " | ".join(str(x).replace("|", r"\|") for x in row) + " |")
    text.extend(("", f"Source: \x60pc_mean_field_study.json\x60, \x60{pointer}\x60.", ""))
    return text


def count_display(value):
    median = f"≥ {value['stored_median']}" if value["censored"] else value["median"]
    return f"{median} ({value['n_censored']} censored, {value['n_defective']} defective)"


def render(result):
    h = result["hypotheses"]
    text = [
        "# Mean-field preconditioner on visited states",
        "",
        "Only records from jobs passing G-host enter the registered analysis.",
        "",
    ]
    views = []
    for name in ("H1", "H2", "H3", "H4", "H5", "H6", "H7", "H8a", "H8b"):
        section = h[name]
        state = result["completeness"].get(name, {}).get("state")
        if state != "incomplete":
            flag = section.get("supported")
            state = (
                ("supported" if flag else "not supported")
                if flag is not None
                else section.get("state", "descriptive")
            )
        views.append((name, state, f"\x60/hypotheses/{name}\x60"))
    text.extend(table("Hypotheses", ("Name", "Result", "JSON path"), views, "/hypotheses"))
    text.extend(
        table(
            "H2 and visited-state relevance",
            ("System", "Supported", "Median groups passed", "MF no more", "Visited", "Visited ≥1"),
            [
                (
                    k,
                    v.get("supported"),
                    f"{v.get('median_threshold_cells', 0)}/{v.get('cells', 0)}",
                    f"{v.get('no_more', 0)}/{v.get('pairs', 0)}",
                    v["visited"],
                    v["visited_ge_1"],
                )
                for k, v in h["H2"]["by_system"].items()
            ],
            "/hypotheses/H2/by_system",
        )
    )
    text.extend(
        table(
            "Homogeneous exactness",
            ("Solves", "Largest defect", "Largest count", "Supported"),
            [(h["H1"][k] for k in ("solves", "max_defect", "max_iterations", "supported"))],
            "/hypotheses/H1",
        )
    )
    text.extend(
        table(
            "H2 matched cells",
            ("Cell", "Median ratio", "MF no more", "Censored", "Defective"),
            [
                (
                    k,
                    v["median_ratio"],
                    f"{v['no_more']}/{v['pairs']}",
                    v["n_censored"],
                    v["n_defective"],
                )
                for k, v in h["H2"]["by_cell"].items()
            ],
            "/hypotheses/H2/by_cell",
        )
    )
    text.extend(
        table(
            "H3 mesh comparisons",
            ("Comparison", "Baseline", "Finer", "Relative change", "Within 25%"),
            [
                (
                    k,
                    count_display(v["baseline_counts"]),
                    count_display(v["finer_counts"]),
                    v["relative_change"],
                    v["within_25_percent"],
                )
                for k, v in h["H3"]["comparisons"].items()
            ],
            "/hypotheses/H3/comparisons",
        )
    )
    text.extend(
        table(
            "H4 splitting",
            ("System", "Splitting order", "Splitting median", "FFT median", "More than FFT"),
            [
                (
                    system,
                    arm,
                    count_display(v["median_iterations"][arm]),
                    count_display(v["median_iterations"][a.FFT]),
                    v["more_than_fft"],
                )
                for system, both in h["H4"]["by_system"].items()
                for arm, v in both.items()
            ],
            "/hypotheses/H4/by_system",
        )
    )
    text.extend(
        table(
            "H5 relevance",
            (
                "System",
                "Grid",
                "Basis",
                "Driver",
                "rtol",
                "States",
                "Min",
                "Median",
                "Max",
                "≥1",
                "≥3",
                "≥10",
            ),
            (
                [
                    v[k]
                    for k in (
                        "system",
                        "N",
                        "basis",
                        "method",
                        "rtol",
                        "states",
                        "min",
                        "median",
                        "max",
                        "ge_1",
                        "ge_3",
                        "ge_10",
                    )
                ]
                for v in h["H5"]["by_trajectory"]
            ),
            "/hypotheses/H5/by_trajectory",
        )
    )
    text.extend(
        table(
            "H7 sampled geometry",
            (
                "State and step",
                "MF at least halves",
                "FFT origin separation",
                "MF origin separation",
            ),
            [
                (
                    k,
                    v["median_at_least_halved"],
                    v[a.FFT]["sampled_origin_separation"],
                    v[a.MF]["sampled_origin_separation"],
                )
                for k, v in h["H7"].items()
            ],
            "/hypotheses/H7",
        )
    )
    text.extend(
        table(
            "H8a outcomes",
            ("Outcome", "Solves"),
            h["H8a"]["counts"].items(),
            "/hypotheses/H8a/counts",
        )
    )
    text.extend(
        table(
            "G-host",
            ("Run", "Index", "CPU", "H1", "Within/other", "Classes", "Pooled"),
            [
                (
                    d["run_id"],
                    d["matrix_index"],
                    d["cpu_model"],
                    d["H1_identical"],
                    f"{d['within']}/{d['other']}",
                    d["classifications_agree"],
                    d["pooled"],
                )
                for d in result["G_host"]["jobs"]
            ],
            "/G_host/jobs",
        )
    )
    text.extend(
        table(
            "Solve classifications",
            ("Arm", "Valid", "Censored", "Defective"),
            [
                (arm, rows.get("valid", 0), rows.get("censored", 0), rows.get("defective", 0))
                for arm, rows in result["classifications"].items()
            ],
            "/classifications",
        )
    )
    if h["H6"].get("sessions"):
        text.extend(
            table(
                "H6 sessions",
                ("Session", "Apply ratio", "Apply supported", "Time clause", "Time supported"),
                [
                    (
                        k,
                        v["median_apply_ratio"],
                        v["apply_supported"],
                        v["time_state"],
                        v["time_supported"],
                    )
                    for k, v in h["H6"]["sessions"].items()
                ],
                "/hypotheses/H6/sessions",
            )
        )
    text.extend(
        [
            f"Decision status **{h['decision']['state']}**.",
            "",
            "Source: \x60pc_mean_field_study.json\x60, \x60/hypotheses/decision\x60.",
            "",
        ]
    )
    return "\n".join(text)


def diagnostic_figure(plan, pooled, out):
    if not pooled:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fields = ("sigma_min", "delta_mf", "r_infinity", "gamma_h_e_max")
    groups = defaultdict(list)
    for record in pooled.values():
        key, kind, arm, _ = record["item"]
        if kind != "solve":
            continue
        cv = record["covariates"]
        step = plan["steps"][key]
        values = {**cv, "gamma_h_e_max": step["gamma"] * step["tested_h"] * cv["e_max"]}
        for k in fields:
            value = values.get(k)
            if isinstance(value, (int, float)):
                groups[k, arm].append((value, record["iterations"]))
    fig, axes = plt.subplots(2, 2, layout="constrained", figsize=(10, 7))
    for k, ax in zip(fields, axes.flat, strict=True):
        for (field, arm), points in sorted(groups.items()):
            if field == k:
                x, y = zip(*points, strict=True)
                ax.scatter(x, y, s=4, alpha=0.25, label=arm)
        ax.set(xscale="symlog", xlabel=k, ylabel="Stored GMRES iterations")
        if ax.has_data():
            ax.legend()
    fig.savefig(out / "a2_covariates.svg", metadata={"Date": None})
    plt.close(fig)


def summarize(history, run_ids, out, h6_paths=None, smoke_check=False):
    plan, digest = r.existing_plan(history, run_ids)
    jobs = r.load_runs(plan, digest, history, run_ids)
    reference, hosts, pooled = r.pool_jobs(plan, jobs)
    if smoke_check:
        if not plan["smoke"] or len(jobs) != 2 or not all(v["complete_canary"] for v in hosts):
            raise ValueError("Smoke requires two completed analogue canaries")
        for (run_id, index), (meta, records) in jobs.items():
            published = history / str(run_id) / f"pc-canary-{index}"
            early_meta, early_rows = r.checkpoint_rows(published, digest)
            if (
                early_meta["status"] != "canary complete"
                or early_meta["run_id"] != run_id
                or early_meta["matrix_index"] != index
                or early_meta["code_blobs"] != meta["code_blobs"]
                or early_rows != [row for row in records if row["canary"]]
            ):
                raise ValueError("Early canary artifact differs from the sealed checkpoint")
        if not any(j["status"] == "stopped at soft budget" for j in hosts):
            raise ValueError("Smoke did not exercise the early-stop upload")
        if not any(j["status"] == "complete" for j in hosts):
            raise ValueError("Smoke did not complete the second job")
        if not all(j["pooled"] for j in hosts):
            raise ValueError("Smoke canaries did not pass G-host")
    h6 = [r.load(p) for p in h6_paths] if h6_paths else None
    h, status, rows = hypotheses(plan, pooled, h6)
    items = {r.item_id(x): x for x in plan["items"]}
    pending = sorted(set(items) - set(pooled))
    resume_shards = r.shard(plan, set(pending), smoke=plan["smoke"])
    if smoke_check and (not pending or not resume_shards or not pooled):
        raise ValueError("Smoke did not exercise a partial, resumable census")
    classes = defaultdict(Counter)
    for item in plan["items"]:
        if item[1] == "solve":
            classes[item[2]].update({"valid": 0, "censored": 0, "defective": 0})
    for record in pooled.values():
        if record["item"][1] == "solve":
            classes[record["item"][2]][a.classification(record)] += 1
    anomalies = {
        "defective": [],
        "fallback": [],
        "small_sigma": [],
        "H8a_violations": [k for k, v in h["H8a"]["by_solve"].items() if v == "violation"],
    }
    for ident, record in sorted(pooled.items()):
        if record["item"][1] == "solve" and a.classification(record) == "defective":
            anomalies["defective"].append(ident)
        if any(record.get("fallback_modes", {}).values()):
            anomalies["fallback"].append(ident)
        if record.get("covariates", {}).get("sigma_min", 1.0) < 1e-4:
            anomalies["small_sigma"].append(ident)

    separate = []
    for host in hosts:
        if host["pooled"]:
            continue
        _, records = jobs[host["run_id"], host["matrix_index"]]
        excluded = defaultdict(Counter)
        for record in records:
            if not record["canary"] and record["item"][1] == "solve":
                excluded[record["item"][2]][a.classification(record)] += 1
        separate.append(
            {
                "run_id": host["run_id"],
                "matrix_index": host["matrix_index"],
                "cpu_model": host["cpu_model"],
                "classifications": excluded,
            }
        )

    result = {
        "plan_sha256": digest,
        "counts": {"planned": len(items), "pooled": len(pooled), "missing": len(pending)},
        "missing": pending,
        "resumption": [len(s) for s in resume_shards],
        "G_host": {"reference": reference, "jobs": hosts, "separate_jobs": separate},
        "classifications": classes,
        "hypotheses": h,
        "completeness": status,
        "anomalies": anomalies,
        "trajectory_inventory": plan["inventory"],
        "apply_cost_sessions": h6,
        "provenance": {
            "runs": run_ids,
            "mode": "finalized" if h6 else "hosted",
            "code_blobs": plan["code_blobs"],
        },
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "pc_mean_field_study.json").write_text(
        json.dumps(a.json_safe(result), sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    (out / "PC_MF_SUMMARY.md").write_text(render(a.json_safe(result)))
    a.write_rows(out / "g_host.csv", hosts)
    a.write_rows(
        out / "solve_counts.csv",
        [
            {"arm": k, **{c: v.get(c, 0) for c in ("valid", "censored", "defective")}}
            for k, v in sorted(classes.items())
        ],
    )
    a.write_rows(
        out / "solves.csv",
        (
            {
                "id": ident,
                "run_id": q["run_id"],
                "matrix_index": q["matrix_index"],
                "arm": q["item"][2],
                "rhs": q["item"][3],
                **{k: q[k] for k in SOLVE_FIELDS},
                **q["covariates"],
            }
            for ident, q in sorted(pooled.items())
            if q["item"][1] == "solve"
        ),
    )
    if h6:
        a.write_rows(
            out / "apply_costs.csv",
            (
                {
                    "session": session["session"],
                    "seed": session["seed"],
                    **{k: row[k] for k in ("system", "N", "basis", "method")},
                    **{
                        f"{stage}_{stat}": val
                        for stage in ("apply", "matvec")
                        for stat, val in row[stage].items()
                    },
                }
                for session in h6
                for row in session["records"]
            ),
        )
    a.figures(rows, h, out)
    diagnostic_figure(plan, pooled, out)
    r.write_sums(
        out, sorted(p.name for p in out.iterdir() if p.is_file() and p.name != "SHA256SUMS")
    )
    print(f"{len(pooled)}/{len(items)} pooled, {len(pending)} pending", flush=True)
