"""Verify the registered Stage E records and apply HE1–HE3."""

import argparse
from pathlib import Path
from statistics import median

import numpy as np

from benchmarks import pc_m3_stage_e as study
from benchmarks.pc_m3_stage_c import difference
from benchmarks.pc_m3_stage_d_summary import fmt, stats, status

base = study.base
CLOSEOUT_HEADING = "## Descriptive notes (not registered; no outcome changes)"


def load_hosted(run, revision):
    root = base.RESULTS / "stage_e_raw" / run
    pairs, controls = {}, {}
    for index, config in enumerate(study.CASES):
        primary = config in base.PRIMARY
        required = study.PAIRED_ARMS if primary else ("E",)
        rows, fields = {}, {}
        for arm in required:
            path = root / f"{index:02}-{arm}.npz"
            if not path.is_file():
                rows[arm] = {"status": "missing"}
                continue
            row, endpoint = base.read_result(path)
            env = row["environment"]
            if (
                (row["index"], row["config"], row["arm"]) != (index, config, arm)
                or row["solver"] != study.linear_solver(arm)
                or env["commit"] != revision
                or str(env["run_id"]) != run
                or env["stage_e_protocol_sha256"] != base.sha(study.PROTOCOL)
            ):
                raise ValueError(f"mismatched measurement identity in {path.name}")
            rows[arm] = row | {"path": str(path.relative_to(base.ROOT)), "sha256": base.sha(path)}
            if row["status"] == "complete":
                if not endpoint or not all(np.isfinite(v).all() for v in endpoint.values()):
                    raise ValueError(f"invalid endpoint in {path.name}")
                fields[arm] = endpoint
        cpus = {row["environment"]["cpu_model"] for row in rows.values() if "environment" in row}
        if len(cpus) > 1:
            raise ValueError(f"{config} was not measured on one CPU model")
        pair = {"arms": rows, "cpu_model": next(iter(cpus), None)}
        if not primary:
            controls[config] = pair
            continue
        complete = set(fields) == set(required)
        pair |= {
            "jvp_ratio": rows["E"]["counts"]["jvps"] / rows["D1"]["counts"]["jvps"]
            if complete
            else None,
            "interior_endpoint_relative_l2": difference(fields["E"], fields["D1"])["relative_l2"]
            if complete
            else None,
        }
        pairs[config] = pair
    return pairs, controls


def load_timing(directory, revision, projection, stage_b):
    result = {}
    for config in base.CONTROLS + base.TIMED:
        controls = config in base.CONTROLS
        expected = 5 if controls else projection["repetitions"][config]
        arms = study.CONTROL_ARMS if controls else study.TIMED_ARMS
        file = directory / f"{config}.json"
        data = base.read(file) if file.exists() else {"config": config, "records": []}
        if file.exists() and (
            data["config"] != config
            or data["environment"]["commit"] != revision
            or data["environment"]["stage_e_protocol_sha256"] != base.sha(study.PROTOCOL)
            or not base.mf.is_laptop_environment(data["environment"])
        ):
            raise ValueError(f"mismatched timing identity in {file.name}")
        actual = [r["arm"] for r in data["records"]]
        if actual != (list(arms) * expected)[: len(actual)]:
            raise ValueError(f"incorrect timing prefix in {file.name}")
        result[config] = data | {
            "arms": {
                arm: stats([r for r in data["records"] if r["arm"] == arm], expected)
                for arm in arms
            }
        }
        if not controls:
            result[config]["Stage_B_B0"] = stage_b["timing"][config]["arms"]["B0"]
    return result


def registered(pairs, timing):
    control_ratios = {
        config: a["E"]["median"] / a["D0"]["median"]
        if a["E"]["complete"] and a["D0"]["complete"]
        else None
        for config in base.CONTROLS
        for a in (timing[config]["arms"],)
    }
    he1 = {
        config: None if ratio is None else ratio <= 1.05 for config, ratio in control_ratios.items()
    }

    he2_detail = {}
    for config in base.TIMED:
        t = timing[config]
        e, ref, b0 = t["arms"]["E"], t["arms"]["D1"], t["Stage_B_B0"]
        enough = e["complete"] and ref["complete"] and b0["complete"]
        he2_detail[config] = {
            "pass": (e["median"] <= 1.05 * ref["median"] and e["maximum"] < b0["minimum"])
            if enough
            else None,
            "E_over_D1_median": e["median"] / ref["median"] if enough else None,
            "E_maximum": e.get("maximum"),
            "Stage_B_B0_minimum": b0.get("minimum"),
        }
    completed = [pair for pair in pairs.values() if pair["jvp_ratio"] is not None]
    jvp_passes = sum(row["jvp_ratio"] <= 1.10 for row in completed)
    endpoint_passes = sum(row["interior_endpoint_relative_l2"] <= 1e-6 for row in completed)
    he3 = (
        "not assessable"
        if len(completed) != len(base.PRIMARY)
        else "pass"
        if jvp_passes >= 7 and endpoint_passes == len(base.PRIMARY)
        else "fail"
    )
    return {
        "HE1": {"status": status(he1), "ratios": control_ratios, "limit": 1.05, "by_control": he1},
        "HE2": {
            "status": status({c: row["pass"] for c, row in he2_detail.items()}),
            "median_ratio_limit": 1.05,
            "by_configuration": he2_detail,
        },
        "HE3": {
            "status": he3,
            "completed_pairs": len(completed),
            "jvp_passes": jvp_passes,
            "endpoint_passes": endpoint_passes,
            "jvp_threshold": 1.10,
            "jvp_required": 7,
            "endpoint_threshold": 1e-6,
        },
    }


def decision(h):
    verdicts = tuple(h[key]["status"] for key in ("HE1", "HE2", "HE3"))
    if verdicts == ("pass", "pass", "pass"):
        return "Propose growth instead of restarting when a cycle ends unconverged."
    if verdicts[0] == "fail" or (verdicts[0] == "pass" and "fail" in verdicts[1:]):
        return "The per-model restart setting stands. Report solver E as an observation."
    return "The Stage E recommendation is not assessable. The Stage D decision stands."


def digest_set(records, arm):
    return {r["endpoint_sha256"] for r in records if r["complete"] and r["arm"] == arm}


def digest_match(left, right):
    if not left or not right:
        return None
    return len(left) == 1 and left == right


def descriptive(pairs, controls, timing, stage_b):
    laptop, hosted, direct = {}, {}, {}
    for config, t in timing.items():
        records = t["records"]
        e = digest_set(records, "E")
        in_controls = config in base.CONTROLS
        d0 = (
            digest_set(records, "D0")
            if in_controls
            else digest_set(stage_b["timing"][config]["records"], "B0")
        )
        laptop[config] = {
            "E_eq_D0": digest_match(e, d0),
            "E_eq_D1": digest_match(e, digest_set(records, "D1")),
            "D0_source": "Stage E laptop D0" if in_controls else "Stage B laptop B0",
        }
        if in_controls:
            a = t["arms"]
            direct[config] = (
                a["D0d"]["median"] / a["D0"]["median"]
                if (a["D0d"]["complete"] and a["D0"]["complete"])
                else None
            )
    for config, pair in (pairs | controls).items():
        e = pair["arms"]["E"]
        ref0 = stage_b["counts"][f"{config}/B0"]
        ref1 = pair["arms"]["D1"] if config in pairs else stage_b["counts"][f"{config}/B1"]
        good = e["status"] == "complete"
        hosted[config] = {
            "E_eq_D0": e["endpoint_sha256"] == ref0["endpoint_sha256"]
            if good and ref0["status"] == "complete"
            else None,
            "E_eq_D1": e["endpoint_sha256"] == ref1["endpoint_sha256"]
            if good and ref1["status"] == "complete"
            else None,
            "D0_source": "Stage B hosted B0",
            "D1_source": "Stage E paired D1" if config in pairs else "Stage B hosted B1",
            "E_cpu": pair["cpu_model"],
            "D0_cpu": ref0["environment"]["cpu_model"],
            "D1_cpu": ref1.get("environment", {}).get("cpu_model"),
            "grown_cycles": e["counts"]["grown_cycles"] if good else None,
        }
    return {"laptop": laptop, "hosted": hosted, "laptop_D0d_over_D0": direct}


def attempt_count(row):
    return row["accepted"] + row["rejected"]


def realization(row, host, stage, source):
    return {
        "stage": stage,
        "arm": row["arm"],
        "host": host,
        "accepted": row["accepted"],
        "rejected": row["rejected"],
        "endpoint_sha256": row["endpoint_sha256"],
        "source": source,
    }


def cn_realizations(stage_b, stage_d, stage_e):
    realizations = {}
    for config in (base.TIMED[0], base.TIMED[0].replace("_64_", "_128_")):
        rows = []
        sources = (
            ("B", stage_b, ("B1",), ("B1",)),
            ("D", stage_d, ("D1", "D1v"), ("D1v",)),
            ("E", stage_e, ("D1", "E"), ("D1", "E")),
        )
        for stage, doc, laptop_arms, hosted_arms in sources:
            timing = doc["timing"].get(config, {})
            for index, row in enumerate(timing.get("records", ())):
                if row["complete"] and row["arm"] in laptop_arms:
                    rows.append(
                        realization(
                            row, timing["environment"]["host"], stage,
                            f"/timing/{config}/records/{index}",
                        )
                    )
            for arm in hosted_arms:
                if stage == "B":
                    source = f"/counts/{config}~1{arm}"
                    row = doc["counts"][f"{config}/{arm}"]
                else:
                    source = f"/hosted_pairs/{config}/arms/{arm}"
                    row = doc["hosted_pairs"][config]["arms"][arm]
                if row["status"] == "complete":
                    rows.append(realization(row, row["environment"]["cpu_model"], stage, source))
        realizations[config] = rows
    return realizations


def closeout_descriptive(doc, stage_b, stage_d):
    laptop = {}
    against_default = {}
    for config in base.TIMED:
        timing = doc["timing"][config]
        previous = stage_b["timing"][config]["arms"]
        laptop[config] = {}
        for arm in ("D1", "E"):
            groups = {}
            for row in timing["records"]:
                if row["complete"] and row["arm"] == arm:
                    key = (row["accepted"], row["rejected"], row["endpoint_sha256"])
                    groups.setdefault(key, []).append(row["seconds"])
            laptop[config][arm] = [
                {
                    "accepted": a,
                    "rejected": r,
                    "endpoint_sha256": digest,
                    "repetitions": len(seconds),
                    "median_seconds": median(seconds),
                    "median_seconds_per_attempt": median(seconds) / (a + r),
                }
                for (a, r, digest), seconds in groups.items()
            ]
        if timing["arms"]["E"]["complete"] and timing["arms"]["D1"]["complete"]:
            against_default[config] = {
                "E_over_stage_B_B0": timing["arms"]["E"]["median"] / previous["B0"]["median"],
                "stage_B_B1_median_seconds": previous["B1"]["median"],
                "stage_E_D1_median_seconds": timing["arms"]["D1"]["median"],
            }

    pairs = doc["hosted_pairs"]
    cycles = {}
    runner_time = {}
    for config, pair in (pairs | doc["hosted_controls"]).items():
        cycles[config] = {}
        for arm, row in pair["arms"].items():
            if row["status"] == "complete":
                ops = row["counts"]
                if ops["newton_iters"]:
                    cycles[config][arm] = (ops["jvps"] - ops["lin_iters"]) / ops["newton_iters"]
        if config in pairs and all(r["status"] == "complete" for r in pair["arms"].values()):
            d1, e = (pair["arms"][arm] for arm in ("D1", "E"))
            ratio = e["runner_seconds"] / d1["runner_seconds"]
            runner_time[config] = {
                "E_over_D1_seconds": ratio,
                "E_over_D1_seconds_per_attempt": ratio * attempt_count(d1) / attempt_count(e),
            }
    return {
        "schnakenberg_laptop_realizations": laptop,
        "hosted_extra_jvps_per_newton_iteration": cycles,
        "hosted_time_ratios": runner_time,
        "rounding_equivalent_realizations": cn_realizations(stage_b, stage_d, doc),
        "against_default": against_default,
    }


def table(title, header, rows, path, extra="", level="##"):
    yield f"{level} {title}"
    yield ""
    yield "| " + " | ".join(header) + " |"
    yield "| " + " | ".join("---" for _ in header) + " |"
    yield from ("| " + " | ".join(map(str, row)) + " |" for row in rows)
    yield ""
    yield f"Source: `pc_m3_stage_e.json`, `{path}`{extra}."
    yield ""


def hosted_rows(pairs):
    for config, pair in pairs.items():
        for arm, row in pair["arms"].items():
            values = [config, pair["cpu_model"] or "unavailable", arm]
            if row["status"] == "complete":
                counts = row["counts"]
                values += [
                    row["accepted"],
                    row["rejected"],
                    *(row["causes"][k] for k in base.CAUSES),
                    *(counts[k] for k in base.OPERATIONS),
                    counts.get("grown_cycles", "—"),
                    fmt(row["runner_seconds"]),
                ]
            else:
                values += [row["status"], *([""] * 13)]
            yield values


def timing_rows(timing):
    for config, row in timing.items():
        for arm, s in row["arms"].items():
            complete_count = sum(r["complete"] for r in row["records"] if r["arm"] == arm)
            yield (
                config,
                arm,
                f"{complete_count}/{s['expected']}",
                *(fmt(s.get(key)) for key in ("minimum", "median", "maximum", "iqr")),
            )


def render_closeout(notes):
    yield ""
    yield CLOSEOUT_HEADING
    yield ""
    yield from table(
        "Laptop Schnakenberg realizations",
        ("Configuration", "Arm", "Repetitions", "Accepted", "Rejected", "Endpoint digest",
         "Median s", "Median ms per attempt"),
        (
            (config, arm, r["repetitions"], r["accepted"], r["rejected"],
             f'`{r["endpoint_sha256"]}`', f'{r["median_seconds"]:.3f}',
             f'{1000 * r["median_seconds_per_attempt"]:.2f}')
            for config, arms in notes["schnakenberg_laptop_realizations"].items()
            for arm, rows in arms.items()
            for r in rows
        ),
        "/descriptive/schnakenberg_laptop_realizations", level="###",
    )
    yield "One initial JVP and one residual-check JVP per cycle imply one cycle per solve on average when the ratio is 2."
    yield ""
    yield from table(
        "Hosted extra JVPs per Newton iteration",
        ("Configuration", "Arm", "(JVPs − Krylov iterations) / Newton iterations"),
        (
            (config, arm, f"{ratio:.4f}")
            for config, arms in notes["hosted_extra_jvps_per_newton_iteration"].items()
            for arm, ratio in arms.items()
        ),
        "/descriptive/hosted_extra_jvps_per_newton_iteration", level="###",
    )
    yield "Runner timing is descriptive. It includes compilation and the observer, with arms run in sequence."
    yield ""
    yield from table(
        "Hosted runner time",
        ("Configuration", "E / D1 seconds", "E / D1 seconds per attempt"),
        (
            (config, f'{r["E_over_D1_seconds"]:.3f}', f'{r["E_over_D1_seconds_per_attempt"]:.3f}')
            for config, r in notes["hosted_time_ratios"].items()
        ),
        "/descriptive/hosted_time_ratios", level="###",
    )
    yield "Stage D's hosted pairs contained D1v and D1vg. The no-restart comparison below uses the D1v records."
    yield ""
    yield from table(
        "Rounding-equivalent realizations",
        ("Configuration", "Stage", "Arm", "Host or CPU model", "Accepted", "Rejected",
         "Endpoint digest", "Pointer in stage JSON"),
        (
            (config, r["stage"], r["arm"], r["host"], r["accepted"], r["rejected"],
             f'`{r["endpoint_sha256"]}`', f'`{r["source"]}`')
            for config, rows in notes["rounding_equivalent_realizations"].items()
            for r in rows
        ),
        "/descriptive/rounding_equivalent_realizations", level="###",
    )
    yield from table(
        "Against the laptop default",
        ("Configuration", "E / Stage B B0 median", "Stage B B1 median s", "Stage E D1 median s"),
        (
            (config, f'{r["E_over_stage_B_B0"]:.3f}', f'{r["stage_B_B1_median_seconds"]:.1f}',
             f'{r["stage_E_D1_median_seconds"]:.1f}')
            for config, r in notes["against_default"].items()
        ),
        "/descriptive/against_default", level="###",
    )


def render(doc):
    run, revision = doc["hosted_run"], doc["revision"]
    h = doc["hypotheses"]
    yes = {True: "yes", False: "no", None: "unavailable"}
    lines = [
        "# PC-M3 Stage E summary",
        "",
        doc["decision"],
        "",
        "Source: `pc_m3_stage_e.json`, `/decision`.",
        "",
        f"The [hosted workflow](https://github.com/GVourvachakis/moljax/actions/runs/{run}) at `{revision}` returned the paired and control checkpoints as fork Git commits.",
        "",
        "Source: `pc_m3_stage_e.json`, `/hosted_run`, `/revision` and `/route`.",
        "",
        *table(
            "Registered hypotheses",
            ("Hypothesis", "Status", "Comparison"),
            (
                ("HE1", h["HE1"]["status"], "Control E/D0 median ratios"),
                (
                    "HE2",
                    h["HE2"]["status"],
                    "Schnakenberg E/D1 medians and E maximum against Stage B B0 minimum",
                ),
                (
                    "HE3",
                    h["HE3"]["status"],
                    f"{h['HE3']['jvp_passes']} JVP and {h['HE3']['endpoint_passes']} endpoint passes from {h['HE3']['completed_pairs']} pairs",
                ),
            ),
            "/hypotheses",
        ),
        *table(
            "Control ratios",
            ("Configuration", "E / D0", "D0d / D0"),
            (
                (
                    config,
                    fmt(h["HE1"]["ratios"][config]),
                    fmt(doc["descriptive"]["laptop_D0d_over_D0"][config]),
                )
                for config in base.CONTROLS
            ),
            "/hypotheses/HE1/ratios",
            ", and `pc_m3_stage_e.json`, `/descriptive/laptop_D0d_over_D0`",
        ),
        *table(
            "Timed Schnakenberg comparisons",
            ("Configuration", "E / D1 median", "E maximum s", "Stage B B0 minimum s"),
            (
                (
                    config,
                    fmt(row["E_over_D1_median"]),
                    fmt(row["E_maximum"]),
                    fmt(row["Stage_B_B0_minimum"]),
                )
                for config, row in h["HE2"]["by_configuration"].items()
            ),
            "/hypotheses/HE2/by_configuration",
            ", and `pc_m3_stage_b.json`, `/timing`",
        ),
    ]
    header = (
        "Configuration",
        "Runner CPU",
        "Arm",
        "Accepted",
        "Rejected",
        "S",
        "E rejection",
        "O",
        "O-terminal",
        "JVPs",
        "Applies",
        "Residuals",
        "Krylov iterations",
        "Exhausted",
        "Newton iterations",
        "Grown cycles",
        "Runner s",
    )
    lines.extend(
        table("Hosted pairs and counts", header, hosted_rows(doc["hosted_pairs"]), "/hosted_pairs")
    )
    lines.extend(
        table("Hosted controls", header, hosted_rows(doc["hosted_controls"]), "/hosted_controls")
    )
    lines.extend(
        table(
            "Paired interior endpoints",
            ("Configuration", "E / D1 JVPs", "Relative interior difference"),
            (
                (config, fmt(row["jvp_ratio"]), fmt(row["interior_endpoint_relative_l2"]))
                for config, row in doc["hosted_pairs"].items()
            ),
            "/hosted_pairs",
        )
    )
    lines.extend(
        table(
            "Laptop wall time",
            ("Configuration", "Arm", "Repetitions", "Minimum s", "Median s", "Maximum s", "IQR s"),
            timing_rows(doc["timing"]),
            "/timing",
        )
    )
    lines.extend(
        table(
            "Laptop endpoint identity",
            ("Configuration", "E equals D0", "E equals D1", "D0 reference"),
            (
                (config, yes[row["E_eq_D0"]], yes[row["E_eq_D1"]], row["D0_source"])
                for config, row in doc["descriptive"]["laptop"].items()
            ),
            "/descriptive/laptop",
            ", and `pc_m3_stage_b.json`, `/timing`",
        )
    )
    lines.extend(
        table(
            "Hosted endpoint identity",
            (
                "Configuration",
                "E equals D0",
                "E equals D1",
                "D0 reference",
                "D1 reference",
                "Grown cycles",
            ),
            (
                (
                    config,
                    yes[row["E_eq_D0"]],
                    yes[row["E_eq_D1"]],
                    row["D0_source"],
                    row["D1_source"],
                    row["grown_cycles"],
                )
                for config, row in doc["descriptive"]["hosted"].items()
            ),
            "/descriptive/hosted",
            ", and `pc_m3_stage_b.json`, `/counts`",
        )
    )
    lines.extend(
        (
            "## Protocol and execution notes",
            "",
            doc["introductory_qualification"],
            "",
            "Source: `pc_m3_stage_e.json`, `/introductory_qualification`, and `pc_m3_stage_d.json`, `/descriptive/endpoint_identity`.",
            "",
            f"The laptop block completed {doc['projection']['completed_laptop_trajectories']} trajectories "
            f"in {doc['projection']['actual_wall_seconds']} s of elapsed wall time.",
            "",
            "Source: `pc_m3_stage_e.json`, `/projection/completed_laptop_trajectories` and "
            "`/projection/actual_wall_seconds`.",
            "",
            *(f"- {text}" for text in doc["deviations"]),
            "",
            "Source: `pc_m3_stage_e.json`, `/deviations` and `/projection`.",
            "",
        )
    )
    if "schnakenberg_laptop_realizations" in doc["descriptive"]:
        lines.extend(render_closeout(doc["descriptive"]))
    return "\n".join(lines)


def add_closeout(doc, stage_b, existing=False):
    stage_d = base.read(base.RESULTS / "pc_m3_stage_d.json")
    doc["descriptive"].update(closeout_descriptive(doc, stage_b, stage_d))
    path = base.RESULTS / "PC_M3_STAGE_E_SUMMARY.md"
    if existing:
        # The committed JSON sorts keys. Keep the original table ordering in Markdown.
        prefix = path.read_text().partition("\n" + CLOSEOUT_HEADING)[0]
        markdown = prefix + "\n".join(render_closeout(doc["descriptive"]))
    else:
        markdown = render(doc)
    base.dump(base.RESULTS / "pc_m3_stage_e.json", doc)
    path.write_text(markdown)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?")
    parser.add_argument("revision", nargs="?")
    parser.add_argument("timing", type=Path, nargs="?")
    parser.add_argument("--describe-existing", action="store_true")
    args = parser.parse_args()
    stage_b = base.read(base.RESULTS / "pc_m3_stage_b.json")
    if args.describe_existing:
        if any((args.run, args.revision, args.timing)):
            parser.error("--describe-existing uses the committed summary files")
        add_closeout(base.read(base.RESULTS / "pc_m3_stage_e.json"), stage_b, existing=True)
        return
    if not all((args.run, args.revision, args.timing)):
        parser.error("run, revision and timing are required for a measurement summary")
    pairs, controls = load_hosted(args.run, args.revision)
    projection = base.read(args.timing / "projection.json")
    timing = load_timing(args.timing, args.revision, projection, stage_b)
    hypotheses = registered(pairs, timing)
    document = {
        "hosted_run": args.run,
        "revision": args.revision,
        "route": "Paired measurements and the controls returned by fork Git commit.",
        "protocol_sha256": base.sha(study.PROTOCOL),
        "gate": base.read(base.RESULTS / "stage_e_gate.json"),
        "projection": projection,
        "hosted_pairs": pairs,
        "hosted_controls": controls,
        "timing": timing,
        "hypotheses": hypotheses,
        "decision": decision(hypotheses),
        "descriptive": descriptive(pairs, controls, timing, stage_b),
        "introductory_qualification": (
            "The protocol's Stage D opening describes identical endpoints. "
            "Stage D's D0/D1 comparison had identical endpoint digests for Gray–Scott and Hopf. "
            "Turing's digests differed. The Stage E design and thresholds apply as registered."
        ),
        "deviations": projection.get("deviations") or ["No Stage E execution deviations."],
    }
    add_closeout(document, stage_b)


if __name__ == "__main__":
    main()
