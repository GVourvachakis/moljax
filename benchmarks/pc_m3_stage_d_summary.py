"""Verify Stage D measurements, then apply the registered decision table."""

import argparse
from pathlib import Path
from statistics import median

import numpy as np

from benchmarks import pc_m3_stage_d as study
from benchmarks.pc_m3_stage_c import difference

base = study.base


def load_hosted(run, revision):
    directory = base.RESULTS / "stage_d_raw" / run
    pairs = {}
    for index, config in enumerate(base.PRIMARY):
        arms, endpoints = {}, {}
        for arm in study.PAIRED_ARMS:
            path = directory / f"{index:02}-{arm}.npz"
            if not path.is_file():
                arms[arm] = {"status": "missing"}
                continue
            row, fields = base.read_result(path)
            env = row["environment"]
            if (
                (row["config"], row["arm"], row["index"]) != (config, arm, index)
                or row["solver"] != study.linear_solver(arm)
                or env["commit"] != revision
                or str(env["run_id"]) != run
                or env["stage_d_protocol_sha256"] != base.sha(study.PROTOCOL)
            ):
                raise ValueError(f"mismatched measurement identity in {path.name}")
            arms[arm] = row | {"path": str(path.relative_to(base.ROOT)), "sha256": base.sha(path)}
            if row["status"] == "complete":
                if not fields or not all(np.isfinite(v).all() for v in fields.values()):
                    raise ValueError(f"invalid endpoint in {path.name}")
                endpoints[arm] = fields
        cpu = [row["environment"]["cpu_model"] for row in arms.values() if "environment" in row]
        if len(set(cpu)) > 1:
            raise ValueError(f"{config} was not measured on one CPU model")
        complete = set(endpoints) == set(study.PAIRED_ARMS)
        delta = difference(endpoints["D1vg"], endpoints["D1v"])["relative_l2"] if complete else None
        ratio = arms["D1vg"]["counts"]["jvps"] / arms["D1v"]["counts"]["jvps"] if complete else None
        pairs[config] = {
            "arms": arms,
            "cpu_model": cpu[0] if cpu else None,
            "interior_endpoint_relative_l2": delta,
            "jvp_ratio": ratio,
        }
    return pairs


def stats(records, expected):
    seconds = [r["seconds"] for r in records if r["complete"]]
    result = {
        "expected": expected,
        "observed": len(records),
        "complete": expected > 0 and len(seconds) == expected,
    }
    if seconds:
        result |= {
            "minimum": min(seconds),
            "median": median(seconds),
            "maximum": max(seconds),
            "iqr": float(np.diff(np.quantile(seconds, [0.25, 0.75]))[0]),
        }
    return result


def load_timing(directory, revision, projection):
    result = {}
    baseline_path = base.RESULTS / "pc_m3_stage_b.json"
    baseline = base.read(baseline_path)["timing"]
    for config in base.CONTROLS + base.TIMED:
        controls = config in base.CONTROLS
        expected = 5 if controls else projection["repetitions"][config]
        arms = study.CONTROL_ARMS if controls else study.TIMED_ARMS
        file = directory / f"{config}.json"
        data = base.read(file) if file.exists() else {"config": config, "records": []}
        if file.exists() and (
            data["config"] != config
            or data["environment"]["commit"] != revision
            or data["environment"]["stage_d_protocol_sha256"] != base.sha(study.PROTOCOL)
            or not base.mf.is_laptop_environment(data["environment"])
        ):
            raise ValueError(f"mismatched timing identity in {file.name}")
        actual = [r["arm"] for r in data["records"]]
        if actual != (list(arms) * expected)[: len(actual)]:
            raise ValueError(f"mismatched repetition order in {file.name}")
        summaries = {
            arm: stats([r for r in data["records"] if r["arm"] == arm], expected) for arm in arms
        }
        if not controls:
            summaries["D0"] = baseline[config]["arms"]["B0"] | {
                "source": f"`pc_m3_stage_b.json`, `/timing/{config}/arms/B0`"
            }
        result[config] = data | {"arms": summaries}
    return result


def status(values):
    if any(v is None for v in values.values()):
        return "not assessable"
    return "pass" if all(values.values()) else "fail"


def registered(pairs, timing):
    h = {}
    for key, arm, threshold in (("HD1", "D1v", 1.10), ("HD3", "D0v", 1.05)):
        ratios = {}
        for config in base.CONTROLS:
            a = timing[config]["arms"]
            ratios[config] = (
                a[arm]["median"] / a["D0"]["median"]
                if a[arm]["complete"] and a["D0"]["complete"]
                else None
            )
        verdicts = {
            config: None if value is None else value <= threshold
            for config, value in ratios.items()
        }
        h[key] = {
            "status": status(verdicts),
            "ratios": ratios,
            "threshold": threshold,
            "by_configuration": verdicts,
        }
    hd2 = {}
    for config in base.TIMED:
        a = timing[config]["arms"]
        hd2[config] = (
            a["D1v"]["maximum"] < a["D0"]["minimum"] and a["D1v"]["median"] <= a["D1"]["median"]
            if all(a[arm]["complete"] for arm in ("D0", "D1", "D1v"))
            else None
        )
    h["HD2"] = {"status": status(hd2), "by_configuration": hd2}
    completed = [pair for pair in pairs.values() if pair["jvp_ratio"] is not None]
    lower = sum(r["jvp_ratio"] <= 0.9 for r in completed)
    endpoints = sum(r["interior_endpoint_relative_l2"] <= 1e-6 for r in completed)
    h["HD4"] = {
        "status": "not assessable"
        if len(completed) != len(base.PRIMARY)
        else ("pass" if lower >= 6 and endpoints == len(base.PRIMARY) else "fail"),
        "completed_pairs": len(completed),
        "jvp_passes": lower,
        "endpoint_passes": endpoints,
        "jvp_threshold": 0.9,
        "endpoint_threshold": 1e-6,
        "required_jvp_passes": 6,
    }
    return h


def decide(h):
    verdict = {name: row["status"] for name, row in h.items()}
    if all(verdict[k] == "pass" for k in ("HD1", "HD2", "HD3")):
        main = "Propose the cost-proportional cycle in core and restart equal to the budget as the default."
    elif verdict["HD2"] == verdict["HD3"] == "pass" and verdict["HD1"] == "fail":
        main = "Propose the cost-proportional cycle in core and a documented per-model restart setting for stiff-reaction systems."
    elif verdict["HD3"] == "fail":
        main = "Propose only a documented per-model restart setting."
    else:
        main = "The registered decision table gives no cycle or restart recommendation for this outcome."
    ghost = {
        "pass": "Add ghost decoupling as a separate optional proposal with the equivalence evidence.",
        "fail": "Report ghost decoupling as an observation only.",
        "not assessable": "The optional ghost-decoupling proposal is not assessable.",
    }[verdict["HD4"]]
    return {"cycle_and_restart": main, "ghost_decoupling": ghost}


def descriptive(doc, stage_b, stage_c):
    """Derive descriptive comparisons from the recorded trajectories and clocks."""
    for config, timing in doc["timing"].items():
        required = study.CONTROL_ARMS if config in base.CONTROLS else ("D1", "D1v")
        if any(not timing["arms"][arm]["complete"] for arm in required):
            return {"unavailable_reason": f"Incomplete timing series for {config}."}
    for config, pair in doc["hosted_pairs"].items():
        if any(row["status"] != "complete" for row in pair["arms"].values()):
            return {"unavailable_reason": f"Incomplete hosted pair for {config}."}

    identity, ratios, per_iteration, solve_sample = {}, {}, {}, {}
    for config in base.CONTROLS + base.TIMED:
        timing = doc["timing"][config]
        arms = timing["arms"]
        records = {arm: [r for r in timing["records"] if r["arm"] == arm] for arm in arms}
        endpoint = {arm: {r["endpoint_sha256"] for r in rows} for arm, rows in records.items()}
        pairs = (("D0", "D0v"), ("D1", "D1v"), ("D0", "D1"))
        comparisons = pairs if config in base.CONTROLS else (pairs[1],)
        identity[config] = {
            f"{left}/{right}": len(endpoint[left]) == 1 and endpoint[left] == endpoint[right]
            for left, right in comparisons
        }
        identity[config]["accepted_rejected"] = {
            arm: sorted({(r["accepted"], r["rejected"]) for r in rows})
            for arm, rows in records.items()
            if rows
        }
        ratios[config] = {"D1v/D1": arms["D1v"]["median"] / arms["D1"]["median"]}
        if config not in base.CONTROLS:
            continue
        ratios[config] |= {
            "D1/D0": arms["D1"]["median"] / arms["D0"]["median"],
            "D1v/D0v": arms["D1v"]["median"] / arms["D0v"]["median"],
        }
        baseline = stage_b["counts"][f"{config}/B0"]
        counts = baseline["counts"]
        per_iteration[config] = {
            f"{arm}-D0": 1e6 * (arms[arm]["median"] - arms["D0"]["median"]) / counts["lin_iters"]
            for arm in ("D0v", "D1")
        } | {
            "hosted_B0_lin_iters": counts["lin_iters"],
            "hosted_B0_cpu": baseline["environment"]["cpu_model"],
            "hosted_B0_digest_matches_laptop_D0": endpoint["D0"] == {baseline["endpoint_sha256"]},
        }
        s = stage_c["S"]
        solve_sample[config] = {
            "systems": [
                {
                    "attempt": row["attempt"],
                    "core_20_iterations": row["solvers"]["core_20"]["iterations"],
                }
                for row in s["rows"]
                if row["config"] == config
            ],
            "hosted_B0_lin_iters_per_newton_iter": counts["lin_iters"] / counts["newton_iters"],
            "S_median_final_20_over_core_20": s["groups"][config.split("_64_")[0]][
                "median_ratios_to_core_20"
            ]["final_20"],
            "trajectory_median_D0v_over_D0": arms["D0v"]["median"] / arms["D0"]["median"],
        }

    hosted, ghost = {}, {}
    for config, pair in doc["hosted_pairs"].items():
        variant, decoupled = (pair["arms"][arm] for arm in study.PAIRED_ARMS)
        prior = stage_b["counts"][f"{config}/B1"]
        count_fields = ("accepted", "rejected", "causes", "counts")
        hosted[config] = {
            "counts_match": all(variant[k] == prior[k] for k in count_fields),
            "endpoint_matches": variant["endpoint_sha256"] == prior["endpoint_sha256"],
            "Stage_D_D1v_cpu": variant["environment"]["cpu_model"],
            "Stage_B_B1_cpu": prior["environment"]["cpu_model"],
        }
        ghost[config] = {
            "D1v_S": variant["causes"]["S"],
            "D1vg_S": decoupled["causes"]["S"],
            "D1vg_over_D1v_jvps": pair["jvp_ratio"],
        }
    return {
        "endpoint_identity": identity,
        "ratios": ratios,
        "per_iteration_microseconds": per_iteration,
        "S_sample": solve_sample,
        "hosted_D1v_vs_Stage_B_B1": hosted,
        "ghost_by_resolution": ghost,
    }


def render_descriptive(data):
    yes = {True: "yes", False: "no"}

    def table(title, header, rows, key, extra=""):
        source = f"Source: `pc_m3_stage_d.json`, `/descriptive/{key}`{extra}."
        yield f"### {title}"
        yield ""
        yield "| " + " | ".join(header) + " |"
        yield "| " + " | ".join("---" for _ in header) + " |"
        yield from ("| " + " | ".join(map(str, row)) + " |" for row in rows)
        yield ""
        yield source
        yield ""

    yield "## Descriptive notes (not registered; no outcome changes)"
    yield ""
    if "unavailable_reason" in data:
        yield data["unavailable_reason"]
        yield ""
        yield "Source: `pc_m3_stage_d.json`, `/descriptive/unavailable_reason`."
        yield ""
        return

    identity = data["endpoint_identity"]
    yield from table(
        "Laptop endpoint identity",
        ("Control", "D0 / D0v", "D1 / D1v", "D0 / D1"),
        (
            (config, *(yes[result[pair]] for pair in ("D0/D0v", "D1/D1v", "D0/D1")))
            for config in base.CONTROLS
            for result in (identity[config],)
        ),
        "endpoint_identity",
        ", and `pc_m3_stage_d.json`, `/timing`",
    )
    yield from table(
        "Schnakenberg laptop counts and endpoints",
        ("Configuration", "D1 accepted / rejected", "D1v accepted / rejected", "D1 / D1v digest"),
        (
            (
                config,
                counts["D1"],
                counts["D1v"],
                yes[identity[config]["D1/D1v"]],
            )
            for config in base.TIMED
            for counts in (
                {
                    arm: ", ".join(f"{a}/{r}" for a, r in pairs)
                    for arm, pairs in identity[config]["accepted_rejected"].items()
                },
            )
        ),
        "endpoint_identity",
    )
    yield from table(
        "Laptop median time ratios",
        ("Configuration", "D1 / D0", "D1v / D1", "D1v / D0v"),
        (
            (config, *(fmt(row.get(key)) for key in ("D1/D0", "D1v/D1", "D1v/D0v")))
            for config, row in data["ratios"].items()
        ),
        "ratios",
        ", and `pc_m3_stage_d.json`, `/timing`",
    )
    yield "The per-iteration estimates divide laptop time differences by Stage B hosted B0 Krylov counts. Hopf's endpoint digest agrees with the laptop. For Gray–Scott and Turing the digests differ, so the denominators are approximate."
    yield ""
    yield from table(
        "Excess laptop time per hosted Krylov iteration",
        (
            "Control",
            "D0v − D0, µs",
            "D1 − D0, µs",
            "Hosted B0 Krylov iterations",
            "Hosted B0 CPU",
            "Endpoint digest agrees",
        ),
        (
            (
                config,
                f"{row['D0v-D0']:.3f}",
                f"{row['D1-D0']:.3f}",
                row["hosted_B0_lin_iters"],
                row["hosted_B0_cpu"],
                yes[row["hosted_B0_digest_matches_laptop_D0"]],
            )
            for config, row in data["per_iteration_microseconds"].items()
        ),
        "per_iteration_microseconds",
        ", `pc_m3_stage_d.json`, `/timing`, and `pc_m3_stage_b.json`, `/counts`",
    )
    yield from table(
        "S sample against the Stage B trajectories",
        (
            "Control",
            "S core-20 counts",
            "Hosted B0 Krylov / Newton",
            "S final 20 / core 20",
            "Laptop D0v / D0",
        ),
        (
            (
                config,
                ", ".join(str(item["core_20_iterations"]) for item in row["systems"]),
                fmt(row["hosted_B0_lin_iters_per_newton_iter"]),
                fmt(row["S_median_final_20_over_core_20"]),
                fmt(row["trajectory_median_D0v_over_D0"]),
            )
            for config, row in data["S_sample"].items()
        ),
        "S_sample",
        ", `stage_c_final.json`, `/S/rows` and `/S/groups`, and `pc_m3_stage_b.json`, `/counts`",
    )
    yield from table(
        "Hosted Stage D D1v against Stage B B1",
        ("Configuration", "Counts match", "Digest matches", "Stage D D1v CPU", "Stage B B1 CPU"),
        (
            (
                config,
                yes[row["counts_match"]],
                yes[row["endpoint_matches"]],
                row["Stage_D_D1v_cpu"],
                row["Stage_B_B1_cpu"],
            )
            for config, row in data["hosted_D1v_vs_Stage_B_B1"].items()
        ),
        "hosted_D1v_vs_Stage_B_B1",
        ", `pc_m3_stage_d.json`, `/hosted_pairs`, and `pc_m3_stage_b.json`, `/counts`",
    )
    yield from table(
        "Ghost decoupling by resolution",
        ("Configuration", "D1v S rejections", "D1vg S rejections", "D1vg / D1v JVPs"),
        (
            (config, row["D1v_S"], row["D1vg_S"], fmt(row["D1vg_over_D1v_jvps"]))
            for config, row in data["ghost_by_resolution"].items()
        ),
        "ghost_by_resolution",
    )


def fmt(value):
    return "unavailable" if value is None else f"{value:.6g}"


def render(doc):
    run, revision = doc["hosted_run"], doc["revision"]
    lines = [
        "# PC-M3 Stage D summary",
        "",
        doc["decision"]["cycle_and_restart"],
        doc["decision"]["ghost_decoupling"],
        "",
        "Source: `pc_m3_stage_d.json`, `/decision`.",
        "",
        "The [registered protocol](PC_M3_STAGE_D_PROTOCOL.md) defines the active-basis variant, the paired ghost arm, and the laptop timing conditions.",
        f"The [hosted workflow](https://github.com/GVourvachakis/moljax/actions/runs/{run}) ran the two arms of each pair sequentially and returned each checkpoint by fork Git commit.",
        f"The measurement revision is `{revision}`. All timed trajectories use the short-horizon warm-up executable for the full horizon.",
        "",
        "Source: `pc_m3_stage_d.json`, `/hosted_run`, `/revision`, `/timing`, and `/route`.",
        "",
        "## Registered outcomes",
        "",
        "| Hypothesis | Status | Registered comparison |",
        "|---|---|---|",
    ]
    criteria = {
        "HD1": "Control D1v/D0 ratios",
        "HD2": "Schnakenberg D1v maximum below Stage B B0 minimum and D1v median at most D1 median",
        "HD3": "Control D0v/D0 ratios",
        "HD4": f"{doc['hypotheses']['HD4']['jvp_passes']} paired JVP passes and {doc['hypotheses']['HD4']['endpoint_passes']} endpoint passes",
    }
    for key in ("HD1", "HD2", "HD3", "HD4"):
        lines.append(f"| {key} | {doc['hypotheses'][key]['status']} | {criteria[key]} |")
    lines.extend(
        (
            "",
            "Source: `pc_m3_stage_d.json`, `/hypotheses`.",
            "",
            "| Control | Median D1v/D0 (HD1) | Median D0v/D0 (HD3) |",
            "|---|---:|---:|",
        )
    )
    for config in base.CONTROLS:
        hd1 = doc["hypotheses"]["HD1"]["ratios"][config]
        hd3 = doc["hypotheses"]["HD3"]["ratios"][config]
        lines.append(f"| {config} | {fmt(hd1)} | {fmt(hd3)} |")
    lines.extend(
        (
            "",
            "Source: `pc_m3_stage_d.json`, `/hypotheses/HD1/ratios` and `/hypotheses/HD3/ratios`.",
            "",
            "## Hosted pairs",
            "",
            "| Configuration | Runner CPU model | Arm | Accepted | Rejected | S | E | O | O-terminal | JVPs | Applies | Residuals | Krylov iterations | Exhausted | Newton iterations | Runner s |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        )
    )
    for config, pair in doc["hosted_pairs"].items():
        for arm, row in pair["arms"].items():
            values = [config, pair["cpu_model"] or "unavailable", arm]
            if row["status"] == "complete":
                values.extend(
                    (
                        row["accepted"],
                        row["rejected"],
                        *(row["causes"][k] for k in base.CAUSES),
                        *(row["counts"][k] for k in base.OPERATIONS),
                        fmt(row["runner_seconds"]),
                    )
                )
            else:
                values.extend([row["status"]] + [""] * 12)
            lines.append("| " + " | ".join(map(str, values)) + " |")
    lines.extend(
        (
            "",
            "Source: `pc_m3_stage_d.json`, `/hosted_pairs`.",
            "",
            "| Configuration | D1vg/D1v JVPs | Relative interior endpoint difference |",
            "|---|---:|---:|",
        )
    )
    for config, pair in doc["hosted_pairs"].items():
        lines.append(
            f"| {config} | {fmt(pair['jvp_ratio'])} | {fmt(pair['interior_endpoint_relative_l2'])} |"
        )
    lines.extend(
        (
            "",
            "Source: `pc_m3_stage_d.json`, `/hosted_pairs`.",
            "",
            "## Laptop wall time",
            "",
            "| Configuration | Arm | Complete repetitions | Minimum s | Median s | Maximum s | IQR s |",
            "|---|---|---:|---:|---:|---:|---:|",
        )
    )
    for config, row in doc["timing"].items():
        for arm, s in row["arms"].items():
            label = f"{arm} (Stage B)" if "source" in s else arm
            n = (
                sum(r["complete"] for r in row["records"] if r["arm"] == arm)
                if "source" not in s
                else s["observed"]
            )
            seconds = " | ".join(fmt(s.get(k)) for k in ("minimum", "median", "maximum", "iqr"))
            lines.append(f"| {config} | {label} | {n}/{s['expected']} | {seconds} |")
    lines.extend(
        (
            "",
            "Source: `pc_m3_stage_d.json`, `/timing`. Schnakenberg D0 timings are from `pc_m3_stage_b.json`, `/timing`.",
            "",
            f"The laptop block completed {doc['projection']['completed_laptop_trajectories']} trajectories "
            f"in {doc['projection']['actual_wall_seconds']} s of elapsed wall time.",
            "",
            "Source: `pc_m3_stage_d.json`, `/projection/completed_laptop_trajectories` and "
            "`/projection/actual_wall_seconds`.",
            "",
            "## Deviations",
            "",
            *(f"- {text}" for text in doc["deviations"]),
            "",
            "Source: `pc_m3_stage_d.json`, `/deviations` and `/projection`.",
            "",
        )
    )
    lines.extend(render_descriptive(doc["descriptive"]))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("revision")
    parser.add_argument("timing", type=Path)
    args = parser.parse_args()
    pairs = load_hosted(args.run, args.revision)
    projection = base.read(args.timing / "projection.json")
    timing = load_timing(args.timing, args.revision, projection)
    hypotheses = registered(pairs, timing)
    document = {
        "hosted_run": args.run,
        "revision": args.revision,
        "route": "sequential pairs, checkpoints committed to the fork branch by the hosted jobs",
        "protocol_sha256": base.sha(study.PROTOCOL),
        "projection": projection,
        "hosted_pairs": pairs,
        "timing": timing,
        "hypotheses": hypotheses,
        "decision": decide(hypotheses),
        "deviations": projection.get("deviations") or ["No Stage D execution deviations."],
    }
    document["descriptive"] = descriptive(
        document,
        base.read(base.RESULTS / "pc_m3_stage_b.json"),
        base.read(base.RESULTS / "stage_c_final.json"),
    )
    base.dump(base.RESULTS / "pc_m3_stage_d.json", document)
    (base.RESULTS / "PC_M3_STAGE_D_SUMMARY.md").write_text(render(document))


if __name__ == "__main__":
    main()
