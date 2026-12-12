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
    base.dump(base.RESULTS / "pc_m3_stage_d.json", document)
    (base.RESULTS / "PC_M3_STAGE_D_SUMMARY.md").write_text(render(document))


if __name__ == "__main__":
    main()
