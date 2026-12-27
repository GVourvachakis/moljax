"""Price and freeze PC-N1 from the published PC-E1, PC-M5 and PC-M6 records."""

import argparse
import math
from pathlib import Path

from benchmarks.pc_c1_stage1_artifact import sha, verify_artifact
from benchmarks.pc_c1_stage1_plan import CONTROL_HORIZONS, METHODS, read_json, write_json
from benchmarks.pc_e1_plan import COMPARISONS

ROOT = Path(__file__).resolve().parent / "results"
FROZEN = ROOT / "pc_n1" / "plan.json"
PC_E1 = ROOT / "pc_e1" / "plan.json"
PC_M5 = ROOT / "pc_m5" / "a1"
PC_M6 = ROOT / "pc_m6" / "results"
CEILING_SECONDS = 10 * 3600
TRIMS = ("B: drop W and Y", "B: drop N2", "D: drop rtol 1e-6")


def rates():
    for path in (PC_M5, PC_M6):
        verify_artifact(path)
    return (
        read_json(PC_E1),
        read_json(PC_M5 / "pc_m5_a1.json")["cells"],
        read_json(PC_M6 / "pc_m6.json")["records"],
    )


def prices_for(parts, problem, method, tol, sources):
    e1, m5, m6 = sources
    lookup = float(tol)
    cells = [
        c for c in m5.values() if
        (c["job"]["problem"], c["job"]["method"], c["job"]["rtol"]) == (problem, method, lookup)
    ]
    match parts:
        case "A" | "B":
            controls = parts == "B"
            old_arm = "E" if controls else "X1"
            matches = [
                run["runner_seconds"] for job in e1["jobs"] if job["problem"] == problem
                for run in job["runs"] if (run["method"], run["arm"], run["rtol"]) == (method, old_arm, tol)
            ]
            if not matches and parts == "A" and tol == "3e-4":
                matches = [
                    run["runner_seconds"] for job in e1["jobs"] if job["problem"] == problem
                    for run in job["runs"] if (run["method"], run["arm"], run["rtol"]) == (method, old_arm, "1e-4")
                ]
            return max(matches), "PC-E1 estimate arm on the matching problem and tolerance grid"
        case "C" | "C20":
            arm, baseline = ("X0", "M0") if parts == "C20" else ("X1", "M1")
            rows = [r for c in cells if c["job"]["size"] == 64 for r in c["runs"]]
            proxy = max(r["seconds_instrumented"] for r in rows if r["arm"] == arm)
            m5_work = max(r["jvps"] for r in rows if r["arm"] == baseline)
            m6_work = max(
                r["arms"][baseline]["jvps"] for r in m6 if r["cell"].startswith("schnakenberg-")
                and r["cell"].split("-", 3)[-1] == f"{method}-{lookup:g}"
            )
            return math.ceil(proxy * max(1, m6_work / m5_work)), "PC-M5 X0/X1 with PC-M6 work adjustment"
        case "D":
            coarse = [
                r["seconds_instrumented"] for c in m5.values()
                if c["job"]["size"] == 128 and c["job"]["method"] == method
                for r in c["runs"] if r["arm"] == "M1" and r["newton_tol"] == 1e-8
            ]
            scale = (
                prices_for("C", problem, method, tol, sources)[0]
                / prices_for("C", problem, method, "1e-4", sources)[0]
            )
            return math.ceil(max(coarse) * max(1, scale)), "PC-M5 128x128 M1 with 64x64 tolerance scaling"
        case _:
            raise ValueError(f"Unknown part {parts}")


def roster(part, trims):
    if part in ("A", "B"):
        arms = ("P", "N", "N2", "W") if part == "A" else ("P", "N", "N2", "W", "Y")
        if part == "B":
            arms = tuple(a for a in arms if not (a in ("W", "Y") and TRIMS[0] in trims)
                         and not (a == "N2" and TRIMS[1] in trims))
        extra = ("3e-4", "3e-5", "3e-6", "3e-7") if part == "A" else ("3e-4", "3e-7")
        return [(a, COMPARISONS + extra if a == "N" else COMPARISONS) for a in arms]
    arms = {"C": ("P", "N", "N2", "W"), "C20": ("P", "N", "Y"), "D": ("P", "N")}[part]
    return [(a, ("1e-4",) if part == "D" and TRIMS[2] in trims else ("1e-4", "1e-6")) for a in arms]


def control_timing_price(problem, sources):
    _, m5, m6 = sources
    total = 0
    for method in METHODS:
        key = f"{problem}-64-42-{method}-0.0001"
        f0, = (r["timing"] for r in m5[key]["runs"] if r["arm"] == "F0")
        _, control = next((r["cell"], r["arms"]) for r in m6 if r["cell"] == key)
        warm = max(f0["warmup_seconds"], control["MG"]["timing"]["warmup_seconds"])
        trial = max(f0["median_seconds"], control["MG"]["timing"]["median_seconds"])
        total += 2 * math.ceil(warm + 5 * trial)
    return total


def jobs_for(trims, sources):
    e1, _, _ = sources
    definitions = [
        *((f"A-{seed}", "A", "schnakenberg", seed, 64, 2, ("A",)) for seed in (49, 50)),
        *((f"B-{problem}", "B", problem, 42, 64, int(horizon), ("B",))
          for problem, horizon in CONTROL_HORIZONS.items()),
        *((f"C-{seed}", "C", "schnakenberg", seed, 64, 100, ("C", "C20")) for seed in (49, 50)),
        ("D-49", "D", "schnakenberg", 49, 128, 40, ("D",)),
    ]
    for name, part, problem, seed, size, horizon, parts in definitions:
        runs = []
        for p in parts:
            for method in METHODS:
                for arm, tolerances in roster(p, trims):
                    if arm == "Y" and method == "bdf2":
                        continue
                    for tol in tolerances:
                        seconds, source = prices_for(p, problem, method, tol, sources)
                        runs.append({
                            "part": p, "id": f"{p}-{method}-{arm}-{tol}", "method": method,
                            "arm": arm, "rtol": tol, "realization": 0,
                            "nk": "K0" if p in ("B", "C20") else "K1",
                            "runner_seconds": seconds, "price_source": source,
                        })
        reference = 0
        if part in ("A", "B"):
            reference = max(j["reference_seconds"] for j in e1["jobs"] if j["problem"] == problem)
        timing = control_timing_price(problem, sources) if part == "B" else 0
        yield {
            "id": name, "part": part, "problem": problem, "size": size, "seed": seed, "horizon": horizon,
            "runs": runs, "timing_seconds": timing, "reference_seconds": reference,
            "runner_seconds": 120 + timing + reference + sum(r["runner_seconds"] for r in runs),
        }


def make_plan():
    sources = rates()
    trims = []
    for trim in (None, *TRIMS):
        if trim:
            trims.append(trim)
        jobs = list(jobs_for(trims, sources))
        total = 480 + sum(j["runner_seconds"] for j in jobs)
        if total <= CEILING_SECONDS:
            break
    return {
        "schema": "pc-n1-plan-v1", "runner_seconds": total, "ceiling_runner_seconds": CEILING_SECONDS,
        "fits_ceiling": total <= CEILING_SECONDS, "trims": trims, "jobs": jobs,
        "source_sha256": {
            path.relative_to(ROOT).as_posix(): sha(path)
            for path in (PC_E1, PC_M5 / "pc_m5_a1.json", PC_M6 / "pc_m6.json")
        },
        "overhead": {"seconds_per_job": 120, "ci_and_summary_seconds": 480},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, make_plan())
