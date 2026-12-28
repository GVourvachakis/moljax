"""Freeze the PC-M12 cells and use PC-M7/8/9/10 timings to price the new arms."""

import argparse
import json
from math import ceil, fsum
from pathlib import Path

ARMS = {
    "F150": {"preconditioner": "FFT", "restart": 150, "budget": 150, "grow_basis": False},
    "M50": {"preconditioner": "mean-field", "restart": 50, "budget": 50, "grow_basis": False},
    "M150": {"preconditioner": "mean-field", "restart": 150, "budget": 150, "grow_basis": False},
    "F150s": {"preconditioner": "FFT", "restart": 5, "budget": 150, "grow_basis": True},
    "M150s": {"preconditioner": "mean-field", "restart": 5, "budget": 150, "grow_basis": True},
    "D0": {"preconditioner": "FFT", "restart": 20, "budget": 50, "grow_basis": False},
}

# Full allocation increases per-product work. Use rounded-up relative rates
# from the exploratory times, and reserve proportional time for the counters.
MAIN_FACTORS = dict(F150=4.0, M50=1.0, M150=3.0, F150s=2.0, M150s=1.5)
CONTROL_FACTORS = dict(D0=1.0, F150s=1.15, M150s=1.5)
OVERHEAD_SECONDS = 600
CEILING_SECONDS = 12 * 3600


def load(path):
    return json.loads(path.read_text())


def keyed(job):
    return tuple(job[k] for k in ("size", "seed", "method", "rtol"))


def price(job):
    compile_seconds = (65 if job["size"] == 128 else 40) * len(job["arms"])
    return ceil(compile_seconds + (1.25 + job["repeats"]) * fsum(job["estimated_arm_seconds"].values()))


def generate(results, m9_plan):
    previous = {n: load(results / f"pc_m{n}" / f"pc_m{n}.json") for n in (7, 8, 9, 10)}
    jobs = []
    for part, n, key, problem in (
        ("A", 7, "timing", "schnakenberg"),
        ("B", 8, "cells", "rescaled-brusselator"),
        ("C", 10, "cells", "three-field-brusselator"),
    ):
        rows = {keyed(row["job"]): row for row in previous[n][key]}
        for identity, row in rows.items():
            size, seed, method, rtol = identity
            prior = row["job"]
            arm = row["arms"]["mean-field"]
            anchor = row
            if arm.get("median_seconds") is None:
                anchor = rows[size, 43, method, rtol]
            recorded = anchor["arms"]["mean-field"]
            base_seconds = recorded["median_seconds"] * arm["counted"]["jvps"] / recorded["counted"]["jvps"]
            recorded_fft = row["arms"]["FFT"]
            jobs.append({
                "id": f"{part.lower()}-{size}-{seed}-{method}-{rtol}", "part": part,
                "problem": problem, "size": size, "seed": seed, "method": method, "rtol": rtol,
                **{k: prior[k] for k in ("horizon", "dt0", "newton_tol")},
                "arms": list(MAIN_FACTORS), "repeats": 3 if part == "A" and rtol == "1e-4" else 2,
                "price_reference": {"study": f"PC-M{n}", "row": anchor["job"]["id"],
                                    "mean_field_seconds": base_seconds},
                "estimated_arm_seconds": {a: base_seconds * f for a, f in MAIN_FACTORS.items()},
                "published_F50": {
                    "study": f"PC-M{n}", "row": prior["id"], "counted": recorded_fft["counted"],
                    "median_seconds": recorded_fft.get("median_seconds"),
                    "range_seconds": recorded_fft.get("range_seconds"),
                },
            })

    controls = {(r["problem"], r["method"]): r for r in previous[9]["rows"] if not r["main"]}
    for prior in (job for job in m9_plan["jobs"] if not job["main"]):
        published = controls[prior["problem"], prior["method"]]
        base_seconds = published["arms"]["D0"]["median_seconds"]
        jobs.append({
            **{k: prior[k] for k in ("problem", "size", "seed", "method", "horizon", "dt0", "newton_tol")},
            "id": "d-" + prior["id"], "part": "D", "rtol": prior["cells"][0]["rtol"],
            "arms": list(CONTROL_FACTORS), "repeats": 2,
            "price_reference": {"study": "PC-M9", "row": published["job_id"], "d0_seconds": base_seconds},
            "estimated_arm_seconds": {a: base_seconds * f for a, f in CONTROL_FACTORS.items()},
        })

    assert len({j["id"] for j in jobs}) == 28
    jobs.sort(key=lambda job: (not (job["size"] == 128 or job["part"] == "C"), -price(job), job["id"]))

    def total():
        return OVERHEAD_SECONDS + sum(map(price, jobs))

    trims = []
    if total() > CEILING_SECONDS:
        for job in jobs:
            if job["part"] == "A" and job["rtol"] == "1e-6":
                job["repeats"] = 1
        trims.append("One timed repeat for Part A at rtol 1e-6")
    if total() > CEILING_SECONDS:
        for job in jobs:
            if job["part"] == "B" and job["rtol"] == "1e-6":
                job["repeats"] = 0
        trims.append("Counts only for Part B at rtol 1e-6")
    if total() > CEILING_SECONDS:
        raise ValueError(f"Estimate above ceiling after the registered trims: {total()} runner-seconds")
    return {
        "schema": "pc-m12-plan/v1", "arms": ARMS, "runner_seconds": total(),
        "ceiling_runner_seconds": CEILING_SECONDS, "overhead_runner_seconds": OVERHEAD_SECONDS,
        "trim": trims, "jobs": [job | {"runner_seconds": price(job)} for job in jobs],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_root", type=Path)
    parser.add_argument("m9_plan", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(generate(args.result_root, load(args.m9_plan)),
                                      indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
