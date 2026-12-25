"""Price and assemble the registered Stage 1 jobs from recorded work and timings."""

import argparse
import gzip
import json
import math
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path

STAGE0 = Path("benchmarks/results/pc_c1/stage0")
METHODS = ("cn", "bdf2")
TOLERANCES = (1e-4, 1e-6)
SETTINGS = ("K0", "K1")
@dataclass(frozen=True)
class Treatment:
    builder: str | None = None
    cap: float | None = None
    pilot_half: int = 0


ARMS = {
    "H1": Treatment(builder="build_hook_arm"),
    "M": Treatment(builder="build_hook_arm"),
    "C400": Treatment(cap=400 / 27_700, pilot_half=1),
    "C250": Treatment(cap=250 / 27_700, pilot_half=1),
    "C150": Treatment(cap=150 / 27_700, pilot_half=1),
    "C90": Treatment(cap=90 / 27_700),
    "E": Treatment(builder="build_estimator_arm"),
}
CAPS = {arm: spec.cap for arm, spec in ARMS.items() if spec.cap is not None}
TREATMENTS = tuple(arm for arm in ARMS if arm != "E")
SPLIT_KEY = "64-42-cn-0.0001-K1"
PILOT_SPLIT = tuple(tuple(arm for arm in TREATMENTS if ARMS[arm].pilot_half == half) for half in (0, 1))
JOB_LIMIT_SECONDS = 270 * 60
CONTROL_HORIZONS = {"gray-scott": 1.0, "hopf": 50.0, "turing": 200.0}
CONTROL_DT0 = {"gray-scott": 0.05, "hopf": 0.1, "turing": 0.1}
COMPARATOR_RTOL = {"B6": 1e-6, "B8": 1e-8}

# A5's yardstick.json files in run 50788290652, verified against each SHA256SUMS.
K1_BASELINE_HASHES = {
    SPLIT_KEY: "ca1f988acf2cd97f4ff18bf55c8d9d96e97c5fed5bfa9925f869f4a78c9a15da",
    "64-42-cn-1e-06-K1": "743c473d2ca451692566ee93555bcf6fd2fded8cb02c17140005a2db22beb99c",
    "64-42-bdf2-0.0001-K1": "cd5dc6de7de27d83c0759962fb1446637dcc18348cffce13207f3e535f0f1ab9",
    "64-42-bdf2-1e-06-K1": "e84f72438f0415fbc04310c4c7bd436e6fc63b394cd26a697232d963bccf7e88",
}


def read_json(path):
    return json.loads(path.read_text())


def json_bytes(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".next")
    temporary.write_bytes(json_bytes(data))
    temporary.replace(path)


def cell_key(size, seed, method, rtol, nk):
    return f"{size}-{seed}-{method}-{rtol:g}-{nk}"


def run_horizon(cell, name):
    return 2.5 if name in COMPARATOR_RTOL else CONTROL_HORIZONS.get(cell.get("problem"), 100.0)


def nominal_step(cell):
    return CONTROL_DT0.get(cell.get("problem"), 0.01)


def initial_step(arm, replicate, nominal=0.01):
    if replicate not in (0, 1, 2):
        raise ValueError(f"Unknown replicate {replicate}")
    dt = min(nominal, CAPS.get(arm, 1.0))
    for _ in range(replicate):
        dt = math.nextafter(dt, 0.0)
    return dt


def make_job(cell, replicate, treatments, prices, *, suffix="", comparator=None, fidelity=False):
    key = cell["key"]
    order = ["B"]
    if fidelity:
        order.append("fidelity")
    if comparator:
        order.append(comparator)
    order.extend(arm for arm in TREATMENTS if arm in treatments)
    seconds = math.fsum(prices[name] for name in order)
    return {
        "id": f"{key}-r{replicate}{suffix}",
        "cell": cell,
        "replicate": replicate,
        "order": order,
        "projected_seconds_by_run": {name: prices[name] for name in order},
        "projected_seconds": seconds,
        "single_treatment_over_limit": len(treatments) == 1 and seconds > JOB_LIMIT_SECONDS,
    }


def read_budget(stage):
    return {row["cell"]["key"]: row for row in read_json(stage / "budget.json")}


def prefix_jvps(stage, cell):
    path = stage / "streams" / f"pc-c1-b-64-42-{cell['method']}-1e-6-{cell['nk']}" / "attempts.jsonl.gz"
    total = 0
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            total += row["primary"]["jvps"] + row["auxiliary"]["jvps"]
            if row["accepted"] and row["t"] + row["h"] >= 2.5:
                return total
    raise ValueError(f"Missing t=2.5 prefix in {path}")


def reference_plan(wave, stage=STAGE0, *, drop_seed44=False):
    stage0 = read_json(stage / "reference_adequacy.json")
    l4 = {
        (row["size"], row["seed"]): row for row in stage0["hosted_ladder_records"] if row["level"] == 4
    }
    rates = {
        key: row["seconds"] / round(row["horizon"] / row["dt"]) for key, row in l4.items()
    }
    # L4 through L8 each stop at 2; L8g replaces the first 1/64 by 16 finer steps.
    n_steps = 3_128_000
    grids = [(64, 42), (64, 43), (64, 44), (128, 42)]
    if wave == "1b":
        grids = [key for key in grids if key != (64, 42) and not (drop_seed44 and key == (64, 44))]
    jobs = [
        {"id": f"ladder-{n}-{seed}", "size": n, "seed": seed, "horizon": 2.0,
         "projected_seconds": rates[n, seed] * n_steps}
        for n, seed in grids
    ]
    if wave == "1b":
        high = max(rate for (n, _), rate in rates.items() if n == 64)
        jobs.extend(
            {"id": f"reference-{problem}", "problem": problem, "size": 64, "horizon": horizon,
             "projected_seconds": high * round(horizon / 3.125e-5) * 1.75}
            for problem, horizon in CONTROL_HORIZONS.items()
        )
    return jobs


def precheck_projection(stage=STAGE0):
    recorded = read_json(stage / "reference_adequacy.json")
    costs = {
        (row["size"], row["seed"]): row["seconds"] / round(row["horizon"] / row["dt"])
        for row in recorded["hosted_ladder_records"] if row["level"] == 4
    }
    latest = {}
    for row in recorded["wave2_errors"]:
        if row["target"] > 2.0:
            continue
        key = row["size"], row["seed"], row["target"]
        latest[key] = max(latest.get(key, 0), row["time"] - row["target"])
    return math.fsum(span * 992_000 * costs[n, seed] for (n, seed, _), span in latest.items())


def pilot_plan(stage=STAGE0):
    budget = read_budget(stage)
    fidelity = read_json(stage / "fidelity_spread_a4.json")["cells"]
    gate = read_json(stage / "gate.json")["cells"]
    hashes = dict(K1_BASELINE_HASHES)
    for key, record in gate.items():
        lowering = set(record["G4"]["lowered_sha256"])
        if len(lowering) != 1:
            raise ValueError(f"{key} does not have one Stage 0 B hash")
        hashes[key] = lowering.pop()

    estimates = {}
    jobs = []
    for method, rtol, nk in product(METHODS, TOLERANCES, SETTINGS):
        key = cell_key(64, 42, method, rtol, nk)
        baseline = budget[key]
        seconds = baseline["seconds"]
        reference = budget[cell_key(64, 42, method, 1e-6, nk)]
        b6 = prefix_jvps(stage, baseline["cell"]) * reference["seconds"] / reference["counts"]["jvps"]
        k0_key = cell_key(64, 42, method, rtol, "K0")
        core_name = "core" if nk == "K0" else "K1-core"
        comparator = "B6" if rtol == 1e-4 else "B8"
        prices = {
            "B": seconds,
            "H1": seconds,
            "M": seconds,
            "fidelity": fidelity[k0_key]["records"][core_name]["seconds"],
            comparator: b6 if rtol == 1e-4 else 10 * b6,
        }
        prices.update({arm: seconds for arm, spec in ARMS.items() if spec.cap is None})
        prices.update({
            arm: math.ceil(100 / cap) * seconds / baseline["accepted"]
            for arm, cap in CAPS.items()
        })
        options = {"comparator": comparator, "fidelity": True}
        full = make_job(baseline["cell"], 0, TREATMENTS, prices, **options)
        split = full["projected_seconds"] > JOB_LIMIT_SECONDS
        if split != (key == SPLIT_KEY):
            raise ValueError(f"Pilot pricing disagrees with the fixed split for {key}")
        estimates[key] = full["projected_seconds"]
        if split:
            for suffix, treatments in zip(("-a", "-b"), PILOT_SPLIT, strict=True):
                jobs.append(make_job(baseline["cell"], 0, treatments, prices, suffix=suffix, **options))
        else:
            jobs.append(full)
    references = reference_plan("1a", stage)
    precheck = precheck_projection(stage)
    return {
        "wave": "1a", "unsplit_seconds": estimates, "jobs": jobs, "expected_B_sha256": hashes,
        "reference_jobs": references, "precheck_projected_seconds": precheck,
        "projected_seconds": math.fsum(job["projected_seconds"] for job in jobs + references) + precheck,
    }


def priced_seconds(run):
    if not run or run["state"] == "not_started" or not run["final_time"]:
        return None
    if run["state"] == "deadline":
        return run["seconds"] * run["horizon"] / run["final_time"]
    return run["seconds"]


def pilot_prices(jobs):
    """Use only the pilot's timing records for the full-matrix projection."""
    prices = {}
    for job in jobs:
        timings = {name: priced_seconds(run) for name, run in job["runs"].items()}
        if any(value is None or value <= 0 for value in timings.values()):
            return None
        by_cell = prices.setdefault(job["cell"]["key"], {})
        for name, seconds in timings.items():
            if name in ("B", "fidelity"):
                continue
            existing = by_cell.get(name, {})
            by_cell[name] = {
                "seconds": max(seconds, existing.get("seconds", 0)),
                "relative_to_B": max(seconds / timings["B"], existing.get("relative_to_B", 0)),
            }
    return prices


def balance(treatments, prices):
    """Minimize the longer half, preserving the registered order inside each."""
    first, *rest = treatments
    candidates = []
    for count in range(len(rest)):
        for chosen in combinations(rest, count):
            left = (first, *chosen)
            right = tuple(arm for arm in rest if arm not in chosen)
            score = max(math.fsum(prices[arm] for arm in group) for group in (left, right))
            candidates.append((score, left, right))
    _, left, right = min(candidates)
    return left, right


def split_jobs(cell, replicate, treatments, prices, comparator=None, suffix=""):
    job = make_job(cell, replicate, treatments, prices, comparator=comparator, suffix=suffix)
    if job["projected_seconds"] <= JOB_LIMIT_SECONDS or len(treatments) == 1:
        return [job]
    left, right = balance(treatments, prices)
    return [
        *split_jobs(cell, replicate, left, prices, comparator, suffix + "-a"),
        *split_jobs(cell, replicate, right, prices, comparator, suffix + "-b"),
    ]


def full_jobs(budget, pilot, trims):
    jobs = []
    for size, seed in ((64, 42), (64, 43), (64, 44), (128, 42)):
        if seed == 44 and trims >= 3:
            continue
        replicates = (1, 2) if (size, seed) == (64, 42) else (0, 1, 2)
        if (size == 128 and trims >= 1) or (seed in (43, 44) and trims >= 2):
            replicates = (0, 1)
        for method, rtol, nk in product(METHODS, TOLERANCES, SETTINGS):
            key = cell_key(size, seed, method, rtol, nk)
            p64 = cell_key(64, 42, method, rtol, nk)
            k0 = cell_key(size, seed, method, rtol, "K0")
            if key in budget:
                baseline = budget[key]["seconds"]
            else:
                p64_k0 = cell_key(64, 42, method, rtol, "K0")
                baseline = budget[k0]["seconds"] * budget[p64]["seconds"] / budget[p64_k0]["seconds"]
            cell = {"key": key, "size": size, "seed": seed, "method": method, "rtol": rtol, "nk": nk}
            arms = TREATMENTS if size == 64 else tuple(arm for arm in ARMS if arm not in CAPS and arm != "E")
            prices = {"B": baseline, **{
                arm: baseline * pilot[p64][arm]["relative_to_B"] for arm in arms
            }}
            comparator = "B6" if rtol == 1e-4 else "B8"
            if size == 64:
                prices[comparator] = baseline * pilot[p64][comparator]["relative_to_B"]
            elif comparator == "B6":
                prices[comparator] = pilot[p64][comparator]["seconds"] * baseline / budget[p64]["seconds"]
            for replicate in replicates:
                bprime = comparator if replicate == 0 and comparator in prices else None
                if size == 128 and nk == "K0":
                    jobs.extend(
                        make_job(cell, replicate, (arm,), prices, comparator=bprime, suffix=f"-{chr(97 + index)}")
                        for index, arm in enumerate(arms)
                    )
                else:
                    jobs.extend(split_jobs(cell, replicate, arms, prices, bprime))
    for problem, method in product(("gray-scott", "hopf", "turing"), METHODS):
        expected = 2 * budget[cell_key(64, 42, method, 1e-4, "K0")]["seconds"]
        cell = {
            "key": f"control-{problem}-{method}", "problem": problem, "method": method,
            "size": 64, "rtol": 1e-4, "nk": "K0"
        }
        controls = tuple(arm for arm in ARMS if arm not in CAPS and arm != "E")
        jobs.append(make_job(cell, 0, controls, dict.fromkeys(("B", *controls), expected)))
    return jobs


def full_projection(jobs, stage=STAGE0, *, expected_B_sha256=None):
    pilot = pilot_prices(jobs)
    if pilot is None:
        return {"assessable": False, "reason": "A required pilot timing is unassessable"}
    budget = read_budget(stage)
    trims = ("128² replicate 2", "seeds 43 and 44 replicate 2", "seed 44")
    scenarios = []
    for count in range(len(trims) + 1):
        projected = full_jobs(budget, pilot, count)
        references = reference_plan("1b", stage, drop_seed44=count >= 3)
        runner_hours = math.fsum(job["projected_seconds"] for job in projected + references) / 3600
        scenarios.append({"trimmed": trims[:count], "runner_hours": runner_hours, "jobs": len(projected)})
        if runner_hours <= 250:
            break
    return {
        "assessable": True, "fits": runner_hours <= 250, "scenarios": scenarios,
        "wave": "1b", "jobs": projected, "reference_jobs": references, "pilot_prices": pilot,
        "expected_B_sha256": expected_B_sha256 or {},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, pilot_plan())


if __name__ == "__main__":
    main()
