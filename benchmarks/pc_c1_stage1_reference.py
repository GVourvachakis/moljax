"""S1-A1 reference ladder and exact-time queries on its fixed grids."""

import argparse
import math
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

from benchmarks.pc_c1_problem import FIELDS, Problem
from benchmarks.pc_c1_reference import grid_index, initial, kernels, rhs_identity, split, stable
from benchmarks.pc_c1_stage1_artifact import seal_artifact
from benchmarks.pc_c1_stage1_plan import read_json, write_json

TARGETS = (0.25, 0.5, 1.0, 2.0)
STEPS = {f"L{level}": 5e-4 / 2**level for level in range(2, 11)}
SWITCH = 1 / 64
LADDER = ("L4", "L5", "L6", "L7", "L8", "L8g")
CONTROL_LEVELS = ("L2", "L3", "L4")


def ladder_levels(job):
    if job.get("problem"):
        return CONTROL_LEVELS
    finest = job.get("finest_level", 8)
    if finest == 10 and (job["size"], job["seed"]) == (64, 43):
        return (*LADDER[:-1], "L9", "L10", "L8g")
    if finest != 8:
        raise ValueError(f"Unregistered finest reference level: {finest}")
    return LADDER


class Instability(ValueError):
    """The S0.4c bound was exceeded in a grid check or partial step."""

    def __init__(self, time):
        super().__init__(f"Unstable reference at t={time!r}")
        self.time = time


def march(state, start, times, dt, advance, partial):
    """Sample from a grid-aligned start without feeding partial steps into the grid."""
    current = grid_index(start, dt)
    if current * dt != start:
        raise ValueError(f"Reference start {start} is off the {dt} grid")
    queries = defaultdict(list)
    for time in sorted(set(times)):
        if not math.isfinite(time) or time < start:
            raise ValueError(f"Invalid reference query {time!r} from t={start!r}")
        queries[grid_index(time, dt)].append(time)
    final = max(times, default=start)
    checks = {
        round((index / 2) / dt)
        for index in range(math.ceil(2 * start), math.floor(2 * final) + 1)
    }
    states = {}
    for index in sorted(queries.keys() | checks):
        if index != current:
            state = jax.block_until_ready(advance(state, current, index - current, dt))
        time = index * dt
        if index in checks and not stable(state):
            raise Instability(time)
        for target in queries[index]:
            h = target - time
            value = state if h == 0 else jax.block_until_ready(partial(state, time, h))
            if h > 0 and not stable(value):
                raise Instability(target)
            states[target] = {field: np.asarray(value[field]) for field in FIELDS}
        current = index
    return states


def integrate_level(state, level, targets, advance, partial):
    if level == "L8g":
        state = march(state, 0.0, (SWITCH,), STEPS["L8"] / 16, advance, partial)[SWITCH]
        return march(state, SWITCH, targets, STEPS["L8"], advance, partial)
    return march(state, 0.0, targets, STEPS[level], advance, partial)


def make_problem(job):
    if "problem" in job:
        from benchmarks.pc_c1_stage1_run import control_problem

        return control_problem(job["problem"], job["size"])
    return Problem(job["size"], job["seed"])


def run_reference(job, output):
    from benchmarks.pc_c1_stage1_job import host_record, run_provenance

    output.mkdir(parents=True, exist_ok=True)
    metadata = dict(job=job, status="started", levels={}, host=host_record(), **run_provenance())
    filename = output / "reference.json"
    write_json(filename, metadata)
    problem = make_problem(job)
    control = job.get("problem")
    levels = ladder_levels(job)
    targets = (job["horizon"],) if control else TARGETS
    operators, reaction = split(problem)
    gate = rhs_identity(problem, job.get("seed", 20260821), operators, reaction)
    metadata.update(rhs_identity=gate, targets=targets)
    if gate["passed"]:
        advance, partial = kernels(operators, reaction)
        state = initial(problem)
        for level in levels:
            started = perf_counter()
            try:
                states = integrate_level(state, level, targets, advance, partial)
            except Instability as error:
                metadata.update(status="unstable", instability_time=error.time, unstable_level=level)
                break
            np.savez(output / f"{level}.npz", **{
                f"{index}_{field}": states[t][field]
                for index, t in enumerate(targets) for field in FIELDS
            })
            metadata["levels"][level] = {"seconds": perf_counter() - started}
            write_json(filename, metadata)
        else:
            metadata["status"] = "complete"
    else:
        metadata["status"] = "rhs_identity_failed"
    write_json(filename, metadata)
    seal_artifact(output)
    return metadata["status"] == "complete"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("job")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    job, = (job for job in read_json(args.plan)["reference_jobs"] if job["id"] == args.job)
    return 0 if run_reference(job, args.output) else 1


if __name__ == "__main__":
    raise SystemExit(main())
