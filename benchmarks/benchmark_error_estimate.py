"""Measure auxiliary and defect estimates at one tolerance on a periodic problem.

Both arms call the public adaptive driver with the same model, start, horizon,
method, first step, tolerances and preconditioner. Each chooses its own steps.
The benchmark counts solver work in one run per arm, then times callback-free
runs after warm-up. Matched-error comparisons require a reference and are
given separately in the study results.

For example:
    python -m benchmarks.benchmark_error_estimate measurement.json --problem gray-scott
"""

import argparse
import json
from functools import partial
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import jax
import jax.numpy as jnp

from benchmarks import benchmark_mean_field as bench
from moljax.core import Grid2D
from moljax.core.model import create_gray_scott_periodic_fft
from moljax.experimental.brusselator_conditioning import (
    REGIMES,
    _initial_state,
    build_brusselator_system,
)

HORIZONS = {"schnakenberg": 2, "gray-scott": 1, "hopf": 50, "turing": 200}
FIRST_STEPS = {"schnakenberg": 0.01, "gray-scott": 0.05, "hopf": 0.1, "turing": 0.1}


def problem_for(name, size, seed):
    if name == "schnakenberg":
        return bench.schnakenberg(size, seed)
    length = 2.5 if name == "gray-scott" else 5.0
    grid = Grid2D.uniform(size, size, 0.0, length, 0.0, length)
    if name == "gray-scott":
        model, cache, _ = create_gray_scott_periodic_fft(grid)
        x, y = grid.meshgrid(include_ghost=True)
        q = jnp.exp(-8.0 * ((x - 1.25) ** 2 + (y - 1.25) ** 2))
        state = model.apply_bcs({"u": 1.0 - 0.5 * q, "v": 0.25 * q}, 0.0)
    else:
        regime = REGIMES[name]
        model, cache, _ = build_brusselator_system(regime, grid)
        state = _initial_state(model, regime, 1e-3, 20260821)
    return bench.Problem(model, cache, state)


def measure(name, seed, method, rtol, repeats):
    main = name == "schnakenberg"
    spec = dict(problem=name, seed=seed, size=64, method=method, rtol=rtol,
                horizon=HORIZONS[name], dt0=FIRST_STEPS[name], restart=50 if main else 20,
                newton_tol=1e-8)
    problem = problem_for(name, spec["size"], seed)
    inverse = problem.preconditioner("mean-field" if main else "FFT")
    adaptive_integrate = bench.st.adaptive_integrate
    arms = ("auxiliary", "defect")
    data = {}
    for arm in arms:
        with patch.object(bench.st, "adaptive_integrate", partial(adaptive_integrate, error_estimate=arm)):
            counted, _ = bench.counted(problem, spec, inverse)
            jax.block_until_ready(bench.integrate(problem, spec, inverse))
        data[arm] = {"counted": counted, "trials": []}
    for repeat in range(repeats):
        for arm in arms if repeat % 2 == 0 else reversed(arms):
            with patch.object(bench.st, "adaptive_integrate", partial(adaptive_integrate, error_estimate=arm)):
                start = perf_counter()
                result = jax.block_until_ready(bench.integrate(problem, spec, inverse))
                seconds = perf_counter() - start
            data[arm]["trials"].append(bench.stats(result, spec["horizon"]) | {"seconds": seconds})
    for arm in data.values():
        arm["median_seconds"] = median(row["seconds"] for row in arm["trials"])
        arm["matches_counted_counts"] = all(
            all(r[key] == arm["counted"][key] for key in ("accepted", "rejected", "status"))
            for r in arm["trials"]
        )
    return {"job": spec, "arms": data,
            "versions": {p: version(p) for p in ("jax", "jaxlib", "numpy", "scipy")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--problem", choices=HORIZONS, default="schnakenberg")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--method", choices=("cn", "bdf2"), default="cn")
    parser.add_argument("--rtol", default="1e-4")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least one")
    if args.problem != "schnakenberg" and args.seed not in (None, 42):
        parser.error("the adopted control initial states use study seed 42")
    seed = args.seed if args.seed is not None else (45 if args.problem == "schnakenberg" else 42)
    jax.config.update("jax_enable_x64", True)
    row = measure(args.problem, seed, args.method, args.rtol, args.repeats)
    args.output.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
