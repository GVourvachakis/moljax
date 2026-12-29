"""Measure fixed-restart and staged GMRES on one adaptive integration case.

The preconditioner, model, method, tolerances, initial state and horizon match
across the three arms. Each uses a Krylov budget of 50. The fixed arms restart
at 20 and 50; the staged arm starts at 5 and doubles as needed. Each arm picks
its own time steps. The first call includes compilation, steady timing excludes
it, and a separate instrumented run counts residuals and JVPs.

    python -m benchmarks.benchmark_growing_basis output.json --problem schnakenberg
"""

import argparse
import json
from dataclasses import replace
from functools import partial
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks import benchmark_mean_field as bench
from benchmarks.benchmark_error_estimate import FIRST_STEPS, HORIZONS, problem_for
from moljax.core import Grid2D
from moljax.core.model import create_brusselator_periodic_fft

ARMS = {
    "restart_20_budget_50": (20, False),
    "restart_50_budget_50": (50, False),
    "staged_5_budget_50": (5, True),
}
MAIN = ("schnakenberg", "rescaled-brusselator")


def rescaled_brusselator(size, seed):
    gamma, a, b = 1000, 1.0, 1.8
    grid = Grid2D.uniform(size, size, 0.0, 1.0, 0.0, 1.0)
    model, cache, _ = create_brusselator_periodic_fft(grid, Du=1, Dv=16, a=a, b=b)
    original, = model.nonlinear_ops

    def scaled_reaction(state, grid, t, params):
        reaction = original.apply(state, grid, t, params)
        return jax.tree.map(lambda value: gamma * value, reaction)

    model = replace(model, nonlinear_ops=(replace(original, apply=scaled_reaction),))
    rng = np.random.RandomState(seed)
    y0 = {name: jnp.pad(jnp.asarray(base * (1.0 + 0.01 * rng.randn(size, size))), grid.n_ghost)
          for name, base in zip(bench.FIELDS, (a, b / a), strict=True)}
    return bench.Problem(model, cache, model.apply_bcs(y0, 0.0))


def measure(name, seed, size, method, rtol, repeats):
    main = name in MAIN
    spec = {
        "problem": name, "seed": seed, "size": size, "method": method, "rtol": rtol,
        "horizon": 100 if main else HORIZONS[name],
        "dt0": 0.01 if main else FIRST_STEPS[name],
        "newton_tol": 1e-7 if size == 128 and name == "schnakenberg" else 1e-8,
    }
    problem = rescaled_brusselator(size, seed) if name == "rescaled-brusselator" else problem_for(name, size, seed)
    inverse = problem.preconditioner("mean-field" if main else "FFT")
    original_params = bench.NKParams

    def run(arm, *, counted=False):
        restart, grow_basis = ARMS[arm]
        settings = spec | {"restart": restart}
        with patch.object(bench, "NKParams", partial(original_params, grow_basis=grow_basis)):
            if counted:
                counts, _ = bench.counted(problem, settings, inverse)
                return counts
            start = perf_counter()
            result = jax.block_until_ready(bench.integrate(problem, settings, inverse))
            elapsed = perf_counter() - start
        return bench.stats(result, spec["horizon"]) | {"seconds": elapsed}

    data = {arm: {"first_call": run(arm), "trials": []} for arm in ARMS}
    for repeat in range(repeats):
        for arm in ARMS if repeat % 2 == 0 else reversed(ARMS):
            data[arm]["trials"].append(run(arm))
    for arm, row in data.items():
        row["counted"] = run(arm, counted=True)
        seconds = [trial["seconds"] for trial in row["trials"]]
        row["median_seconds"] = median(seconds)
        row["range_seconds"] = [min(seconds), max(seconds)]
        row["matches_counted_counts"] = all(
            all(r[key] == row["counted"][key] for key in ("accepted", "rejected", "status"))
            for r in [row["first_call"], *row["trials"]]
        )
    return {"job": spec, "arms": data, "versions": {
        name: version(name) for name in ("jax", "jaxlib", "numpy", "scipy")
    }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--problem", choices=(*HORIZONS, "rescaled-brusselator"), default="schnakenberg")
    parser.add_argument("--size", type=int, choices=(64, 128), default=64)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--method", choices=("cn", "bdf2"), default="cn")
    parser.add_argument("--rtol", default="1e-4")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least one")
    if args.problem not in MAIN and args.seed not in (None, 42):
        parser.error("the adopted control initial states use study seed 42")
    seeds = {"schnakenberg": 49, "rescaled-brusselator": 47}
    seed = args.seed if args.seed is not None else seeds.get(args.problem, 42)
    jax.config.update("jax_enable_x64", True)
    row = measure(args.problem, seed, args.size, args.method, args.rtol, args.repeats)
    args.output.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
