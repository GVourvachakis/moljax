"""Wave 3 reference on the same periodic semi-discrete system as baseline B."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks.pc_c1_problem import FIELDS, TIMES, Problem
from benchmarks.pc_c1_run import cpu_model, dump
from moljax.core.fft_integrators import etdrk4_step
from moljax.core.fft_operators import DiffusionOperator
from moljax.core.fft_solvers import extract_interior

DT_COARSE = 5e-4
DT_FINE = DT_COARSE / 2
RHS_TOLERANCE = 1e-12


def split(problem):
    operators = {
        name: DiffusionOperator(problem.grid, coefficient, use_rfft=False)
        for name, coefficient in problem.diffusivities.items()
    }

    def reaction(y, t):
        # This model's reaction is pointwise and does not read ghost cells.
        return problem.model.nonlinear_rhs(y, t)

    return operators, reaction


def interior_rhs(problem, state, time):
    padded = {name: jnp.pad(state[name], problem.grid.n_ghost) for name in FIELDS}
    return {
        name: extract_interior(field, problem.grid)
        for name, field in problem.model.rhs(padded, time).items()
    }


def initial(problem):
    return {name: extract_interior(problem.y0[name], problem.grid) for name in FIELDS}


def relative_inf(value, reference):
    error = float(np.max(np.abs(np.asarray(value) - np.asarray(reference))))
    scale = float(np.max(np.abs(reference)))
    return error / scale if scale else (0.0 if error == 0 else float("inf"))


def rhs_identity(problem, seed, operators, reaction):
    rng = np.random.RandomState(seed)
    y0 = initial(problem)
    states = [y0, *(
        {name: field + 0.01 * rng.randn(*field.shape) for name, field in y0.items()}
        for _ in range(10)
    )]
    worst = {name: 0.0 for name in FIELDS}
    for y in states:
        mol = interior_rhs(problem, y, 0.0)
        nonlin = reaction(y, 0.0)
        for name in FIELDS:
            other = operators[name].matvec(y[name]) + nonlin[name]
            error = relative_inf(other, mol[name])
            worst[name] = max(worst[name], error) if np.isfinite(error) else float("inf")
    return {
        "states": len(states),
        "seed": seed,
        "max_relative_inf_difference": {
            name: value if np.isfinite(value) else None for name, value in worst.items()
        },
        "tolerance": RHS_TOLERANCE,
        "passed": all(value <= RHS_TOLERANCE for value in worst.values()),
    }


def kernels(operators, reaction):
    def step(y, t, dt):
        return etdrk4_step(y, t, dt, operators, reaction)

    @jax.jit
    def advance(y, start, count, dt):
        return jax.lax.fori_loop(0, count, lambda i, state: step(state, (start + i) * dt, dt), y)

    return advance, jax.jit(step)


def grid_index(time, dt):
    index = int(time / dt)
    if (index + 1) * dt <= time:
        index += 1
    if index * dt > time:
        index -= 1
    return index


def stable(y):
    return all(np.all(np.isfinite(value)) and np.max(np.abs(value)) <= 1e3 for value in y.values())


def norm(state):
    return float(np.sqrt(sum(np.vdot(x, x).real for x in state.values())))


def snapshots(directory):
    if directory is None:
        return [], []
    rows, incomplete = [], []
    for path in sorted(directory.glob("pc-c1-b-*")):
        if not (path / "trajectory.json").is_file():
            incomplete.append(path.name)
            continue
        meta = json.loads((path / "trajectory.json").read_text())
        if not meta["complete"]:
            incomplete.append(path.name)
        if (path / "snapshots.json").is_file():
            targets = json.loads((path / "snapshots.json").read_text())
            for key, entry in targets.items():
                with np.load(path / f"snapshot-{entry['index']}.npz", allow_pickle=False) as data:
                    rows.append((meta["cell"]["key"], float(key), entry["time"], dict(data)))
    return rows, incomplete


def integrate_reference(problem, dt, advance, partial, sample_rows):
    """Advance the fixed grid and evaluate off-grid queries without perturbing it."""
    samples = defaultdict(list)
    for cell, target, time, values in sample_rows:
        samples[grid_index(time, dt)].append((cell, target, time, values))
    settle = {round(time / dt): float(time) for time in np.arange(201) * 0.5}
    targets = {round(time / dt): time for time in TIMES}
    indices = sorted(set(samples) | set(settle) | set(targets))
    current = 0
    y = initial(problem)
    states = {}
    settling_rhs, errors = [], []
    for index in indices:
        if index != current:
            y = jax.block_until_ready(advance(y, current, index - current, dt))
        time = index * dt
        if index in settle:
            if not stable(y):
                return {"instability_time": settle[index], "rhs_norm": settling_rhs}, states, errors
            settling_rhs.append({"t": settle[index], "rhs_norm": norm(interior_rhs(problem, y, time))})
        if index in targets:
            states[targets[index]] = {name: np.asarray(value) for name, value in y.items()}
        for cell, target, t_snapshot, values in samples[index]:
            h = t_snapshot - time
            reference = y if h == 0 else partial(y, time, h)
            errors.append({
                "cell": cell, "target": target, "time": t_snapshot,
                "relative_inf": {name: relative_inf(values[name], reference[name]) for name in FIELDS},
            })
        current = index

    final = states[100.0]
    return {
        "instability_time": None, "rhs_norm": settling_rhs,
        "settling_difference": [
            {"t": t, "norm": norm({name: state[name] - final[name] for name in FIELDS})}
            for t, state in states.items()
        ],
    }, states, errors


def run(size, seed, spacing, output, budget_artifacts=None, coarse_artifact=None):
    output.mkdir(parents=True, exist_ok=True)
    problem = Problem(size, seed)
    dt = DT_COARSE if spacing == "coarse" else DT_FINE
    operators, reaction = split(problem)
    gate = rhs_identity(problem, seed, operators, reaction)
    result = {
        "size": size, "seed": seed, "spacing": spacing, "dt": dt, "rhs_identity": gate,
        "cpu_model": cpu_model(), "status": "rhs_identity_failed",
    }

    def save():
        dump(output / "reference.json", result)

    save()
    if not gate["passed"]:
        return False

    advance, partial = kernels(operators, reaction)
    y0 = initial(problem)
    jax.block_until_ready(advance(y0, 0, 1, dt))
    start = perf_counter()
    jax.block_until_ready(advance(y0, 0, round(1 / dt), dt))
    seconds = perf_counter() - start
    projected = 100.0 * seconds
    result.update(segment_seconds=seconds, projected_seconds=projected, status="projected_timeout")
    save()
    if projected > 300 * 60:
        return False

    result["status"] = "integrating"
    save()
    sample_rows, incomplete = snapshots(budget_artifacts)
    curves, states, errors = integrate_reference(problem, dt, advance, partial, sample_rows)
    result.update(curves)
    if curves["instability_time"] is not None:
        result["status"] = "unstable"
        save()
        return False

    np.savez(output / "states.npz", **{
        f"{i}_{name}": states[t][name] for i, t in enumerate(TIMES) for name in FIELDS
    })
    if coarse_artifact is not None:
        with np.load(coarse_artifact / "states.npz", allow_pickle=False) as coarse:
            result["reference_indicator"] = [
                {"t": t, "relative_inf": {
                    name: relative_inf(coarse[f"{i}_{name}"], states[t][name]) for name in FIELDS
                }}
                for i, t in enumerate(TIMES)
            ]
        result["snapshot_errors"] = errors
        result["incomplete_baselines"] = incomplete
    result["status"] = "complete"
    save()
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", type=int, choices=(64, 128))
    parser.add_argument("seed", type=int, choices=(42, 43, 44))
    parser.add_argument("spacing", choices=("coarse", "fine"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--budget-artifacts", type=Path)
    parser.add_argument("--coarse-artifact", type=Path)
    args = parser.parse_args()
    if args.spacing == "fine" and (args.budget_artifacts is None or args.coarse_artifact is None):
        parser.error("fine integration requires the baseline and coarse artifacts")
    jax.config.update("jax_enable_x64", True)
    return 0 if run(args.size, args.seed, args.spacing, args.output, args.budget_artifacts, args.coarse_artifact) else 1


if __name__ == "__main__":
    raise SystemExit(main())
