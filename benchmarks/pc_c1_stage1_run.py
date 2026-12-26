"""Instrument one online trajectory while retaining the Stage 0 baseline path."""

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks import pc_c1_run as stage0
from benchmarks.pc_c1_a3 import SharedPort
from benchmarks.pc_c1_fidelity import lower_python_steps
from benchmarks.pc_c1_hooks import Arm
from benchmarks.pc_c1_problem import FIELDS, TIMES, Cell, Problem, pointwise_reaction_blocks
from benchmarks.pc_c1_stage1_plan import (
    ARMS,
    CAPS,
    COMPARATOR_RTOL,
    initial_step,
    nominal_step,
    read_json,
    run_horizon,
    write_json,
)
from moljax.core import Grid2D
from moljax.core.fft_solvers import extract_interior
from moljax.core.model import create_gray_scott_periodic_fft
from moljax.core.preconditioners import create_fft_preconditioner

ARM_CONFIG = {"H1": Arm(hold=True), "M": Arm(memory=(0.7, 5, 1.2))}


def build_hook_arm(port, build, args, kwargs):
    return build(*args, **(kwargs | {"arm": ARM_CONFIG[port.name]}))


def build_estimator_arm(port, build, args, kwargs):
    from benchmarks.pc_c1_stage1_estimator import build_driver

    port.build_driver = build_driver
    return build(*args, **kwargs)


class ProgramMismatch(Exception):
    """The lowered text disagrees with the registered program."""


class TrajectoryPort(SharedPort):
    """Use the same compiled callback path as the Stage 0 fidelity runs."""

    def __init__(self, name, replicate, horizon, output, expected=None, nominal=0.01, *, targets=TIMES):
        self.targets = tuple(targets)
        self.dt0 = initial_step(name, replicate, nominal)
        super().__init__((self.dt0,))
        self.name = name
        self.horizon = horizon
        self.output = output
        self.expected = expected

    def build(self, model, method, max_steps, save_every, pid, preconditioner, params, watch, **kwargs):
        if self.name in CAPS:
            pid = replace(pid, dt_max=CAPS[self.name])
        build = super().build
        args = (model, method, max_steps, save_every, pid, preconditioner, params, watch)
        spec = ARMS.get(self.name)
        if spec is not None and spec.builder is not None:
            builder = globals()[spec.builder]
            return builder(self, build, args, kwargs)
        return build(*args, **kwargs)

    def run(self, y0, t0, _end, _dt0):
        self.output.mkdir(parents=True, exist_ok=True)
        args = (y0, t0, self.horizon, self.dt0)
        lowering, self.hashes = lower_python_steps(self.driver, *args[:3], self.steps)
        observed = self.hashes[0]
        write_json(self.output / "program.json", {
            "lowered_sha256": observed,
            "expected_lowered_sha256": self.expected,
            "requested_dt0": self.dt0,
        })
        if self.expected is not None and observed != self.expected:
            raise ProgramMismatch(f"B SHA-256 {observed}; expected {self.expected}")
        self.executable = lowering.compile()
        self.result = self.executable(*args)
        return self.result

    def save_endpoint(self, record):
        if not record["complete"] or self.horizon in self.current.snapshots:
            return
        interior = {
            field: np.asarray(extract_interior(self.result.y_final[field], self.grid))
            for field in FIELDS
        }
        self.current.save_snapshot(self.horizon, self.horizon, interior)

    def record(self, cell, output, *, short=False):
        with patch.object(stage0.observer, "build_driver", self.build):
            if self.name == "E":
                from benchmarks.pc_c1_stage1_estimator import EstimatorObserver

                record = stage0.run_baseline(cell, output, short=short, observer_factory=EstimatorObserver)
            else:
                record = stage0.run_baseline(cell, output, short=short)
        record["planned_time"] = self.horizon
        record["complete"] = record["core_status"] == 0 and record["final_time"] == self.horizon
        record["lowered_sha256"] = self.hashes[0]
        record["requested_dt0"] = self.dt0
        first = next(stage0.read_rows(output / "attempts.jsonl.gz"), None)
        record["attempted_dt0"] = first["h"] if first else None
        if first is not None and first["h"] != self.dt0:
            raise ValueError(f"{cell.key} {self.name} attempted {first['h']!r}; requested {self.dt0!r}")
        self.save_endpoint(record)
        stage0.dump(output / "trajectory.json", record)
        return record


def control_problem(problem, size):
    """Construct the registered periodic control using its source initial condition."""
    result = Problem.__new__(Problem)
    length = 2.5 if problem == "gray-scott" else 5.0
    grid = Grid2D.uniform(size, size, 0.0, length, 0.0, length)
    result.grid = grid
    if problem == "gray-scott":
        model, fft_cache, diffusivities = create_gray_scott_periodic_fft(grid)
        x, y = grid.meshgrid(include_ghost=True)
        q = jnp.exp(-8.0 * ((x - 1.25) ** 2 + (y - 1.25) ** 2))
        result.y0 = model.apply_bcs({"u": 1.0 - 0.5 * q, "v": 0.25 * q}, 0.0)
    else:
        from moljax.experimental.brusselator_conditioning import (
            REGIMES,
            _initial_state,
            build_brusselator_system,
        )

        regime = REGIMES[problem]
        model, fft_cache, diffusivities = build_brusselator_system(regime, grid)
        result.y0 = _initial_state(model, regime, 1e-3, 20260821)
    result.model = model
    result.diffusivities = diffusivities
    result.preconditioner = create_fft_preconditioner({"u": "Du", "v": "Dv"}, fft_cache)
    result.blocks = jax.jit(
        lambda u: pointwise_reaction_blocks(result.reaction, u).reshape(size, size, 2, 2)
    )
    return result


def execute(job, name, output, expected):
    config = job["cell"]
    cell = Cell(config["size"], config["method"], config["rtol"], config.get("seed", 42), config["nk"])
    if name == "fidelity":
        start = perf_counter()
        values = stage0.run_core(cell)
        write_json(output / "fidelity.json", values | {"seconds": perf_counter() - start})
        return
    if name not in ("B", *ARMS, *COMPARATOR_RTOL):
        raise ValueError(f"Unknown run {name}")
    problem = config.get("problem")
    nominal = nominal_step(config)
    horizon = run_horizon(config, name)
    if name in COMPARATOR_RTOL:
        cell = replace(cell, rtol=COMPARATOR_RTOL[name])
    port = TrajectoryPort(name, job["replicate"], horizon, output, expected, nominal)
    if problem is None:
        port.record(cell, output)
    else:
        with patch.object(stage0, "Problem", lambda size, _seed: control_problem(problem, size)):
            port.record(cell, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("name")
    parser.add_argument("output", type=Path)
    parser.add_argument("--expected")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        execute(read_json(args.job), args.name, args.output, args.expected)
    except ProgramMismatch as error:
        print(error, flush=True)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
