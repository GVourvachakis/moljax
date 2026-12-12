"""Registered Stage E trajectories, shared solver substitution and return records."""

import argparse
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import jax.numpy as jnp

from benchmarks import pc_m2_observer as obs
from benchmarks import pc_m3_grow_gmres as grow
from benchmarks import pc_m3_stage_b as base
from benchmarks import pc_m3_stage_d as stage_d
from benchmarks.pc_m3_stage_a import with_globals
from moljax.core import newton_krylov as nk
from moljax.core import stepping as st

PROTOCOL = base.RESULTS / "PC_M3_STAGE_E_PROTOCOL.md"
PAIRED_ARMS = ("D1", "E")
CONTROL_ARMS = ("D0", "D1", "E", "D0d")
TIMED_ARMS = PAIRED_ARMS
CASES = base.PRIMARY + base.CONTROLS
GrowthWork = NamedTuple("GrowthWork", [*obs.Work.__annotations__.items(), ("grown_cycles", int)])


class Totals(base.Totals):
    def __init__(self):
        super().__init__()
        self.grown_cycles = 0

    def __call__(self, row):
        super().__call__(row)
        self.grown_cycles += row["primary"]["grown_cycles"] + row["auxiliary"]["grown_cycles"]


def parameters(arm):
    if arm not in CONTROL_ARMS:
        raise ValueError(f"unknown Stage E arm {arm}")
    return nk.NKParams()._replace(restart=50 if arm == "D1" else 20)


def linear_solver(arm):
    if arm == "E":
        return "grow_gmres_solve"
    return "core_direct" if arm == "D0d" else "core_substituted"


def core_counted(*args, **kwargs):
    return (*obs.gmres_with_work()(*args, **kwargs), jnp.int32(0))


@lru_cache(maxsize=2)
def growth_newton(solver):
    """Reuse the pinned observer's source edits, adding one accumulated counter."""
    make_newton = obs.clone(
        obs.newton_with_work.__wrapped__,
        [
            ("cycles, exhausted = _gmres_solve", "cycles, exhausted, grown = _gmres_solve"),
            (
                "                stagnated,\n            )",
                "                stagnated,\n                state.work.grown_cycles + grown,\n            )",
            ),
            (
                "*(jnp.array(0, jnp.int32) for _ in range(7)), jnp.array(False))",
                "*(jnp.array(0, jnp.int32) for _ in range(7)), jnp.array(False), jnp.int32(0))",
            ),
        ],
        Work=GrowthWork,
        gmres_with_work=lambda: solver,
    )
    return make_newton()


@lru_cache(maxsize=2)
def substituted_builders(plain_solver, observed_solver):
    plain_nk = with_globals(nk.newton_krylov_solve, _gmres_solve=plain_solver)
    counted_nk = growth_newton(observed_solver)
    steps = (st.be_step, st.cn_step, st.bdf2_step)
    observed = tuple(obs.step_with_work(step, counted_nk) for step in steps)
    be, cn, bdf2 = (with_globals(step, newton_krylov_solve=plain_nk) for step in steps)
    return (
        with_globals(obs.build_driver, observed_steps=lambda: observed),
        with_globals(st._build_adaptive_driver, be_step=be, cn_step=cn, bdf2_step=bdf2),
    )


def builders(arm):
    if arm == "D0d":
        observed, _ = substituted_builders(nk._gmres_solve, core_counted)
        return observed, st._build_adaptive_driver
    if arm == "E":
        return substituted_builders(grow.gmres_solve, grow.gmres_with_work)
    return substituted_builders(nk._gmres_solve, core_counted)


def environment():
    return base.mf.environment() | {"stage_e_protocol_sha256": base.sha(PROTOCOL)}


plain_driver = with_globals(stage_d.plain_driver, builders=builders, parameters=parameters)
observed_driver = with_globals(stage_d.observed_driver, builders=builders, parameters=parameters)
executable = with_globals(stage_d.executable, plain_driver=plain_driver)
laptop_timing = with_globals(
    stage_d.laptop_timing,
    CONTROL_ARMS=CONTROL_ARMS,
    TIMED_ARMS=TIMED_ARMS,
    environment=environment,
    executable=executable,
    linear_solver=linear_solver,
)
_integrate = with_globals(
    stage_d.trajectory,
    environment=environment,
    observed_driver=observed_driver,
    linear_solver=linear_solver,
)


def trajectory(config, arm, *, smoke=False):
    totals = Totals()
    row, fields = _integrate(config, arm, smoke=smoke, totals_factory=lambda: totals)
    if arm == "E":
        row["counts"]["grown_cycles"] = totals.grown_cycles
    return row, fields


def hosted(index, arm, output, failure, elapsed):
    config = CASES[index]
    expected = PAIRED_ARMS if config in base.PRIMARY else ("E",)
    if arm not in expected:
        raise ValueError(f"unexpected hosted arm for {config}: {arm}")
    if failure:
        row = {
            "config": config,
            "arm": arm,
            "solver": linear_solver(arm),
            "status": "time limit" if failure == 124 else "worker failed",
            "exit_status": failure,
            "runner_seconds": elapsed,
            "environment": environment(),
        }
        fields = {}
    else:
        row, fields = trajectory(config, arm)
    base.save_result(output, row | {"index": index}, fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    job = sub.add_parser("job")
    job.add_argument("index", type=int, choices=range(len(CASES)))
    job.add_argument("arm", choices=PAIRED_ARMS)
    job.add_argument("output", type=Path)
    job.add_argument("--failure", type=int, default=0)
    job.add_argument("--elapsed", type=int, default=0)
    time = sub.add_parser("time")
    time.add_argument("config", choices=base.CONTROLS + base.TIMED)
    time.add_argument("output", type=Path)
    time.add_argument("repeat", type=int)
    time.add_argument("--limit", type=int)
    args = parser.parse_args()
    obs.check_core()
    if args.command == "job":
        hosted(args.index, args.arm, args.output, args.failure, args.elapsed)
    else:
        laptop_timing(args.config, args.output, args.repeat, args.limit)


if __name__ == "__main__":
    main()
