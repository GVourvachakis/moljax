"""Hash the Stage 1 trajectory programs without compiling or executing them."""

import argparse
from importlib.metadata import version
from itertools import product
from pathlib import Path
from subprocess import check_output

import jax

from benchmarks import pc_c1_run as stage0
from benchmarks.pc_c1_fidelity import lower_python_steps
from benchmarks.pc_c1_problem import MAX_STEPS, Cell, Problem
from benchmarks.pc_c1_stage1_plan import METHODS, SETTINGS, TOLERANCES, write_json
from benchmarks.pc_c1_stage1_run import TrajectoryPort

REGISTERED_ARMS = ("B", "H1", "M", "C400", "C250", "C150", "C90")


def lower_one(cell, problem, arm):
    port = TrajectoryPort(arm, 0, 100., Path("."))
    watcher = stage0.observer.Observer(lambda row: None, seed=cell.seed)
    port.build(problem.model, cell.method_enum, MAX_STEPS, MAX_STEPS, cell.pid(),
               problem.preconditioner, stage0.nk_params(cell), watcher,
               rho=lambda y: stage0.observer.reaction_radius(problem, y), instruments=True)
    _, hashes = lower_python_steps(port.driver, problem.y0, 0., 100., (port.dt0,))
    return hashes[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--estimator", action="store_true")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    arms = REGISTERED_ARMS + (("E",) if args.estimator else ())
    rows = {}
    for method, rtol, setting in product(METHODS, TOLERANCES, SETTINGS):
        cell = Cell(64, method, rtol, nk=setting)
        problem = Problem(cell.size, cell.seed)
        rows[cell.key] = {}
        for arm in arms:
            rows[cell.key][arm] = lower_one(cell, problem, arm)
            jax.clear_caches()
    write_json(args.output, {
        "commit": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "backend": jax.default_backend(), "x64": bool(jax.config.jax_enable_x64),
        "versions": {name: version(name) for name in ("jax", "jaxlib", "numpy", "scipy")},
        "cpu_model": "laptop CPU (AMD Ryzen 7 5800H)", "hashes": rows,
    })


if __name__ == "__main__":
    main()
