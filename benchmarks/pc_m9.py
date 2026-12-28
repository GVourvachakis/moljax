"""Measure the public growing-basis option against both GMRES restart sizes."""

import argparse
import json
from dataclasses import replace
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks import benchmark_mean_field as bench
from benchmarks.pc_c1_stage1_artifact import seal_artifact, sha, verify_artifact
from moljax.core import Grid2D
from moljax.core.model import create_brusselator_periodic_fft, create_gray_scott_periodic_fft
from moljax.experimental.brusselator_conditioning import (
    REGIMES,
    _initial_state,
    build_brusselator_system,
)

ARMS = ("D0", "D1", "G")


def rescaled_brusselator(size, seed):
    grid = Grid2D.uniform(size, size, 0.0, 1.0, 0.0, 1.0)
    model, cache, _ = create_brusselator_periodic_fft(grid, Du=1, Dv=16, a=1.0, b=1.8)
    original, = model.nonlinear_ops

    def scaled_reaction(state, grid, t, params):
        reaction = original.apply(state, grid, t, params)
        return jax.tree.map(lambda x: 1000*x, reaction)

    model = replace(model, nonlinear_ops=(replace(original, apply=scaled_reaction),))
    rng = np.random.RandomState(seed)
    y0 = {name: jnp.pad(jnp.asarray(base*(1.0+0.01*rng.randn(size, size))), grid.n_ghost)
          for name, base in zip(bench.FIELDS, (1.0, 1.8), strict=True)}
    return bench.Problem(model, cache, model.apply_bcs(y0, 0.0))


def problem_for(job):
    name, size, seed = job["problem"], job["size"], job["seed"]
    if name == "schnakenberg":
        return bench.schnakenberg(size, seed)
    if name == "rescaled-brusselator":
        return rescaled_brusselator(size, seed)
    length = 2.5 if name == "gray-scott" else 5.0
    grid = Grid2D.uniform(size, size, 0.0, length, 0.0, length)
    if name == "gray-scott":
        model, cache, _ = create_gray_scott_periodic_fft(grid)
        x, y = grid.meshgrid(include_ghost=True)
        q = jnp.exp(-8.0*((x-1.25)**2+(y-1.25)**2))
        state = model.apply_bcs({"u":1.0-0.5*q, "v":0.25*q}, 0.0)
    else:
        regime = REGIMES[name]
        model, cache, _ = build_brusselator_system(regime, grid)
        state = _initial_state(model, regime, 1e-3, 20260821)
    return bench.Problem(model, cache, state)


def measure(job, cell):
    problem = problem_for(job)
    inverse = problem.preconditioner("mean-field" if job["main"] else "FFT")
    nk_params = bench.NKParams
    rows, endpoints = {}, {}
    for arm in ARMS:
        spec = job | cell | {"restart": 50 if arm=="D1" else 20}
        with patch.object(bench, "NKParams", partial(nk_params, grow_basis=arm=="G")):
            counts, state = bench.counted(problem, spec, inverse)
            jax.block_until_ready(bench.integrate(problem, spec, inverse))
        if counts["complete"]:
            endpoints[arm] = bench.interior(state, problem.model.grid)
        rows[arm] = {"counted": counts, "trials": []}
        print(job["id"], cell["rtol"], arm, counts, flush=True)
    for repeat in range(job["repeats"]):
        for arm in ARMS if repeat%2==0 else reversed(ARMS):
            spec = job | cell | {"restart": 50 if arm=="D1" else 20}
            with patch.object(bench, "NKParams", partial(nk_params, grow_basis=arm=="G")):
                start = perf_counter()
                result = jax.block_until_ready(bench.integrate(problem, spec, inverse))
                seconds = perf_counter()-start
            rows[arm]["trials"].append(bench.stats(result, job["horizon"]) | {"seconds": seconds})
    for arm in rows.values():
        times = [r["seconds"] for r in arm["trials"]]
        arm["median_seconds"] = median(times)
        arm["range_seconds"] = [min(times), max(times)]
        arm["matches_counted_counts"] = all(
            all(r[key]==arm["counted"][key] for key in ("accepted","rejected","status")) for r in arm["trials"])
    distance = bench.distance(endpoints["D1"],endpoints["G"]) if {"D1","G"}<=endpoints.keys() else None
    return {"job_id":job["id"],"problem":job["problem"],"main":job["main"],
            "seed":job["seed"],"method":job["method"],"rtol":cell["rtol"],
            "arms":rows,"end_distance":distance}


def score(row):
    if "arms" not in row:
        return row | {"work":None,"time":None,"complete":False}
    arms = row["arms"]
    d0,d1,g = (arms[x]["counted"] for x in ARMS)
    reliable = all(a["counted"]["complete"] and all(r["complete"] for r in a["trials"]) for a in arms.values())
    baseline = "D1" if row["main"] else "D0"
    time_ratio = arms["G"]["median_seconds"]/arms[baseline]["median_seconds"]
    jvp_ratio = g["jvps"]/d1["jvps"] if d1["jvps"] else None
    delta = {key:g[key]-d0[key] for key in ("jvps","attempts","accepted")}
    limit = {key:max(1.,.01*d0[key]) for key in delta}
    if not reliable:
        work = None
    elif row["main"]:
        work = g["solver_failures"]-d1["solver_failures"]<=1 and jvp_ratio is not None and jvp_ratio<=1.05
    else:
        work = all(abs(delta[key])<=limit[key] for key in delta)
    return row | {"complete":reliable, "work":work,"time":time_ratio<=1.05 if reliable else None,
                  "time_ratio":time_ratio,"main_jvp_ratio":jvp_ratio,
                  "solver_failure_delta_g_d1":g["solver_failures"]-d1["solver_failures"],
                  "control_deltas":delta,"control_limits":limit}


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, sort_keys=True) + "\n")


def run_cell(plan, job, study, output):
    rows = []
    for c in job["cells"]:
        rows.append(measure(job, c))
        jax.clear_caches()
    output.mkdir()
    write(output/"cell.json", {"job":job["id"],"rows":rows,"study_commit":study,"plan_sha256":sha(plan)})
    seal_artifact(output)


def summary(plan_path, study, artifacts, output):
    plan = json.loads(plan_path.read_text())
    payload = {}
    checks = artifacts/"pc-m9-defaults"
    verify_artifact(checks)
    hashes = json.loads((checks/"lowering.json").read_text())
    if not hashes["equal"]:
        raise ValueError("the default lowerings differ from upstream")
    for folder in sorted(artifacts.glob("pc-m9-cell-*")):
        verify_artifact(folder)
        row = json.loads((folder/"cell.json").read_text())
        key = row["job"]
        if row["study_commit"]!=study or row["plan_sha256"]!=sha(plan_path) or key in payload:
            raise ValueError(f"{key}: inconsistent artifact provenance")
        payload[key]=row["rows"]
    rows = [score(row) for job in plan["jobs"]
            for row in payload.get(job["id"],[{"job_id":job["id"],"problem":job["problem"],"main":job["main"],
                        "seed":job["seed"],"method":job["method"],"rtol":c["rtol"]} for c in job["cells"]])]
    conditions = {"main_work":all(r["work"] is True for r in rows if r["main"]),
                  "control_work":all(r["work"] is True for r in rows if not r["main"]),
                  "time":all(r["time"] is True for r in rows)}
    if all(conditions.values()):
        verdict = "The option is ready for a pull request"
    elif not conditions["main_work"] or not conditions["control_work"]:
        verdict = "Hold the pull request under the registered work conditions"
    else:
        verdict = "The work conditions hold and the time condition fails"
    output.mkdir()
    write(output/"pc_m9.json", {"study_commit":study,"plan_sha256":sha(plan_path),"rows":rows,
                              "default_hashes":hashes,"conditions":conditions,"verdict":verdict})
    seal_artifact(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("study")
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cell")
    mode.add_argument("--artifacts", type=Path)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    if args.cell:
        job, = (job for job in json.loads(args.plan.read_text())["jobs"] if job["id"]==args.cell)
        run_cell(args.plan, job, args.study, args.output)
    else:
        summary(args.plan, args.study, args.artifacts, args.output)


if __name__ == "__main__":
    main()
