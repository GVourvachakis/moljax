"""Count PC-D1 trajectories and measure the first Newton systems on the interior."""

import argparse
import inspect
import json
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks import benchmark_mean_field as bench
from benchmarks import pc_d1_measures as measures
from benchmarks import pc_m12, pc_m12_problems
from benchmarks.pc_c1_stage1_artifact import seal_artifact, sha

EXTRA = {
    "gierer-meinhardt": measures.gierer_meinhardt,
    "lengyel-epstein": measures.lengyel_epstein,
    "fitzhugh-nagumo": measures.fitzhugh_nagumo,
}
ARMS = ("FFT", "mean-field")


def build(cell):
    name = cell["problem"]
    if name in EXTRA:
        return EXTRA[name](cell["size"], cell["seed"])
    return pc_m12_problems.problem_for(cell)


def clone(func, changes, injected=None):
    """Make a benchmark-only copy with asserted source anchors."""
    source = inspect.getsource(func)
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError(f"{func.__name__}: source anchor changed: {old}")
        source = source.replace(old, new)
    namespace = {}
    globals_ = func.__globals__ if injected is None else func.__globals__ | injected
    exec(compile(source, inspect.getsourcefile(func), "exec"), globals_, namespace)
    return namespace[func.__name__]


def counted(problem, cell, arm, budget, limit=None):
    settings = cell | {"horizon": float(cell["horizon"]), "restart": budget}
    inverse = problem.preconditioner(arm)
    params = partial(bench.NKParams, max_krylov_iters=budget)
    with ExitStack() as edits:
        edits.enter_context(patch.object(bench, "NKParams", params))
        if limit is not None:
            driver = clone(bench.st._build_adaptive_driver, (
                ("state.n_accepted < max_steps", "state.n_accepted + state.n_rejected < max_steps"),
                ("final_state.n_accepted >= max_steps",
                 "final_state.n_accepted + final_state.n_rejected >= max_steps"),
            ))
            integrate = bench.st.adaptive_integrate

            def limited(*args, **kwargs):
                return integrate(*args, **(kwargs | {"max_steps": limit}))

            edits.enter_context(patch.object(bench.st, "_build_adaptive_driver", driver))
            edits.enter_context(patch.object(bench.st, "adaptive_integrate", limited))
        return bench.counted(problem, settings, inverse)[0]


@contextmanager
def observe(problem, callback, *, flags_only=False):
    """Read the initial Newton residual already evaluated by core."""
    interior = problem.model.grid.interior_slice
    fields = tuple(sorted(problem.y0))
    location = {}

    def prepare_record(state, coefficient, r0, scale):
        vector = jnp.stack([r0[f][interior] for f in fields])
        active = jnp.any(vector != 0)
        if flags_only:
            jax.debug.callback(callback, active, ordered=True)
            return
        start = jnp.stack([state[f][interior] for f in fields])
        kind, t = location["solve"]
        emit = partial(callback, kind)
        # Scale the residual just as core does for its BDF2 preconditioner.
        # Its nonzero scalar factor cannot affect a relative trial solve.
        jax.debug.callback(emit, t, coefficient, start, -vector * scale, active, ordered=True)

    def wrap(original, kind, t_index):
        def step(*args, **kwargs):
            location["solve"] = (kind, args[t_index] if len(args) > t_index else kwargs["t"])
            return original(*args, **kwargs)
        return step

    updated = clone(bench.st.newton_krylov_solve, (
        ("    r0 = residual_fn(x0)",
         "    r0 = residual_fn(x0)\n    prepare_record(x0, precond_dt, r0, precond_scale)"),
    ), {"prepare_record": prepare_record})
    with ExitStack() as edits:
        edits.enter_context(patch.object(bench.st, "newton_krylov_solve", updated))
        for kind, t_index in (("be", 2), ("cn", 2), ("bdf2", 3)):
            name = kind + "_step"
            edits.enter_context(patch.object(bench.st, name, wrap(getattr(bench.st, name), kind, t_index)))
        yield


def stride(flags):
    # Number each visited solve from zero, before excluding zero RHS values.
    best = 1
    for s in range(1, (len(flags) - 1) // 149 + 1, 2):
        if sum(flags[::s]) >= 150:
            best = s
    return best


def record(problem, cell, first, flags, sample_stride):
    saved = []
    early = None
    visited = 0

    def capture(kind, t, coefficient, state, rhs, active):
        nonlocal early, visited
        if bool(active) != flags[visited]:
            raise ValueError(f"recorded solve {visited} changed its zero-residual flag")
        if early is None and kind != "be" and float(t) >= 0.02 * cell["horizon"]:
            early = {"index": visited, "method": kind, "t": float(t),
                     "state": np.array(state)}
        if visited % sample_stride == 0 and bool(active):
            saved.append({"index": visited, "method": kind, "t": float(t), "c": float(coefficient),
                          "state": np.array(state), "rhs": np.array(rhs)})
        visited += 1

    with observe(problem, capture):
        second = counted(problem, cell, "mean-field", 150)
    assert visited == len(flags)
    gate = all(first[k] == second[k] for k in ("attempts", "accepted"))
    return saved, early, second, gate


def system_builder(problem):
    model = problem.model
    fields = tuple(sorted(problem.y0))
    coeffs = np.asarray([model.params.get("D" + f, 0) for f in fields])
    symbol = np.asarray(problem.fft_cache.laplacian_symbol)

    def reaction(x):
        state = dict(zip(fields, x, strict=True))
        terms = [op.apply(state, model.grid, 0.0, model.params) for op in model.nonlinear_ops]
        return jnp.stack([sum(term[f] for term in terms) for f in fields])

    @jax.jit
    def pointwise_jacobian(x):
        directions = jnp.eye(len(fields), dtype=x.dtype)
        columns = jax.vmap(lambda direction: jax.jvp(
            reaction, (x,), (jnp.broadcast_to(direction[:, None, None], x.shape),)
        )[1])(directions)
        return jnp.swapaxes(columns, 0, 1)

    def build_system(x, c):
        return measures.System(np.asarray(pointwise_jacobian(x)), c, coeffs, symbol)

    return build_system


def diagnose(system, rhs):
    result = {}
    for arm in ARMS:
        eigenvalue, products = system.smallest_symmetric_eigenvalue(arm)
        iterations, history = system.trial(rhs.ravel(), arm)
        result[arm] = {"nu": eigenvalue, "nu_products_A": products, "nu_products_AT": products,
                       "iterations": 301 if iterations >= 300 else iterations,
                       "trial_products_A": len(history) - 1, "residual_after_50": float(history[min(50, len(history) - 1)])}
    return result | {"sigma": system.reaction_size()}


def early_budget(build_system, sample):
    systems = []
    for c in (0.5, 1.0):
        system = build_system(sample["state"], c)
        val, cost = system.smallest_symmetric_eigenvalue("FFT")
        counts = []
        for seed in range(3):
            rhs = np.random.RandomState(seed).randn(system.size)
            k, _ = system.trial(rhs, "FFT")
            counts.append(k)
        systems.append({"c": c, "FFT_nu": val, "sigma": system.reaction_size(),
                        "FFT_nu_products_A": cost, "FFT_nu_products_AT": cost,
                        "trials": counts})
    k = min(300, max(k for system in systems for k in system["trials"]))
    return {"state": {key: value for key, value in sample.items() if key != "state"},
            "systems": systems, "K": k, "B": max(50, (5 * k + 3) // 4)}


def run(plan_path, job_id, study, output):
    plan = json.loads(plan_path.read_text())
    cell, = (job for job in plan["jobs"] if job["id"] == job_id)
    problem = build(cell)
    flags = []
    with observe(problem, lambda active: flags.append(bool(active)), flags_only=True):
        m150 = counted(problem, cell, "mean-field", 150)
    pick = stride(flags)
    saved, early, second, equal = record(problem, cell, m150, flags, pick)
    build_system = system_builder(problem)
    systems = [{k: r[k] for k in ("index", "method", "t", "c")} | diagnose(build_system(r["state"], r["c"]), r["rhs"])
               for r in saved] if equal else []
    print(job_id, "recording", len(saved), "s", pick, "match", equal, flush=True)
    budget = early_budget(build_system, early) if early is not None and equal else None
    counts = {"M150": m150, "recording": second}
    for arm, inverse, value, limit in (("F150", "FFT", 150, None),
                                      ("F50", "FFT", 50, plan["F50_attempt_cap"]),
                                      ("M50", "mean-field", 50, None)):
        counts[arm] = counted(problem, cell, inverse, value, limit)
        print(job_id, arm, counts[arm], flush=True)
    counts["FB"] = counted(problem, cell, "FFT", budget["B"]) if budget else None
    data = {"cell": cell, "processor": pc_m12.processor(), "study_commit": study, "plan_sha256": sha(plan_path),
            "counts": counts, "recording_matches": equal, "visited_solves": len(flags), "stride": pick,
            "systems": systems, "early": budget}
    output.mkdir()
    (output / "cell.json").write_text(json.dumps(data, indent=2, allow_nan=False, sort_keys=True) + "\n")
    seal_artifact(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("study")
    parser.add_argument("output", type=Path)
    parser.add_argument("--cell", required=True)
    args = parser.parse_args()
    run(args.plan, args.cell, args.study, args.output)


if __name__ == "__main__":
    main()
