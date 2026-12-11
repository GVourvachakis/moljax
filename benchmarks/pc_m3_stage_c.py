"""Descriptive Stage C replays and a narrow cycle benchmark. No trajectories."""

import argparse
import copy
import functools
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks import pc_m2_observer as obs
from benchmarks import pc_m2_plan as plan
from benchmarks import pc_m2_probes as probes
from benchmarks import pc_m2_summary as summary
from benchmarks import pc_m2_worker as worker
from benchmarks import pc_m3_stage_a as a
from benchmarks import pc_m3_stage_b as b
from benchmarks.pc_m3_bucketed_gmres import bucketed_cycle
from moljax.core import newton_krylov as nk

DIR = Path("benchmarks/results/pc_m3")
ARMS = ("A0", "A1", "G0", "G1")
SOLVES = ("primary", "auxiliary")


def interior(fields):
    return {k: v[1:-1, 1:-1] for k, v in fields.items()}


def ghost_share(fields):
    total = sum(jnp.sum(jnp.abs(v) ** 2) for v in fields.values())
    ghost = sum(jnp.sum(jnp.abs(v.at[1:-1, 1:-1].set(0)) ** 2) for v in fields.values())
    return jnp.where(total > 0, jnp.sqrt(ghost / total), jnp.nan)


class InteriorRhs:
    """Preserve boundary refill and interior RHS, then zero the RHS ghost rows."""

    def __init__(self, base):
        self.base = base

    def __getattr__(self, name):
        return getattr(self.base, name)

    def rhs(self, state, t):
        return {
            k: jnp.zeros_like(v).at[1:-1, 1:-1].set(v[1:-1, 1:-1])
            for k, v in self.base.rhs(state, t).items()
        }


class GhostTracer(a.Tracer):
    def __init__(self):
        # Extend the Stage A trace after its preconditioned RHS is built.
        def extend(function, replacements=(), **bindings):
            all_edits = []
            for old, new in replacements:
                if function is nk.newton_krylov_solve and 'tap("newton"' in new:
                    anchor = '        tap("newton"'
                    assert new.count(anchor) == 1
                    new = new.replace(
                        anchor,
                        '''        share_after = lax.cond(
            exhausted | stagnated,
            lambda: ghost_share(residual_fn(unravel(x_final_flat))),
            lambda: jnp.asarray(jnp.nan, r_final.dtype),
        )
        tap("ghost", ghost_share(unravel(left)), share_after)
''' + anchor,
                    )
                    bindings |= {"ghost_share": ghost_share}
                all_edits.append((old, new))
            return obs.clone(function, all_edits, **bindings)

        scope = SimpleNamespace(
            clone=extend,
            newton_with_work=obs.newton_with_work,
            step_with_work=obs.step_with_work,
        )
        self.ghost_rows = []
        a.with_globals(a.Tracer.__init__, obs=scope)(self)

    def tap(self, event, *args):
        if event == "ghost":
            def append(rhs, final):
                self.ghost_rows[-1].append((obs.number(rhs), obs.number(final)))

            jax.debug.callback(append, *args, ordered=True)
            return
        if event == "begin":
            def begin(*values):
                self.events.append((event, [obs.number(x) for x in values]))
                self.ghost_rows.append([])

            jax.debug.callback(begin, *args, ordered=True)
            return
        super().tap(event, *args)

    def replay(self, problem, system, sample, params):
        self.ghost_rows.clear()
        pair, records = super().replay(problem, system, sample, params)
        if sample["record"]["stage"] == "bdf2_startup":
            self.ghost_rows.reverse()
        for diagnostics, iterations in zip(self.ghost_rows, records, strict=True):
            for (rhs, final), row in zip(diagnostics, iterations, strict=True):
                row.update(ghost_share_left_rhs=rhs, ghost_share_final_residual=final)
        return pair, records


def alternatives(n, atol):
    base = a.arms(n, atol)
    return {name: base["A" + name[-1]] for name in ARMS}


def explicit_interior_error(candidate, auxiliary, pid):
    primary = interior(candidate)
    other = interior(auxiliary)
    scaled_sq = [
        jnp.sum(((primary[k] - other[k]) / (pid.atol + pid.rtol * jnp.abs(primary[k]))) ** 2)
        for k in primary
    ]
    return obs.number(jnp.sqrt(sum(scaled_sq) / sum(arr.size for arr in primary.values())))


def difference(lhs, rhs):
    x = np.concatenate([np.asarray(v).ravel() for _, v in sorted(interior(lhs).items())])
    y = np.concatenate([np.asarray(v).ravel() for _, v in sorted(interior(rhs).items())])
    absolute = float(np.linalg.norm(x - y))
    return {"abs_l2": absolute, "relative_l2": absolute / float(np.linalg.norm(y))}


def fixtures(history):
    stage_a = summary.load(DIR / "stage_a.json")
    assert stage_a["seed"] == a.SEED and stage_a["source_run"] == a.SOURCE_RUN
    for case, folder, cohorts in a.select(history, 10, 5):
        if stage_a["selected"][case] != cohorts:
            raise ValueError(f"saved sample differs for {case}")
        lookup = {i: k for k, ids in cohorts.items() for i in ids}
        rows = list(worker.unpack(folder, lookup))
        assert {row["record"]["id"] for row in rows} == set(lookup)
        yield case, lookup, rows


def replay_all(history):
    tracer = GhostTracer()
    records, iterations, equivalence = [], [], []
    for case, lookup, samples in fixtures(history):
        problem, _, pid = worker.setup(plan.configs()[case])
        decoupled = copy.copy(problem)
        decoupled.model = InteriorRhs(problem.model)
        for sample in samples:
            attempt = sample["record"]["id"]
            identity = {"case": case, "attempt": attempt, "cohort": lookup[attempt]}
            saved = {}
            n = sum(v.size for v in sample["start"].values())
            for arm, params in alternatives(n, pid.atol).items():
                p = decoupled if arm.startswith("G") else problem
                pair, traces = tracer.replay(p, "schnakenberg", sample, params)
                row = a.describe_pair(p, pid, pair)
                independent = explicit_interior_error(pair[0][0], pair[1][0], pid)
                records.append(identity | {"arm": arm, "interior_error_ratio": independent} | row)
                saved[arm] = (pair, row)
                for solve, corrections in zip(SOLVES, traces, strict=True):
                    iterations.extend(
                        identity | {"arm": arm, "solve": solve} | dict(c)
                        for c in corrections
                    )
            if identity["cohort"] == "R_A":
                xx, x = saved["G0"]
                yy, y = saved["A0"]
                if x["finite"] and y["finite"]:
                    for solve, (x_f, x_s, _), (y_f, y_s, _) in zip(SOLVES, xx, yy, strict=True):
                        if bool(x_s.converged and y_s.converged):
                            d = difference(x_f, y_f)
                            equivalence.append(
                                identity | {"solve": solve, "tol": nk.NKParams().newton_tol}
                                | d | {"within_newton_tolerance": d["abs_l2"] <= nk.NKParams().newton_tol}
                            )
        jax.clear_caches()
    assert len(records) == 60 * len(ARMS)
    return {"attempts": records, "corrections": iterations, "equivalence": equivalence}


def history_variant():
    return obs.clone(
        bucketed_cycle,
        [
            ("_, _, _, g, k = state", "_, _, _, g, k, _ = state"),
            ("V, H, Q, g, k = state", "V, H, Q, g, k, history = state"),
            (
                "return V, H.at[:, k].set(h), Q, g, k + 1",
                "return V, H.at[:, k].set(h), Q, g, k + 1, history.at[k + 1].set(jnp.abs(g[k + 1]))",
            ),
            ("V, H, _, g, k = lax.while_loop", "V, H, _, g, k, history = lax.while_loop"),
            (
                "Q0, g0, jnp.array(0, dtype=jnp.int32)))",
                "Q0, g0, jnp.array(0, dtype=jnp.int32), jnp.zeros((m + 1,), g0.dtype).at[0].set(beta)))",
            ),
            ("return x0 + y @ V[:m], k", "return x0 + y @ V[:m], k, history"),
        ],
    )


def native_check(history):
    rows = []
    ncycles = {"A0": 20, "A1": 50}
    original, variant = b.history_cycle(), history_variant()
    for case, lookup, samples in fixtures(history):
        problem, _, _ = worker.setup(plan.configs()[case])

        @functools.lru_cache(maxsize=6)
        def compare(stage, restart):
            @jax.jit
            def check(start, previous, t, h, h_prev):
                sample = {
                    "start": start, "previous": previous,
                    "record": {"stage": stage, "t": t, "h": h, "h_prev": h_prev},
                }
                eval_f, product, inverse, x, _, _ = probes.linear_system(problem, sample)
                rhs = inverse(-eval_f(x))
                tol = nk.NKParams().krylov_tol * jnp.linalg.norm(rhs)

                def action(v):
                    return inverse(product(x, v))

                def one(cycle):
                    step, count, residuals = cycle(action, rhs, jnp.zeros_like(rhs), restart, tol)
                    return step, count, residuals

                # Compare the native returns, not the diagnostic history clones.
                # The clones are used only to expose the stopping residuals.
                c, i = nk._gmres_cycle(action, rhs, jnp.zeros_like(rhs), restart, tol)
                v, j = bucketed_cycle(action, rhs, jnp.zeros_like(rhs), restart, tol)
                _, trace_i, rc = one(original)
                _, trace_j, rv = one(variant)
                norm = jnp.linalg.norm(c)
                difference_norm = jnp.linalg.norm(c - v)
                relative = jnp.where(norm > 0, difference_norm / norm, difference_norm)
                return i, j, relative, tol, rc, rv, trace_i, trace_j

            return check

        for sample in samples:
            record = sample["record"]
            identifier = record["id"]
            if lookup[identifier] != "R_S":
                continue
            start = sample["start"]
            previous = start if sample["previous"] is None else sample["previous"]
            for arm, m in ncycles.items():
                core, candidate, relative, tol, rc, rv, trace_i, trace_j = jax.block_until_ready(
                    compare(record["stage"], m)(
                        start, previous, record["t"], record["h"], record["h_prev"]
                    )
                )
                core, candidate = int(core), int(candidate)
                trace_i, trace_j = int(trace_i), int(trace_j)
                assert (core, candidate) == (trace_i, trace_j), "a residual trace changed the stop"
                core_stop, bucket_stop = float(rc[core]), float(rv[candidate])
                border = None
                if core != candidate:
                    common = min(core, candidate)
                    border = [float(rc[common]), float(rv[common])]
                rows.append({
                    "case": case, "attempt": identifier, "cycle_size": m, "arm": arm,
                    "core_iterations": core, "variant_iterations": candidate,
                    "relative_solution_difference": obs.number(relative),
                    "tol_abs": float(tol),
                    "core_projected_residual_at_stop": core_stop,
                    "variant_projected_residual_at_stop": bucket_stop,
                    "residuals_at_earlier_stop": border,
                })
        compare.cache_clear()
        jax.clear_caches()
    assert len(rows) == 80
    return rows


def probe_session(history, n):
    """Reuse M's two saved systems and recorded absolute tolerances."""
    M = summary.load(DIR / "pc_m3_stage_b.json")["M"][str(n)]
    case = M["case"]
    folder = history / str(a.SOURCE_RUN) / f"pc-m2-trajectory-{case}"
    summary.verify(folder)
    meta = summary.load(folder / "trajectory.json")
    assert meta["id"] == case and meta["source"] == plan.code()
    assert min(meta["reservoirs"]["R_A"]) == M["attempt"]
    (sample,) = worker.unpack(folder, [M["attempt"]])
    problem, _, _ = worker.setup(plan.configs()[case])
    eval_f, product, inverse, x, _, _ = probes.linear_system(problem, sample)
    rhs = inverse(-eval_f(x))
    zero = jnp.zeros_like(rhs)

    def action(v):
        return inverse(product(x, v))

    rows = []
    traces = {"core": b.history_cycle(), "bucketed": history_variant()}
    cycles = {"core": nk._gmres_cycle, "bucketed": bucketed_cycle}
    for source in M["records"]:
        m, k, tol = (source[x] for x in ("m", "k", "tolerance"))
        row = {"N": n, "m": m, "k": k, "tol_abs": tol, "case": case, "attempt": M["attempt"]}
        if source["status"] != "complete":
            rows.append(row | {"status": "M baseline not assessable"})
            continue
        times = {key: [] for key in cycles}
        cells = {}
        for label, fn in traces.items():
            f = jax.jit(lambda rhs, zero, tol: fn(action, rhs, zero, m, tol))
            _, count, history_vals = jax.block_until_ready(f(rhs, zero, tol))
            cells[label] = {"iterations": int(count), "absolute_residual": float(history_vals[int(count)])}
        if any(cell["iterations"] != k or cell["absolute_residual"] > tol for cell in cells.values()):
            rows.append(row | {"cells": cells, "status": "fixed-k comparison not assessable"})
            continue

        def compiled(fn):
            return jax.jit(lambda rhs, zero, tol: fn(action, rhs, zero, m, tol))

        executables = {key: compiled(fn) for key, fn in cycles.items()}
        for fn in executables.values():
            _, count = jax.block_until_ready(fn(rhs, zero, tol))
            assert int(count) == k
        for rep in range(50):
            order = ("core", "bucketed") if rep % 2 == 0 else ("bucketed", "core")
            for key in order:
                start = perf_counter()
                _, count = jax.block_until_ready(executables[key](rhs, zero, tol))
                times[key].append(perf_counter() - start)
                assert int(count) == k
        for key, values in times.items():
            cells[key] |= {
                "seconds": values, "median": median(values),
                "iqr": float(np.diff(np.quantile(values, [0.25, 0.75]))[0]),
            }
        rows.append(row | {"status": "complete", "cells": cells})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("replay", "fixture", "micro"))
    parser.add_argument("history", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    obs.check_core()
    if args.stage == "replay":
        data = replay_all(args.history)
    elif args.stage == "fixture":
        data = native_check(args.history)
    else:
        data = probe_session(args.history, 64)
        jax.clear_caches()
        data += probe_session(args.history, 128)
    b.dump(args.output, data)


if __name__ == "__main__":
    main()
