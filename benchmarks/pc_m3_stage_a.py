"""Descriptive Schnakenberg Newton–Krylov replays of frozen PC-M2 attempts."""

from __future__ import annotations

import argparse
import csv
import gc
import inspect
import json
import math
import random
from functools import lru_cache
from pathlib import Path
from statistics import median
from time import perf_counter
from types import FunctionType, SimpleNamespace

import jax
import numpy as np
from jax.flatten_util import ravel_pytree

from benchmarks import pc_m2_observer as obs
from benchmarks import pc_m2_plan as plan
from benchmarks import pc_m2_probes
from benchmarks import pc_m2_replay as pc2
from benchmarks import pc_m2_summary as summary
from benchmarks import pc_m2_worker as worker
from moljax.core import newton_krylov as nk
from moljax.core import stepping as st
from moljax.core.preconditioners import PrecondContext

SEED = 20261210
SOURCE_RUN = 47703751061
CASES = (
    "schnakenberg_64_periodic_cn_0.0001_D1",
    "schnakenberg_64_periodic_cn_1e-06_D1",
    "schnakenberg_64_periodic_bdf2_0.0001_D1",
    "schnakenberg_64_periodic_bdf2_1e-06_D1",
)


def with_globals(fn, **names):
    fn = inspect.unwrap(fn)
    copy = FunctionType(
        fn.__code__, fn.__globals__ | names, fn.__name__, fn.__defaults__, fn.__closure__
    )
    copy.__kwdefaults__ = fn.__kwdefaults__
    return copy


def traced_gmres(tap):
    """Reuse the pinned arithmetic and add only restart-boundary observations."""
    return obs.clone(
        nk._gmres_solve,
        [
            (
                "    tol_abs = tol * jnp.linalg.norm(rhs)",
                "    rhs_norm = jnp.linalg.norm(rhs)\n    tol_abs = tol * rhs_norm",
            ),
            (
                "        return x, r, jnp.linalg.norm(r), iters + k, cycle + 1",
                "        norm = jnp.linalg.norm(r)\n"
                '        tap("cycle", cycle + 1, k, norm / rhs_norm)\n'
                "        return x, r, norm, iters + k, cycle + 1",
            ),
            ("x, _, _, iters, _ = lax.while_loop", "x, _, res, iters, cycles = lax.while_loop"),
            (
                "return x, iters",
                """products = iters + 1 + cycles
    applies = products + 1 if M is not None else jnp.zeros_like(products)
    return x, iters, products, applies, cycles, (cycles == maxiter) & (res > tol_abs)""",
            ),
        ],
        tap=tap,
    )


class Tracer:
    """Observe the PC-M2 counter implementation without changing solver decisions."""

    def __init__(self):
        self.events = []
        gmres = traced_gmres(self.tap)

        def extend(function, replacements, **bindings):
            assert function is nk.newton_krylov_solve
            edits = [
                (
                    "    # Newton iteration state.",
                    '    tap("begin", jnp.array(0))\n    # Newton iteration state.',
                ),
                (
                    "                new_best_x_flat =",
                    '                tap("candidate", alpha_bt, r_new_norm, accept, is_better)\n'
                    "                new_best_x_flat =",
                ),
                (
                    "        return NewtonState(",
                    """        left = (
            r_flat if isinstance(preconditioner, IdentityPreconditioner)
            else precond_apply_flat(r_flat)
        )
        tap("newton", state.iter_count + 1, r_norm, r_final,
            jnp.linalg.norm(r_flat + matvec_at_x(dx_flat)) / r_norm,
            nk_params.krylov_tol * jnp.linalg.norm(left), exhausted, lin_iters, stagnated)
        return NewtonState(""",
                ),
            ]
            return obs.clone(
                function,
                [*edits, *replacements],
                **(bindings | {"_gmres_solve": gmres, "tap": self.tap}),
            )

        solver = with_globals(obs.newton_with_work, clone=extend)()
        self.make_pair = lru_cache(maxsize=8)(
            with_globals(
                pc2._replayer,
                obs=SimpleNamespace(
                    step_with_work=obs.step_with_work, newton_with_work=lambda: solver
                ),
            )
        )
        self.run = with_globals(pc2.replay, _replayer=self.make_pair)

    def tap(self, event, *args):
        def remember(*values):
            self.events.append((event, [obs.number(x) for x in values]))

        jax.debug.callback(remember, *args, ordered=True)

    def replay(self, problem, system, sample, params):
        self.events.clear()
        pair = self.run(problem, system, sample, params)
        jax.effects_barrier()
        solves = []
        for event, values in self.events:
            if event == "begin":
                solves.append([])
                cycles, candidates = [], []
            elif event == "cycle":
                i, its, left_relative = values
                cycles.append(
                    {"cycle": i, "iterations": its, "left_relative_residual": left_relative}
                )
            elif event == "candidate":
                damping, residual, accepted, better = values
                candidates.append(
                    {
                        "lambda": damping,
                        "residual": residual,
                        "accepted": bool(accepted),
                        "improved_best": bool(better),
                    }
                )
            else:
                i, before, after, true_relative, target, exhausted, krylov, stagnated = values
                accepted = next((r["lambda"] for r in candidates if r["accepted"]), None)
                applied = accepted or next(
                    (r["lambda"] for r in reversed(candidates) if r["improved_best"]), 0
                )
                solves[-1].append(
                    {
                        "iteration": i,
                        "residual_before": before,
                        "residual_after": after,
                        "true_relative_residual": true_relative,
                        "absolute_left_target": target,
                        "exhausted": bool(exhausted),
                        "krylov": krylov,
                        "stagnated": bool(stagnated),
                        "cycles": cycles,
                        "line_search_candidates": candidates,
                        "accepted_lambda": accepted,
                        "applied_lambda": applied,
                    }
                )
                cycles, candidates = [], []
        assert len(solves) == 2, "expected two ordered solves"
        if sample["record"]["stage"] == "bdf2_startup":
            solves.reverse()
        for (_, stats, counts), events in zip(pair, solves, strict=True):
            assert len(events) == int(stats.newton_iters)
            assert sum(len(row["cycles"]) for row in events) == int(counts.gmres_cycles)
            assert sum(len(row["line_search_candidates"]) for row in events) == int(
                counts.line_search_trials
            )
        return pair, solves


def arms(n, atol):
    base = nk.NKParams()
    return {
        "A0": base,
        "A1": base._replace(restart=50, max_krylov_iters=50),
        "A2": base._replace(restart=50, max_krylov_iters=150),
        "A3": base._replace(krylov_tol=1e-3),
        "A4": base._replace(max_newton_iters=20),
        "A5": base._replace(newton_tol=0.1 * atol * math.sqrt(n)),
        "A6": base,
    }


def describe_pair(problem, pid, pair):
    a, sa, _ = pair[0]
    b, sb, _ = pair[1]
    error = st.scaled_error_norm(st.tree_sub(a, b), a, problem.grid, pid.atol, pid.rtol)
    converged = bool(sa.converged and sb.converged)
    finite = bool(st.is_finite(a) and st.is_finite(b))
    return {
        "converged": converged,
        "finite": finite,
        "rescued": converged and finite and bool(error <= 1),
        "error_ratio": obs.number(error),
        **{
            solve: {
                name: obs.number(value)
                for record in (stats, counts)
                for name, value in record._asdict().items()
            }
            for solve, (_, stats, counts) in zip(("primary", "auxiliary"), pair, strict=True)
        },
    }


def floor_norm(problem, sample, result, method):
    y, stats, _ = result
    if not bool(stats.converged):
        return None
    residual, _, alpha, beta = pc2.first_system(problem, sample, method)
    fields = residual(y)
    ctx = PrecondContext(grid=problem.grid, dt=beta / alpha, params=problem.model.params)
    physical = np.linalg.norm(np.asarray(ravel_pytree(fields)[0]))
    left = np.linalg.norm(
        np.asarray(ravel_pytree(problem.preconditioner.apply(fields, ctx))[0] / alpha)
    )
    return {"physical": obs.number(physical), "left_preconditioned": obs.number(left)}


def select(history, s_count, a_count):
    rng = random.Random(SEED)
    for tag in CASES:
        folder = history / str(SOURCE_RUN) / f"pc-m2-trajectory-{tag}"
        summary.verify(folder)
        meta = summary.load(folder / "trajectory.json")
        assert meta["id"] == tag and meta["source"] == plan.code()
        cohorts = {
            k: sorted(rng.sample(meta["reservoirs"][k], size))
            for k, size in (("R_S", s_count), ("R_A", a_count))
        }
        yield tag, folder, cohorts


def replays(history, out, s_count, a_count, estimate):
    started = perf_counter()
    tracer = Tracer()
    records, newton, selected = [], [], {}
    for tag, folder, cohorts in select(history, s_count, a_count):
        selected[tag] = cohorts
        problem, _, pid = worker.setup(plan.configs()[tag])
        cohort = {i: k for k, ids in cohorts.items() for i in ids}
        rows = list(worker.unpack(folder, cohort))
        n = sum(value.size for value in rows[0]["start"].values())
        for s in rows:
            attempt = s["record"]["id"]
            identity = {"trajectory": tag, "attempt": attempt, "cohort": cohort[attempt]}
            traces = {}
            for arm, params in arms(n, pid.atol).items():
                begin = perf_counter()
                if arm in ("A0", "A1", "A2", "A3"):
                    pair, traces[arm] = tracer.replay(problem, "schnakenberg", s, params)
                else:
                    pair = pc2.replay(problem, "schnakenberg", s, params, oracle=arm == "A6")
                row = describe_pair(problem, pid, pair)
                if arm == "A6":
                    row["residual_floor"] = {
                        k: floor_norm(problem, s, solve, "be" if k == "auxiliary" else None)
                        for k, solve in zip(("primary", "auxiliary"), pair, strict=True)
                    }
                records.append(
                    identity
                    | {
                        "arm": arm,
                        "seconds": perf_counter() - begin,
                        "settings": params._asdict(),
                        **row,
                    }
                )
            for arm, solves in traces.items():
                for kind, iterations in zip(("primary", "auxiliary"), solves, strict=True):
                    for row in iterations:
                        floor = records[-1]["residual_floor"][kind]
                        target = row["absolute_left_target"]
                        measured_floor = floor["left_preconditioned"] if floor else None
                        ratio = (
                            measured_floor / target
                            if arm == "A0"
                            and row["exhausted"]
                            and isinstance(measured_floor, (int, float))
                            and isinstance(target, (int, float))
                            and target > 0
                            else None
                        )
                        newton.append(
                            identity
                            | {"arm": arm, "solve": kind, **row, "floor_over_left_target": ratio}
                        )
            print(tag, attempt, "complete", flush=True)
        tracer.make_pair.cache_clear()
        pc2._replayer.cache_clear()
        jax.clear_caches()
        gc.collect()
    rng = random.Random(SEED + 1)
    probe_plan = [
        {"trajectory": tag, "attempt": attempt}
        for tag, cohorts in selected.items()
        for attempt in rng.sample(cohorts["R_S"], min(5, len(cohorts["R_S"])))
    ]
    data = {
        "seed": SEED,
        "source_run": SOURCE_RUN,
        "host": "laptop CPU (AMD Ryzen 7 5800H)",
        "selected": selected,
        "budget_estimate_minutes": estimate,
        "replay_elapsed_seconds": perf_counter() - started,
        "probe_plan": probe_plan,
        "exploratory_seed": SEED + 1,
        "attempts": records,
        "newton": newton,
    }
    write_json(out / "stage_a.json", data)


def no_estimator_probe():
    src = inspect.getsource(pc_m2_probes.probes)
    lo = src.index("    clock = perf_counter()\n    scale,")
    hi = src.index("    @jax.jit\n    def target", lo)
    return obs.clone(pc_m2_probes.probes, [(src[lo:hi], '    pseudo = {"verdict": "not_run"}\n\n')])


def probe_path(out, trajectory, attempt):
    return out / "probe-parts" / f"{trajectory}-{attempt}.json"


def exploratory(history, out, trajectory, attempt):
    """One system per process, so compiled FoV and GMRES buffers do not accumulate."""
    started = perf_counter()
    data = summary.load(out / "stage_a.json")
    key = {"trajectory": trajectory, "attempt": attempt}
    if key not in data["probe_plan"]:
        raise ValueError(f"not a frozen exploratory system: {key}")
    path = probe_path(out, trajectory, attempt)
    if path.exists():
        raise ValueError(f"duplicate exploratory system: {key}")
    folder = history / str(SOURCE_RUN) / f"pc-m2-trajectory-{trajectory}"
    summary.verify(folder)
    problem, _, _ = worker.setup(plan.configs()[trajectory])
    (sample,) = worker.unpack(folder, [attempt])
    row = no_estimator_probe()(problem, "schnakenberg", sample, None)
    write_json(path, key | row | {"elapsed_seconds": perf_counter() - started})
    print(trajectory, attempt, "exploratory probe complete", flush=True)


def finish(out, elapsed):
    data = summary.load(out / "stage_a.json")
    rows, missing = [], []
    for key in data["probe_plan"]:
        path = probe_path(out, **key)
        if path.is_file():
            rows.append(summary.load(path))
        else:
            missing.append(key)
    data.update(
        exploratory=rows,
        missing_exploratory=missing,
        probe_elapsed_seconds=sum(row["elapsed_seconds"] for row in rows),
        wall_elapsed_seconds=elapsed,
    )
    write_json(out / "stage_a.json", data)
    render(data, out)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(
            {k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()}
            for row in rows
        )


def render(data, out):
    write_csv(out / "stage_a_attempts.csv", data["attempts"])
    write_csv(out / "stage_a_newton.csv", data["newton"])
    text = [
        "# PC-M3 Stage A",
        "",
        "Descriptive replays of saved attempts on the laptop CPU (AMD Ryzen 7 5800H). "
        "Counts are not cost estimates. The default has nominal budget 50 but permits "
        "three 20-step cycles. A1 permits only a single 50-step cycle.",
        "",
        "| Arm | Rescued R_S | Passed R_A replay | Median Newton total | Median Krylov total |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for arm in arms(1, 1):
        rows = [r for r in data["attempts"] if r["arm"] == arm]
        counts = [
            f"{sum(r['rescued'] for r in rows if r['cohort'] == k)} / {sum(r['cohort'] == k for r in rows)}"
            for k in ("R_S", "R_A")
        ]
        medians = [
            median(sum(r[s][field] for s in ("primary", "auxiliary")) for r in rows)
            for field in ("newton_iters", "lin_iters")
        ]
        text.append(f"| {arm} | {' | '.join(counts)} | {medians[0]:g} | {medians[1]:g} |")
    text += [
        "",
        "Source: `stage_a.json`, `/attempts`.",
        "",
        "## Restart and floor diagnostics",
        "",
        "| Arm | Exhausted corrections | Median first-to-last cycle residual ratio |",
        "| --- | ---: | ---: |",
    ]
    for arm in ("A0", "A1", "A2", "A3"):
        rows = [r for r in data["newton"] if r["arm"] == arm]
        ratios = []
        for row in rows:
            if len(row["cycles"]) > 1:
                before = row["cycles"][0]["left_relative_residual"]
                after = row["cycles"][-1]["left_relative_residual"]
                if (
                    isinstance(before, (int, float))
                    and before > 0
                    and isinstance(after, (int, float))
                ):
                    ratios.append(after / before)
        ratio = f"{median(ratios):.4g}" if ratios else "—"
        text.append(f"| {arm} | {sum(r['exhausted'] for r in rows)} / {len(rows)} | {ratio} |")
    floors = [
        r["floor_over_left_target"]
        for r in data["newton"]
        if r["floor_over_left_target"] is not None
    ]
    text += ["", "Source: `stage_a.json`, `/newton`.", ""]
    exhausted_a0 = [r for r in data["newton"] if r["arm"] == "A0" and r["exhausted"]]
    exits = [r["cycles"][-1]["left_relative_residual"] for r in exhausted_a0 if r["cycles"]]
    exits = [value for value in exits if isinstance(value, (int, float))]
    if exits:
        text += [
            f"Among {len(exits)} exhausted default corrections with a finite cycle residual, "
            f"the median final left-relative residual was {median(exits):.4g} "
            f"against the default target {arms(1, 1)['A0'].krylov_tol:g}.",
            "",
            "Source: `stage_a.json`, `/newton` and `/attempts/*/settings/krylov_tol`.",
            "",
        ]
    if floors:
        text += [
            f"On {len(floors)} exhausted A0 corrections with an A6 floor, the mapped "
            f"floor/target ratio had median {median(floors):.4g}, maximum {max(floors):.4g}, "
            f"and was at least one on {sum(x >= 1 for x in floors)} corrections.",
            "The nonlinear residual at the LU solution was mapped by the same left preconditioner. "
            "It is a scale comparison, not a proof of the attainable linear GMRES floor.",
            "",
            "Source: `stage_a.json`, `/attempts/*/residual_floor` and "
            "`/newton/*/{absolute_left_target,floor_over_left_target}`.",
            "",
        ]
    text += [
        "## Exploratory probes",
        "",
        "No rank-correlation verdict.",
        "",
        "| Trajectory | Attempt | δ̂ k | FoV k | FoV abstains | Origin enclosed | Target | Target status |",
        "| --- | ---: | ---: | ---: | --- | --- | ---: | --- |",
    ]
    for r in data["exploratory"]:
        cols = [
            r["trajectory"],
            r["attempt"],
            r["delta_fft"]["k"],
            r["fov"]["k"],
            r["fov"]["k"] is None,
            r["fov"]["origin_enclosed"],
            r["target"]["iterations"],
            r["target"]["status"],
        ]
        text.append(
            "| " + " | ".join("—" if value is None else str(value) for value in cols) + " |"
        )
    text += [
        "",
        "Source: `stage_a.json`, `/exploratory`.",
        "",
        "## Scope and elapsed time",
        "",
        f"The sample was drawn with seed {data['seed']} from PC-M2 run {data['source_run']}. "
        f"Replay and completed probe stages used {data['replay_elapsed_seconds']:.1f} and "
        f"{data['probe_elapsed_seconds']:.1f} wall seconds. Total wall time through the last probe "
        f"was {data['wall_elapsed_seconds']} s, including scope admission and the smoke tests. "
        f"The pre-run estimate was {data['budget_estimate_minutes']:g} minutes. "
        "Times are descriptive, not speed comparisons between arms. "
        f"{len(data['missing_exploratory'])} exploratory systems are missing.",
        "",
        "Source: `stage_a.json`, `/seed`, `/source_run`, `/selected`, `/budget_estimate_minutes`, "
        "`/replay_elapsed_seconds`, `/probe_elapsed_seconds`, `/wall_elapsed_seconds` and "
        "`/missing_exploratory`.",
        "",
    ]
    (out / "STAGE_A_NOTE.md").write_text("\n".join(text))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("replay", "probe", "render"))
    parser.add_argument("history", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rejected", default=10, type=int)
    parser.add_argument("--accepted", default=5, type=int)
    parser.add_argument("--estimate-minutes", type=float)
    parser.add_argument("--trajectory", choices=CASES)
    parser.add_argument("--attempt", type=int)
    parser.add_argument("--elapsed", type=int)
    args = parser.parse_args()
    if args.stage == "replay":
        if args.estimate_minutes is None:
            parser.error("replay requires --estimate-minutes")
        replays(args.history, args.output, args.rejected, args.accepted, args.estimate_minutes)
    elif args.stage == "probe":
        if args.attempt is None or args.trajectory is None:
            parser.error("probe requires --trajectory and --attempt")
        exploratory(args.history, args.output, args.trajectory, args.attempt)
    else:
        if args.elapsed is None:
            parser.error("render requires --elapsed")
        finish(args.output, args.elapsed)


if __name__ == "__main__":
    main()
