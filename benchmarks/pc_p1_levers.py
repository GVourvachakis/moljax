"""Registered PC-P1 lever screen on the frozen PC-P0 Newton systems."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import signal
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter, time

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from scipy.linalg import eig, solve_triangular
from scipy.stats import rankdata

from benchmarks import gmres_basis_growth_gpu as gpu
from benchmarks import pc_p0_krylov_flags as p0
from moljax.core import stepping as st

RESULT_ROOT = Path(__file__).parent / "results"
PROTOCOL = RESULT_ROOT / "pc_p1/PC_P1_LEVER_SCREEN_PROTOCOL_v1.md"
PROTOCOL_SHA = "9e0cbe62763398784f3d10a10c001494d2e0998e990014dd6f981a7eec4cb719"
SUPERSEDED_PROTOCOL_SHA = "8253fc2550b9614dac8ff88ce56bafb58f43cac5f363a89da4583c7001766ef1"
ATTRIBUTION = RESULT_ROOT / "pc_p0/attribution/attribution.json"
ATTRIBUTION_RITZ = ATTRIBUTION.with_name("attribution_ritz.npz")
PRECONDS = ("P0", "PR1", "PR2")
REGISTERED_BUDGET = 50
CORE_SETTINGS = {"S20": (20, REGISTERED_BUDGET), "S50": (50, REGISTERED_BUDGET), "SU": (400, 400)}
TOL = 1e-6
DR0_FACTOR = 10_000
DRC_FACTOR = 1_000
DR0_DECISIONS = ("iterations", "arnoldi_products", "residual_products",
                 "cycles", "converged", "budget_exhausted")


def reaction_inverse(problem, state, step):
    """Apply the exact pointwise reaction inverse on the padded interior."""
    gamma = problem.model.params["gamma"]
    u, v = (np.asarray(state[name])[1:-1, 1:-1] for name in ("u", "v"))
    matrices = np.eye(2) - step * p0.reaction_jacobian(u, v, gamma)
    inverses = jnp.asarray(np.linalg.inv(matrices))
    _, unravel = ravel_pytree(state)

    def apply(flat):
        fields = unravel(flat)
        interior = jnp.stack((fields["u"][1:-1, 1:-1], fields["v"][1:-1, 1:-1]), axis=-1)
        result = jnp.einsum("...ij,...j->...i", inverses, interior)
        return ravel_pytree({
            name: fields[name].at[1:-1, 1:-1].set(result[..., i])
            for i, name in enumerate(("u", "v"))
        })[0]

    return apply


def preconditioners(problem, state, step, diffusion):
    react = reaction_inverse(problem, state, step)

    def pr1(v):
        return react(diffusion(v))

    def pr2(v):
        return diffusion(react(v))

    return {"P0": diffusion, "PR1": pr1, "PR2": pr2}


def cgs2(w, rows):
    """Two passes of classical Gram–Schmidt against row-stored vectors."""
    coefficients = rows.conj() @ w
    w = w - coefficients @ rows
    correction = rows.conj() @ w
    return coefficients + correction, w - correction @ rows


def harmonic_vectors(h, retain, real):
    """Pick smallest-modulus finite harmonic Ritz vectors from the pencil."""
    square = h[:-1]
    values, vectors = eig(h.conj().T @ h, square.conj().T)
    selected = []
    eps = 64 * np.finfo(h.real.dtype).eps
    for i in np.argsort(abs(values), kind="stable"):
        value, vector = values[i], vectors[:, i]
        if not np.isfinite(value):
            continue
        if not real:
            candidates = (vector,)
        elif value.imag == 0:
            candidates = (vector.real,)
        elif value.imag > 0 and len(selected) + 2 <= retain:
            candidates = vector.real, vector.imag
        else:
            continue
        orthogonal = []
        for candidate in candidates:
            if selected or orthogonal:
                _, candidate = cgs2(candidate, np.asarray(selected + orthogonal))
            magnitude = np.linalg.norm(candidate)
            if magnitude > eps:
                orthogonal.append(candidate / magnitude)
        if len(orthogonal) == len(candidates):
            selected.extend(orthogonal)
        if len(selected) == retain:
            break
    return np.asarray(selected).reshape(-1, h.shape[1])


def restarted_basis(residual, retained, m):
    """Reuse the previous Arnoldi relation for the harmonic Ritz columns."""
    vectors = np.zeros((m + 1, residual.size), dtype=residual.dtype)
    raw = np.zeros((m + 1, m), dtype=residual.dtype)
    g = np.zeros(m + 1, dtype=residual.dtype)
    rotated = raw.copy()
    rotations = np.eye(m + 1, dtype=residual.dtype)
    count = 0
    beta = np.linalg.norm(residual)
    if retained is not None:
        previous, h, keep = retained
        count = len(keep)
        vectors[:count] = keep @ previous[:-1]
        _, tail = cgs2(residual, vectors[:count])
        scale = np.linalg.norm(tail)
        if scale > 64 * p0.EPS * beta:
            vectors[count] = tail / scale
            rows = vectors[:count + 1]
            images = (h @ keep.T).T @ previous
            raw[:count + 1, :count] = rows.conj() @ images.T
            q, r = np.linalg.qr(raw[:count + 1, :count], mode="complete")
            rotations[:count + 1, :count + 1] = q.conj().T
            rotated[:count + 1, :count] = r
            g[:count + 1] = q.conj().T @ (rows.conj() @ residual)
        else:
            vectors.fill(0)
            count = 0
    if not count:
        vectors[0] = residual / beta
        g[0] = beta
    return vectors, raw, g, rotated, rotations, count


def gmres_dr(action, rhs, *, m=20, retain=10, budget=50, tol=TOL):
    """Morgan GMRES-DR with CGS2 and true-residual checks at cycle boundaries.

    Only new Arnoldi products count toward DR's budget. DR0 mirrors pinned
    core's nominal restart budget, including its full last cycle, and
    records the initial zero-vector product with the true-residual checks.
    """
    if not 0 <= retain < m or budget < 1:
        raise ValueError("Require 0 <= retain < m and a positive budget")
    rhs = np.asarray(rhs)
    x = np.zeros_like(rhs)
    norm = np.linalg.norm(rhs)
    threshold = tol * norm
    residual = rhs.copy() if retain else rhs - np.asarray(action(x))
    true_norm = np.linalg.norm(residual)
    history = [true_norm]
    iterations = cycles = 0
    residual_products = int(not retain)
    cycle_budget = -(-budget // m)
    saved = None
    retained_counts = []
    consistency = []
    a_hat = x_scale = 0.0
    while true_norm > threshold:
        budget_reached = iterations >= budget if retain else cycles >= cycle_budget
        if budget_reached:
            break
        v, h, g, r, q, carried = restarted_basis(residual, saved, m)
        retained_counts.append(carried)
        end = min(m, carried + budget - iterations) if retain else m
        used = carried
        for j in range(carried, end):
            applied = np.asarray(action(v[j]))
            a_hat = max(a_hat, float(np.linalg.norm(applied)))
            column, w = cgs2(applied, v[:j + 1])
            iterations += 1
            used = j + 1
            d = np.linalg.norm(w)
            h[:j + 1, j], h[j + 1, j] = column, d
            if d:
                v[j + 1] = w / d
            rotated = q @ h[:, j]
            a = rotated[j]
            radius = np.sqrt(np.real(a * np.conj(a)) + d * d)
            c, s = a / (radius or 1.0), d / (radius or 1.0)
            rotated[j], rotated[j + 1] = np.conj(c) * a + s * d, 0
            r[:, j] = rotated
            row, following = q[j:j + 2].copy()
            q[j], q[j + 1] = np.conj(c) * row + s * following, -s * row + c * following
            g[j], g[j + 1] = np.conj(c) * g[j], -s * g[j]
            history.append(float(abs(g[j + 1])))
            if abs(g[j + 1]) <= threshold or d == 0:
                break
        try:
            coefficients = solve_triangular(r[:used, :used], g[:used])
        except np.linalg.LinAlgError:
            c = v[:used + 1].conj() @ residual
            coefficients = np.linalg.lstsq(h[:used + 1, :used], c, rcond=None)[0]
        x = x + coefficients @ v[:used]
        residual = rhs - np.asarray(action(x))
        residual_products += 1
        cycles += 1
        true_norm = np.linalg.norm(residual)
        x_scale = max(x_scale, float(np.linalg.norm(x) / (norm or 1.0)))
        consistency.append(float(abs(true_norm - abs(g[used])) / (norm or 1.0)))
        if retain and true_norm > threshold and iterations < budget:
            raw = h[:used + 1, :used]
            vectors = harmonic_vectors(raw, min(retain, used - 1), np.isrealobj(rhs)) if used > 1 else None
            if vectors is not None and vectors.size:
                saved = v[:used + 1].copy(), raw.copy(), vectors
            else:
                saved = None
    converged = bool(np.isfinite(true_norm) and true_norm <= threshold)
    return dict(
        iterations=iterations, arnoldi_products=iterations, residual_products=residual_products,
        products=iterations + residual_products, cycles=cycles, converged=converged,
        within_budget=converged and iterations <= budget,
        budget_exhausted=bool(true_norm > threshold and (
            iterations >= budget if retain else cycles >= cycle_budget
        )),
        relative_residual=float(true_norm / norm) if norm else 0.0,
        history=(np.asarray(history) / (norm or 1.0)).tolist(), retained_counts=retained_counts,
        A_hat=a_hat, X=x_scale, consistency=consistency,
        consistency_max_ratio=float(np.max(consistency) / rounding_scale(a_hat, x_scale))
        if consistency else 0.0,
    )


def traced_s20(action, rhs, *, tol=TOL):
    """Read core's Arnoldi residual history on the same operator and RHS."""
    segment, finish = gpu.cycle_kernels(True)
    norm = jnp.linalg.norm(rhs)
    threshold = tol * norm
    zero = jnp.zeros_like(rhs)

    @jax.jit
    def advance(r, x):
        state, history = segment(action, r, 20, threshold, 20)
        answer, k = finish(x, 20, state)
        return answer, rhs - action(answer), k, history

    x = zero
    residual = rhs - action(x)
    history = [float(jnp.linalg.norm(residual))]
    cycles = 0
    while cycles < 3 and float(jnp.linalg.norm(residual)) > float(threshold):
        x, residual, k, profile = jax.device_get(advance(residual, x))
        history.extend(profile[1:int(k) + 1])
        cycles += 1
    finite = bool(jnp.all(jnp.isfinite(residual)))
    return dict(
        iterations=len(history) - 1,
        converged=finite and float(jnp.linalg.norm(residual)) <= float(threshold),
        history=(np.asarray(history) / (float(norm) or 1.0)).tolist(),
    )


def rounding_scale(a_hat, x_scale):
    return np.finfo(float).eps * (1 + a_hat * x_scale)


def dr0_criterion(core, counted, trial):
    """Compare decisions exactly and residual histories on the v1 absolute scale."""
    trace_matches = all(core[key] == counted[key] for key in ("iterations", "converged"))
    decision_equal = all(trial[key] == counted[key] for key in DR0_DECISIONS)
    a, b = np.asarray(core["history"]), np.asarray(trial["history"])
    common = min(len(a), len(b))
    difference = abs(a[:common] - b[:common])
    absolute = float(np.max(difference))
    relative = float(np.max(difference / np.maximum(abs(a[:common]), np.finfo(float).tiny)))
    ratio = absolute / rounding_scale(trial["A_hat"], trial["X"])
    comparable = trace_matches and np.isfinite(ratio) and ratio <= DR0_FACTOR
    earlier = min(counted["iterations"], trial["iterations"])
    tie = (
        comparable
        and abs(counted["iterations"] - trial["iterations"]) == 1
        and abs(a[earlier] - TOL) <= 1e-8 * TOL
    )
    return dict(
        passed=bool(comparable and decision_equal and a.shape == b.shape),
        tie=bool(tie), decision_equal=decision_equal, trace_matches=trace_matches,
        history_max_abs=absolute, history_ratio=ratio, history_max_relative=relative,
        core=core, counted_core=counted, dr0=trial,
    )


def dr0_gate(action, rhs, *, counted=None):
    if counted is None:
        counted = core_solver(action, None, "S20")(rhs)
    core = traced_s20(action, rhs)
    trial = gmres_dr(jax.jit(action), rhs, retain=0)
    return dr0_criterion(core, counted, trial)


def population(h, is_s, edges=None):
    """Bin step sizes on a log scale and rank S rejections with tie averaging."""
    h, is_s = np.asarray(h, float), np.asarray(is_s, bool)
    if len(h) != len(is_s) or not len(h) or np.any(~np.isfinite(h)) or np.any(h <= 0):
        raise ValueError("Expected matched positive steps and rejection flags")
    if edges is None:
        edges = np.geomspace(h.min(), h.max(), 11)
    bins = np.clip(np.searchsorted(edges, h, side="right") - 1, 0, len(edges) - 2)
    counts, rejected = (np.bincount(bins[mask], minlength=len(edges) - 1)
                        for mask in (np.ones(len(h), bool), is_s))
    n_s = int(is_s.sum())
    n_other = len(h) - n_s
    auc = None
    if n_s and n_other:
        positions = rankdata(h, method="average")
        auc = (positions[is_s].sum() - n_s * (n_s + 1) / 2) / (n_s * n_other)
    return dict(
        attempts=len(h), S_rejections=n_s, auc=auc,
        bins=[dict(low=edges[i], high=edges[i + 1], attempts=n, S_rejections=s, rate=s / n if n else None)
              for i, (n, s) in enumerate(zip(counts, rejected, strict=True))],
    )


def step_population(history, cases):
    data = {}
    for case in cases:
        path = history / f"pc-m2-trajectory-{case}/attempts.jsonl.gz"
        with gzip.open(path, "rt", encoding="utf-8") as source:
            data[case] = [(row["h"], row["cause"] == "S") for row in map(json.loads, source)]
    pooled = [item for items in data.values() for item in items]
    edges = np.geomspace(min(h for h, _ in pooled), max(h for h, _ in pooled), 11)
    return dict(
        source_run=p0.SOURCE_RUN, stream="attempts.jsonl.gz", fields=["h", "cause"], common_edges=edges.tolist(),
        pooled=population(*zip(*pooled, strict=True), edges),
        cases={case: population(*zip(*items, strict=True), edges) for case, items in data.items()},
    )


def within_registered_budget(converged, iterations):
    return bool(converged and iterations <= REGISTERED_BUDGET)


def core_solver(product, precondition, solver):
    restart, cap = CORE_SETTINGS[solver]

    @jax.jit
    def solve(rhs):
        answer, iterations, products, _, cycles, exhausted, _, _ = gpu.core_counted()(
            product, rhs, jnp.zeros_like(rhs), TOL, cap, restart, M=precondition
        )
        left = precondition(rhs) if precondition is not None else rhs
        value = product(answer)
        result = precondition(value) if precondition is not None else value
        return jnp.linalg.norm(left - result), jnp.linalg.norm(left), iterations, products, cycles, exhausted

    def record(rhs):
        res, norm, iterations, products, cycles, exhausted = jax.device_get(solve(rhs))
        converged = bool(np.isfinite(res) and res <= TOL * norm)
        return dict(
            iterations=int(iterations), arnoldi_products=int(iterations),
            residual_products=int(products - iterations), products=int(products), cycles=int(cycles),
            converged=converged, within_budget=within_registered_budget(converged, iterations),
            budget_exhausted=bool(exhausted),
            relative_residual=float(res / norm) if norm else 0.0,
        )

    return record


def compare_baseline(context, item):
    args, x = context.args, context.x
    identity, rhs = p0.operator_identity(
        context.evaluate, context.baseline_action, context.diffusion, x, item["beta"]
    )
    row = dict(operator_identity=identity, passed=False)
    if identity["passed"]:
        ratio = identity["nu_over_beta"]
        a = p0.headroom_record(context.kernels[2](args, x), min(p0.TARGET_CAP, x.size), ratio)
        b, *_ = context.blocks.actions(context.baseline_action)
        rhs_i = context.diffusion(rhs)[context.blocks.interior]
        b = p0.headroom_record(
            p0.interior_headroom(b, rhs_i), min(p0.TARGET_CAP, rhs_i.size), ratio
        )
        row.update(A=a, B=b, expected_A=item["headroom_A"]["iterations"],
                   expected_B=item["headroom_B"]["iterations"])
        row["passed"] = a["iterations"] == row["expected_A"] and b["iterations"] == row["expected_B"]
    return row


class FrozenSystem:
    """A single Step B Newton iterate and its pinned residual and Jacobian."""

    def __init__(self, problem, sample, item, target_path):
        self.problem, self.item = problem, item
        self.args = args = p0.replay_args(problem, sample)
        stage, role, iteration = item["stage"], item["role"], item["iteration"]
        if item["predictor"]:
            if stage != "bdf2" or role != "primary" or iteration is not None:
                raise ValueError("Unexpected predictor slot in attribution record")
            self.x = ravel_pytree(st._bdf2_predictor(problem.model, args[0], args[1], args[3], args[4]))[0]
        else:
            with np.load(target_path, allow_pickle=False) as data:
                self.x = jnp.asarray(data[f"{role}_{iteration}_iterate"])
        self.evaluate, self.product, self.diffusion = p0.linear_system(problem, stage, role, args, self.x)
        self.kernels = p0.build_reconstruction(problem, stage, role)
        self.blocks = p0.Blocks.from_state(args[0])

    def baseline_action(self, v):
        return self.kernels[1](self.args, self.x, v[None])[0]

    def rhs(self):
        return -jax.jit(self.evaluate)(self.x)

    def inverses(self):
        _, unravel = ravel_pytree(self.args[0])
        return preconditioners(
            self.problem, unravel(self.x), self.item["theta"] * self.item["h"], self.diffusion
        )

    def left_action(self, name, inverse):
        if name == "P0":
            return self.baseline_action

        def apply(v):
            return inverse(self.product(v))

        return apply


def apply_cost(inverse, vector):
    fn = jax.jit(inverse)
    fn(vector).block_until_ready()
    times = []
    for _ in range(50):
        clock = perf_counter()
        fn(vector).block_until_ready()
        times.append(1000 * (perf_counter() - clock))
    return median(times)


def solve_system(context):
    """Keep Arnoldi and true-residual product counts separate."""
    rhs = context.rhs()
    out, apply_ms = [], {}
    for name, inverse in context.inverses().items():
        action = context.left_action(name, inverse)
        b, *_ = context.blocks.actions(action)
        left = inverse(rhs)
        rhs_i = left[context.blocks.interior]
        apply_ms[name] = apply_cost(inverse, rhs)
        for solver in CORE_SETTINGS:
            for operator, product, supplied_rhs, preconditioner in (
                ("A", context.product, rhs, inverse), ("B", b, rhs_i, None),
            ):
                clock = perf_counter()
                values = core_solver(product, preconditioner, solver)(supplied_rhs)
                out.append(dict(preconditioner=name, solver=solver, operator=operator,
                                seconds=perf_counter() - clock, **values))
        clock = perf_counter()
        values = gmres_dr(jax.jit(action), left)
        values.pop("history")
        out.append(dict(preconditioner=name, solver="DR", operator="A",
                        seconds=perf_counter() - clock, **values))
    return dict(solves=out, apply_ms=apply_ms)


def ritz_system(context, path, reference):
    key = context.item["ritz_key"]
    output, arrays = {}, {}
    for name, inverse in context.inverses().items():
        clock = perf_counter()
        b, *_ = context.blocks.actions(context.left_action(name, inverse))
        values, steps = p0.interior_ritz(b, context.blocks.interior.size)
        array_key = key if name == "P0" else f"{key}_{name}"
        arrays[array_key] = values
        output[name] = dict(
            key=array_key, steps=steps, min_real=float(values.real.min()), max_real=float(values.real.max()),
            negative_real=int(np.count_nonzero(values.real < 0)), seconds=perf_counter() - clock,
        )
        if name == "P0":
            output[name].update(
                step_b_equal=bool(np.array_equal(values, reference)),
                step_b_max_abs_difference=float(np.max(abs(values - reference))),
            )
    p0.save_npz(path, arrays)
    return output


def fov_system(context):
    output = {}
    for name, inverse in context.inverses().items():
        if name != "P0":
            b, *_ = context.blocks.actions(context.left_action(name, inverse))
            output[name] = p0.fov_probe(b, jnp.zeros(context.blocks.interior.size), 32)
    return output


def newton_first(item):
    return item["iteration"] == 1 or item["predictor"]


def record_id(row):
    return {key: row[key] for key in ("case", "attempt", "role", "iteration", "predictor", "cohort")}


def all_solves(systems):
    for system in systems:
        for solve in system.get("solves", ()):
            yield record_id(system) | {"sigma": system["sigma"]} | solve


def combination_summary(solves):
    grouped = {}
    for solve in solves:
        key = tuple(solve[k] for k in ("preconditioner", "solver", "operator", "cohort"))
        grouped.setdefault(key, []).append(solve)
    summary = []
    for (preconditioner, solver, operator, cohort), rows in grouped.items():
        iterations = [r["iterations"] for r in rows]
        summary.append(dict(
            preconditioner=preconditioner, solver=solver, operator=operator, cohort=cohort,
            systems=len(rows), converged=sum(r["converged"] for r in rows),
            within_budget=sum(r["within_budget"] for r in rows),
            iterations_min=min(iterations), iterations_median=median(iterations), iterations_max=max(iterations),
        ))
    return summary


def drc_gate(systems):
    maxima = {}
    failures = []
    for row in all_solves(systems):
        if row["solver"] != "DR":
            continue
        name, ratio = row["preconditioner"], row["consistency_max_ratio"]
        if ratio is not None and np.isfinite(ratio):
            maxima[name] = max(maxima.get(name, 0), ratio)
        if ratio is None or not np.isfinite(ratio) or ratio > DRC_FACTOR:
            failures.append(record_id(row) | dict(preconditioner=name, consistency_max_ratio=ratio))
    return dict(drc_failures=failures, drc_max_ratio=maxima, dr_assessable=not failures)


def decision_inputs(systems, dr_assessable):
    summary = []
    for name, solver in (("PR1", "S20"), ("PR2", "S20"), ("P0", "DR"), ("PR1", "DR"), ("PR2", "DR")):
        inputs = dict(preconditioner=name, solver=solver, S_converged_within_50=0, S_newly_rescued=0,
                      A_harm=0, A_harm_converged=0)
        if solver == "DR":
            inputs["dr_assessable"] = dr_assessable
        baseline, levers = [], []
        for system in systems:
            if "solves" not in system:
                continue
            index = {(r["preconditioner"], r["solver"], r["operator"]): r for r in system["solves"]}
            base, trial = index["P0", "S20", "A"], index[name, solver, "A"]
            if system["cohort"] == "R_S":
                inputs["S_converged_within_50"] += trial["within_budget"]
                inputs["S_newly_rescued"] += trial["within_budget"] and not base["within_budget"]
            else:
                inputs["A_harm"] += base["within_budget"] and not trial["within_budget"]
                inputs["A_harm_converged"] += base["converged"] and not trial["converged"]
                baseline.append(index["P0", "SU", "A"]["iterations"])
                levers.append(index[name, "SU", "A"]["iterations"])
        inputs.update(A_baseline_SU_median=median(baseline) if baseline else None,
                      A_lever_SU_median=median(levers) if levers else None)
        summary.append(inputs)
    return summary


def prediction_inputs(systems):
    data = {}
    for name in PRECONDS:
        points = [(np.log(row["sigma"]), solve["iterations"]) for row in systems if row["sigma"] > 100
                  for solve in row.get("solves", ()) if (solve["preconditioner"], solve["solver"],
                                                        solve["operator"]) == (name, "SU", "A")]
        scale = [r["fov"][name]["scale"] / r["sigma"] for r in systems
                 if newton_first(r) and r["sigma"] > 300 and name in r.get("fov", {})]
        if name == "P0":
            scale = [r["reference_B_scale"] / r["sigma"] for r in systems
                     if newton_first(r) and r["sigma"] > 300]
        negative = [r["ritz"][name]["negative_real"] for r in systems
                    if r["sigma"] > 300 and name in r.get("ritz", {})]
        slope = float(np.polyfit(*zip(*points, strict=True), 1)[0]) if len(points) > 1 else None
        data[name] = dict(
            P_C1_slope=slope, P_C1_systems=len(points),
            P_C2_median_scale_over_sigma=median(scale) if scale else None, P_C2_systems=len(scale),
            P_C3_negative=sum(x > 0 for x in negative), P_C3_systems=len(negative),
        )
    return data


def ghost_rows(systems):
    results = []
    for solver in ("S20", "S50"):
        for cohort in ("R_S", "R_A"):
            pairs = []
            for row in systems:
                if row["cohort"] != cohort or "solves" not in row:
                    continue
                pair = {r["operator"]: r for r in row["solves"]
                        if (r["preconditioner"], r["solver"]) == ("P0", solver)}
                pairs.append((pair["A"], pair["B"]))
            if pairs:
                differences = [a["iterations"] - b["iterations"] for a, b in pairs]
                results.append(dict(
                    solver=solver, cohort=cohort, systems=len(pairs),
                    A_within=sum(a["within_budget"] for a, _ in pairs),
                    B_within=sum(b["within_budget"] for _, b in pairs),
                    changed_iterations=sum(x != 0 for x in differences),
                    median_A_minus_B=median(differences), min_A_minus_B=min(differences),
                    max_A_minus_B=max(differences),
                ))
    return results


def result_summary(systems, gates, meta, elapsed_seconds, stopped):
    """Apply the registered budget to measurements and summarise the completed phases."""
    for system in systems:
        for row in system.get("solves", ()):
            row["within_budget"] = within_registered_budget(row["converged"], row["arnoldi_products"])
    solves = list(all_solves(systems))
    costs = dict(elapsed_seconds=elapsed_seconds, solve_seconds=sum(r["seconds"] for r in solves))
    costs["phase_seconds"] = {
        "identity_base": sum(row["seconds"] for row in gates["identity_base"]),
        "dr0": sum(row["seconds"] for name in ("dr0", "dr0_ties") for row in gates[name]),
        **{phase: sum(r.get(f"{phase}_seconds", 0) for r in systems)
           for phase in ("solve", "ritz", "fov")},
    }
    costs["apply_ms_median"] = {name: median(r["apply_ms"][name] for r in systems if "apply_ms" in r)
                                for name in PRECONDS} if solves else {}
    return p0.clean_numbers(dict(
        provenance=meta, gates=gates, systems=systems, time_cap_reached=stopped,
        combination_summary=combination_summary(solves), decision_inputs=decision_inputs(systems, gates["dr_assessable"]),
        predictions=prediction_inputs(systems), ghost_rows=ghost_rows(systems), costs=costs,
    ))


def write_outputs(args, systems, gates, population_doc, meta, start, stopped):
    """Render the completed portions of each registered phase."""
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    archive = {}
    for index, system in enumerate(systems):
        if "ritz" in system:
            with np.load(args.journal / f"ritz-{index:03}.npz", allow_pickle=False) as source:
                archive.update({name: source[name] for name in source.files})
    p0.save_npz(output / "levers_ritz.npz", archive)
    summary = result_summary(systems, gates, meta, None, stopped)
    solves = list(all_solves(summary["systems"]))
    columns = list(dict.fromkeys(key for row in solves for key in row))
    with (output / "levers_solves.csv.gz").open("wb") as fd:
        with gzip.GzipFile(filename="", fileobj=fd, mode="wb", mtime=0) as zipped:
            with io.TextIOWrapper(zipped, newline="", encoding="utf-8") as text:
                writer = csv.DictWriter(text, fieldnames=columns)
                writer.writeheader()
                for row in solves:
                    values = p0.clean_numbers(row)
                    for field in ("retained_counts", "consistency"):
                        if field in values:
                            values[field] = json.dumps(values[field], separators=(",", ":"))
                    writer.writerow(values)
    summary["costs"]["elapsed_seconds"] = time() - start
    p0.dump(output / "population_h.json", p0.clean_numbers(population_doc))
    p0.dump(output / "levers.json", summary)


def read_inputs(args):
    if p0.sha(PROTOCOL) != PROTOCOL_SHA or p0.sha(args.stage_a) != p0.STAGE_A_SHA:
        raise ValueError("Registered protocol or frozen Stage A hash differs")
    versions = {"python": "3.12.3", "jax": "0.11.2", "jaxlib": "0.11.2", "numpy": "2.5.4", "scipy": "1.18.1"}
    identity = p0.provenance()
    if identity["versions"] != versions:
        raise ValueError("PC-P1 requires the Stage A reproduction environment")
    meta = dict(
        commit=identity["commit"], script_sha256=p0.sha(Path(__file__)),
        pc_p0_script_sha256=identity["script_sha256"], helper_script_sha256=identity["helper_script_sha256"],
        protocol_sha256=PROTOCOL_SHA, superseded_protocol_sha256=SUPERSEDED_PROTOCOL_SHA,
        stage_a_sha256=p0.STAGE_A_SHA,
        attribution_sha256=p0.sha(ATTRIBUTION), source_run=p0.SOURCE_RUN, versions=versions,
        cpu_model="laptop CPU (AMD Ryzen 7 5800H)",
    )
    args.journal.mkdir(parents=True, exist_ok=True)
    stamp = args.journal / "identity.json"
    if stamp.exists() and p0.read(stamp) != meta:
        raise ValueError("Resume requires identical inputs, code and environment")
    p0.dump(stamp, meta)
    return meta, p0.read(args.stage_a), p0.read(ATTRIBUTION)["systems"]


def frozen_replays(args, stage):
    cases = stage["selected"]
    selected = {(case, attempt): cohort for case, strata in cases.items()
                for cohort, ids in strata.items() for attempt in ids}
    expected = {(r["trajectory"], r["attempt"], r["arm"]): r for r in stage["attempts"]}
    samples = {(case, sample["record"]["id"]): sample for case in cases
               for sample in p0.load_samples(args.history / f"pc-m2-trajectory-{case}",
                                             {i for c, i in selected if c == case})}
    if set(samples) != set(selected):
        raise ValueError("The frozen archive does not contain all 60 replay attempts")
    problems = {method: gpu.Problem(gpu.CONFIGS[i]) for i, method in enumerate(("cn", "bdf2"))}
    recorder = p0.Recorder()
    compiled, replays = {}, {}
    for key, cohort in selected.items():
        case, attempt = key
        path = args.journal / f"replay-{p0.key_for(*key)}.json"
        method = "bdf2" if "_bdf2_" in case else "cn"
        row = p0.read(path) if path.exists() else p0.replay_one(
            problems[method], samples[key], recorder, compiled,
            {arm: expected[case, attempt, arm] for arm in p0.ARMS}, cohort, False, path, attribution=True,
        )
        if not row["matches"]:
            raise RuntimeError(f"Frozen replay mismatch at {case} {attempt}")
        replays[key] = row | {"target": path.with_suffix(".npz")}
    return problems, samples, replays


class TimeLimit(Exception):
    """Save completed phases before returning at the laptop cap."""


def execute(args):
    p0.check_core()
    jax.config.update("jax_enable_x64", True)
    meta, stage, frozen = read_inputs(args)
    start_file = args.journal / "start.json"
    if not start_file.exists():
        p0.dump(start_file, time())
    started = p0.read(start_file)
    pop_cache = args.journal / "population.json"
    pop = p0.read(pop_cache) if pop_cache.exists() else step_population(args.history, stage["selected"])
    p0.dump(pop_cache, p0.clean_numbers(pop))
    print("Population counts ready", flush=True)
    systems = [record_id(it) | {k: it[k] for k in ("t", "h", "theta", "beta", "stage")}
               | dict(sigma=it["reaction"]["scaled_max_norm"], reference_B_scale=it["fov_B"]["scale"])
               for it in frozen]
    gates = {"identity_base": [], "dr0": [], "dr0_ties": [], "drc_failures": [],
             "dr_assessable": None}
    stopped = False

    def stop(_signum, _frame):
        raise TimeLimit

    handler = signal.signal(signal.SIGALRM, stop)
    try:
        remaining = min(args.max_seconds, 14_400) - (time() - started)
        if remaining <= 0:
            raise TimeLimit
        signal.setitimer(signal.ITIMER_REAL, remaining)
        problems, samples, replays = frozen_replays(args, stage)

        def context(i):
            item = frozen[i]
            key = item["case"], item["attempt"]
            replay = replays[key]
            if any(replay[k] != item[k] for k in ("stage", "h", "t")) or replay["theta"][item["role"]] != item["theta"]:
                raise RuntimeError(f"Step B context differs for system {i}")
            problem = problems["bdf2" if "_bdf2_" in item["case"] else "cn"]
            return FrozenSystem(problem, samples[key], item, replay["target"])

        for i, item in enumerate(frozen):
            path = args.journal / f"base-{i:03}.json"
            if path.exists():
                row = p0.read(path)
            else:
                clock = perf_counter()
                row = compare_baseline(context(i), item)
                row["seconds"] = perf_counter() - clock
                p0.dump(path, p0.clean_numbers(row))
                jax.clear_caches()
            gates["identity_base"].append(record_id(item) | row)
            if not row["passed"]:
                raise RuntimeError(f"G-identity or G-base mismatch at system {i}: {row}")
            if (i + 1) % 10 == 0 or i + 1 == len(frozen):
                print(f"G-base {i + 1}/{len(frozen)} passed", flush=True)

        # Use the first five of each core outcome in the registered system order.
        quota = Counter()
        for i, item in enumerate(frozen):
            if min(quota.get(True, 0), quota.get(False, 0)) == 5:
                break
            path = args.journal / f"dr0-{i:03}.json"
            if path.exists():
                row = p0.read(path)
            else:
                clock = perf_counter()
                ctx = context(i)
                rhs = ctx.diffusion(ctx.rhs())
                counted = core_solver(ctx.baseline_action, None, "S20")(rhs)
                if quota[counted["converged"]] == 5:
                    jax.clear_caches()
                    continue
                row = dr0_gate(ctx.baseline_action, rhs, counted=counted)
                row["seconds"] = perf_counter() - clock
                p0.dump(path, p0.clean_numbers(row))
                jax.clear_caches()
            outcome = row["counted_core"]["converged"]
            if row["tie"]:
                gates["dr0_ties"].append(record_id(item) | row)
            elif not row["passed"]:
                raise RuntimeError(f"G-DR0 mismatch at system {i}; see {path.name}")
            else:
                quota[outcome] += 1
                gates["dr0"].append(record_id(item) | row)
        if quota[True] != 5 or quota[False] != 5:
            raise RuntimeError("G-DR0 could not include five systems of each outcome")
        print("G-DR0 passed on ten systems", flush=True)

        for phase in ("solve", "ritz", "fov"):
            targets = [i for i, row in enumerate(systems)
                       if phase != "fov" or newton_first(row) and row["sigma"] > 100]
            for counter, i in enumerate(targets, 1):
                path = args.journal / f"{phase}-{i:03}.json"
                if path.exists():
                    row = p0.read(path)
                else:
                    clock = perf_counter()
                    ctx = context(i)
                    if phase == "solve":
                        row = solve_system(ctx)
                    elif phase == "ritz":
                        with np.load(ATTRIBUTION_RITZ, allow_pickle=False) as archive:
                            reference = archive[frozen[i]["ritz_key"]]
                        row = {"ritz": ritz_system(ctx, path.with_suffix(".npz"), reference)}
                    else:
                        row = {"fov": fov_system(ctx)}
                    row[f"{phase}_seconds"] = perf_counter() - clock
                    p0.dump(path, p0.clean_numbers(row))
                    jax.clear_caches()
                systems[i].update(row)
                print(f"{phase} {counter}/{len(targets)}", flush=True)
            if phase == "solve":
                gates.update(drc_gate(systems))
                print(f"G-DRc finished with {len(gates['drc_failures'])} failures", flush=True)
    except TimeLimit:
        stopped = True
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, handler)
    write_outputs(args, systems, gates, pop, meta, started, stopped)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stage-a", "history", "journal", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--max-seconds", type=float, default=14_400)
    execute(parser.parse_args())


if __name__ == "__main__":
    main()
