"""Descriptive Hessenberg diagnostics on the frozen PC-M3 Stage A attempts."""

from __future__ import annotations

import argparse
import csv
import gzip
import heapq
import inspect
import io
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from scipy.spatial import ConvexHull, QhullError

from benchmarks.gmres_basis_growth_gpu import (
    CONFIGS,
    Problem,
    check_core,
    clone,
    core_counted,
    cycle_kernels,
    dump,
    provenance,
    replace_once,
    section,
    sha,
)
from moljax.conditioning.field_of_values import numerical_range
from moljax.conditioning.linearization import LinearizedOperator
from moljax.core import newton_krylov as nk
from moljax.core import stepping as st
from moljax.core.preconditioners import PrecondContext

EPS = np.finfo(np.float64).eps
SOURCE_RUN = 47703751061
STAGE_A_SHA = "c90611337b3439334442bef9b48a3cc34fa72db242d41859f4fe4fd8a0326468"
REPLAY_FIELDS = ("newton_iters", "gmres_cycles", "lin_iters", "exhausted_corrections")
ROLES = ("primary", "auxiliary")
ARMS = {"A0": nk.NKParams(), "A1": nk.NKParams()._replace(restart=50)}
TARGET_CAP = 400
CYCLE_LOOP = "    V, H, _, g, k = lax.while_loop("
TAPPED_LOOP = CYCLE_LOOP.replace("_,", "Q,")
CYCLE_END = "    return x0 + y @ V[:m], k"
CYCLE_EDITS = (
    (CYCLE_LOOP, TAPPED_LOOP),
    (CYCLE_END, "    G = V.conj() @ V.T\n"
     "    jax.debug.callback(tap, H, Q, G, beta, k, g[k], ordered=True)\n" + CYCLE_END),
)


def recording_source(source):
    edited = source
    for anchor, replacement in CYCLE_EDITS:
        edited = replace_once(edited, anchor, replacement)
    if section(source, "    def body(state):", CYCLE_LOOP) != section(
        edited, "    def body(state):", TAPPED_LOOP
    ):
        raise ValueError("Recording cycle changed the pinned Arnoldi loop body")
    return edited


def recording_cycle(tap):
    recording_source(inspect.getsource(nk._gmres_cycle))
    return clone(nk._gmres_cycle, CYCLE_EDITS, tap=tap)


def residual_ratios(hessenberg):
    """Apply complex-safe Givens rotations to the unrotated Arnoldi columns."""
    rotated = hessenberg.copy()
    ratios = []
    for j in range(rotated.shape[1]):
        a, d = rotated[j:j + 2, j]
        radius = np.hypot(abs(a), abs(d))
        c, s = (a / radius, d / radius) if radius else (0.0, 0.0)
        first, second = rotated[j:j + 2, j:].copy()
        rotated[j, j:] = np.conj(c) * first + np.conj(s) * second
        rotated[j + 1, j:] = -s * first + c * second
        ratios.append(abs(s))
    return np.asarray(ratios)


def signed_distance(matrix, norm=None, *, budget=4000):
    """Bracket the largest minimum support with Lipschitz interval bounds."""
    if budget < 2:
        raise ValueError("At least two support evaluations are required")
    norm = float(np.linalg.norm(matrix, 2)) if norm is None else float(norm)
    real = not np.any(matrix.imag)
    period = np.pi if real else 2 * np.pi
    matrix_h = matrix.conj().T
    tau = 64 * matrix.shape[0] * EPS * norm

    def support(angle):
        rotation = np.exp(-1j * angle)
        return float(np.linalg.eigvalsh((rotation * matrix + rotation.conjugate() * matrix_h) / 2)[0])

    def interval(a, b, fa, fb):
        return (-(fa + fb + norm * (b - a)) / 2, a, b, fa, fb)

    count = min(64, budget - int(real))
    angles = np.linspace(0, period, count + 1)
    values = [support(a) for a in angles[:count + int(real)]]
    evaluations = len(values)
    if not real:
        values.append(values[0])
    lower = max(values)
    intervals = [interval(a, b, fa, fb) for a, b, fa, fb in zip(
        angles[:-1], angles[1:], values[:-1], values[1:], strict=True
    )]
    heapq.heapify(intervals)
    while True:
        upper = max(lower, -intervals[0][0])
        verdict = "outside" if lower > tau else "inside" if upper < -tau else "undetermined"
        if evaluations >= budget or (verdict != "undetermined" and upper - lower <= 1e-3 * norm):
            return dict(s_lower=lower, s_upper=upper, verdict=verdict, evaluations=evaluations)
        _, a, b, fa, fb = heapq.heappop(intervals)
        mid = (a + b) / 2
        fm = support(mid)
        evaluations += 1
        lower = max(lower, fm)
        heapq.heappush(intervals, interval(a, mid, fa, fm))
        heapq.heappush(intervals, interval(mid, b, fm, fb))


@dataclass
class Cycle:
    hessenberg: np.ndarray
    gram: np.ndarray
    beta: float
    gk: float
    m: int

    @classmethod
    def from_tap(cls, h, q, gram, beta, k, gk):
        k = int(k)
        dtype = np.complex128 if np.iscomplexobj(h) else np.float64
        raw = (np.asarray(q, dtype=dtype).conj().T @ np.asarray(h, dtype=dtype))[:k + 1, :k]
        return cls(raw, np.asarray(gram, dtype=dtype)[:k + 1, :k + 1],
                   float(beta), float(np.abs(np.asarray(gk))), h.shape[1])

    @property
    def k(self):
        return self.hessenberg.shape[1]


def geometry(cycle, k, defect=None):
    raw = cycle.hessenberg[:k + 1, :k]
    square = raw[:k]
    singular = np.linalg.svd(square, compute_uv=False)
    rectangular_norm = float(np.linalg.norm(raw, 2))
    square_norm = float(singular[0])
    delta = float(np.linalg.norm(cycle.gram[:k + 1, :k + 1] - np.eye(k + 1), 2))
    eta_delta = delta * (square_norm + rectangular_norm) / (1 - delta) if delta < 1 else None
    eta = None
    if eta_delta is not None and defect is not None:
        eta = eta_delta + np.sqrt(1 + delta) * defect / (1 - delta)
    distance = signed_distance(square, square_norm)
    return distance | dict(
        sigma_min=float(singular[-1]), h_norm=square_norm, h_tilde_norm=rectangular_norm,
        delta=delta, eta_delta=eta_delta, f_norm=defect, eta=eta,
        certified=bool(eta is not None and distance["verdict"] == "inside"
                       and -distance["s_upper"] > 10 * eta),
    )


def analyse(cycle):
    started = perf_counter()
    k, m, beta, raw = cycle.k, cycle.m, cycle.beta, cycle.hessenberg
    if k == 0:
        return dict(k=k, m=m, beta=beta, verdict="undetermined", certified=False,
                    analysis_seconds=perf_counter() - started)
    ratios = residual_ratios(raw)
    discrepancy = abs(beta * np.prod(ratios) - cycle.gk)
    if discrepancy > 1e-8 * beta:
        raise ValueError(f"Reconstructed GMRES residual discrepancy {discrepancy} for beta {beta}")
    result = geometry(cycle, k)
    relative = cycle.gk / beta
    h11 = raw[0, 0]
    return result | dict(
        k=k, m=m, beta=beta, R=relative, rho_min=float(min(ratios)),
        rho_median=float(median(ratios)), rho_last=float(ratios[-1]),
        residual_discrepancy=float(discrepancy),
        first_row_ratio=float(np.linalg.norm(raw[0]) / np.linalg.norm(raw)),
        h11_real=float(h11.real), h11_imag=float(h11.imag),
        step_bound=float(np.sqrt(max(0, 1 - ratios[-1] ** 2)) * np.linalg.norm(raw[:, -1])),
        cycle_bound=float(np.sqrt(max(0, 1 - relative ** 2)) * min(np.linalg.norm(raw, axis=0))),
        prefix20=geometry(cycle, 20) if k > 20 else None,
        analysis_seconds=perf_counter() - started,
    )


class Recorder:
    """Collect ordered host observations without changing the state returned by core."""

    def __init__(self):
        self.solves = {}
        self.current = None
        self.cycle = recording_cycle(self.record_cycle)
        self.gmres = clone(nk._gmres_solve, (
            ("x, _, _, iters, _ = lax.while_loop", "x, _, res, iters, cycles = lax.while_loop"),
            ("    return x, iters", """    jax.debug.callback(
        correction_end, (cycles == maxiter) & (res > tol_abs), res <= tol_abs, ordered=True)
    return x, iters"""),
        ), _gmres_cycle=self.cycle, correction_end=self.correction_end)
        self.newton = {role: self.bind(role) for role in ROLES}

    def begin(self, role, _):
        if self.current is not None or role in self.solves:
            raise RuntimeError(f"Unexpected begin event for {role}")
        self.current = self.solves[role] = {"role": role, "iterations": []}

    def iteration(self, j, x):
        self.current["iterations"].append({"iteration": int(j), "iterate": np.array(x), "cycles": []})

    def record_cycle(self, *args):
        self.current["iterations"][-1]["cycles"].append(Cycle.from_tap(*args))

    def correction_end(self, exhausted, converged):
        self.current["iterations"][-1].update(exhausted=bool(exhausted), converged=bool(converged))

    def end(self, role, converged):
        if self.current is not self.solves[role]:
            raise RuntimeError(f"Unexpected end event for {role}")
        self.current["converged"] = bool(converged)
        self.current = None

    def bind(self, role):
        return clone(nk.newton_krylov_solve, (
            ("    # Newton iteration state.", """    jax.debug.callback(begin, jnp.int32(0), ordered=True)
    # Newton iteration state."""),
            ("        dx_flat, lin_iters = _gmres_solve(", """        jax.debug.callback(
            iteration, state.iter_count + 1, state.x_flat, ordered=True)
        dx_flat, lin_iters = _gmres_solve("""),
            ("    return NKResult(solution=solution, stats=stats)", """    jax.debug.callback(end, stats.converged, ordered=True)
    return NKResult(solution=solution, stats=stats)"""),
        ), _gmres_solve=self.gmres, begin=lambda x: self.begin(role, x),
            iteration=self.iteration, end=lambda x: self.end(role, x))

    def counts(self, role):
        iterations = self.solves[role]["iterations"]
        return dict(
            newton_iters=len(iterations),
            gmres_cycles=sum(len(row["cycles"]) for row in iterations),
            lin_iters=sum(cycle.k for row in iterations for cycle in row["cycles"]),
            exhausted_corrections=sum(row["exhausted"] for row in iterations),
        )

    def replay(self, pair, args):
        self.solves.clear()
        result = jax.block_until_ready(pair(*args))
        jax.effects_barrier()
        if self.current is not None or set(self.solves) != set(ROLES):
            raise RuntimeError("The replay did not record two complete solves")
        for role, step in zip(ROLES, result, strict=True):
            counts = self.counts(role)
            for name in ("newton_iters", "lin_iters"):
                if counts[name] != int(getattr(step[1], name)):
                    raise RuntimeError(f"Tap count disagrees with returned {role} {name}")
        return result


def replayer(problem, stage, arm, step_functions):
    """Port the frozen attempt stage ordering, with no adaptive controller."""
    be, cn, bdf2 = step_functions
    p, params = problem, ARMS[arm]

    @jax.jit
    def pair(y, previous, t, h, old_h):
        if stage == "bdf2_startup":
            auxiliary = be(p.model, y, t, h, p.preconditioner, params)
        if stage == "bdf2":
            primary = bdf2(p.model, y, previous, t, h, old_h, p.preconditioner, params)
        elif stage in ("cn", "bdf2_startup"):
            primary = cn(p.model, y, t, h, p.preconditioner, params)
        else:
            raise ValueError(f"Unknown frozen stage {stage}")
        if stage != "bdf2_startup":
            auxiliary = be(p.model, y, t, h, p.preconditioner, params)
        return primary, auxiliary

    return pair


def recorded_steps(recorder):
    return tuple(clone(core, newton_krylov_solve=recorder.newton[role]) for core, role in (
        (st.be_step, "auxiliary"), (st.cn_step, "primary"), (st.bdf2_step, "primary"),
    ))


def load_samples(folder, ids):
    index = json.loads((folder / "samples.json").read_text())
    with np.load(folder / "samples.npz", allow_pickle=False) as arrays:
        for sample in index:
            if sample["record"]["id"] in ids:
                yield sample | {
                    role: {name: arrays[key] for name, key in sample[role].items()}
                    if sample[role] is not None else None
                    for role in ("start", "previous")
                }


def replay_args(problem, sample):
    row = sample["record"]
    start = {k: jnp.asarray(v) for k, v in sample["start"].items()}
    previous = sample["previous"]
    return (
        start, {k: jnp.asarray(v) for k, v in previous.items()} if previous is not None else start,
        jnp.asarray(row["t"], st._time_dtype()),
        jnp.asarray(row["h"], problem.model.dtype),
        jnp.asarray(row["h_prev"], problem.model.dtype),
    )


def linear_system(problem, stage, role, args, x):
    y, previous, t, h, old_h = args
    model = problem.model
    _, unravel = ravel_pytree(y)
    if stage == "bdf2" and role == "primary":
        residual = nk.create_bdf2_residual(model, y, previous, t + h, h, old_h)
        alpha = nk.bdf2_alpha0(h, old_h)
        dt = h / alpha
    else:
        cn = role == "primary"
        residual = nk.create_implicit_residual(model, y, t + h, h, "cn" if cn else "be")
        alpha, dt = 1.0, h / 2 if cn else h
    ctx = PrecondContext(grid=problem.grid, dt=dt, params=model.params)

    def evaluate(flat):
        return ravel_pytree(residual(unravel(flat)))[0]

    def product(v):
        return jax.jvp(evaluate, (x,), (v,))[1]

    def inverse(v):
        return (1.0 / alpha) * ravel_pytree(problem.preconditioner.apply(unravel(v), ctx))[0]

    return evaluate, product, inverse


def build_reconstruction(problem, stage, role):
    segment, _ = cycle_kernels(False)

    @partial(jax.jit, static_argnames=("m",))
    def rebuild(args, x, m):
        evaluate, product, inverse = linear_system(problem, stage, role, args, x)
        rhs = -evaluate(x)
        left = inverse(rhs)

        def action(v):
            return inverse(product(v))

        r0 = left - action(jnp.zeros_like(rhs))
        state, _ = segment(action, r0, m, ARMS["A0"].krylov_tol * jnp.linalg.norm(left), m)
        return state, jnp.linalg.norm(r0)

    @jax.jit
    def original_action(args, x, vectors):
        _, product, inverse = linear_system(problem, stage, role, args, x)
        return jax.lax.map(lambda vector: inverse(product(vector)), vectors)

    @jax.jit
    def target(args, x):
        evaluate, product, inverse = linear_system(problem, stage, role, args, x)
        rhs = -evaluate(x)
        tol = ARMS["A0"].krylov_tol
        cap = min(TARGET_CAP, x.size)
        answer, iterations, _, _, cycles, exhausted, _, _ = core_counted()(
            product, rhs, jnp.zeros_like(rhs), tol, cap, cap, M=inverse
        )
        norm = jnp.linalg.norm(inverse(rhs))
        res = jnp.linalg.norm(inverse(rhs - product(answer)))
        return norm, res, iterations, cycles, exhausted

    return rebuild, original_action, target


def cycle_defect(kernels, args, x, m):
    rebuild, apply, _ = kernels
    (v, h, q, g, k), beta = jax.device_get(rebuild(args, x, m))
    k = int(k)
    cycle = Cycle.from_tap(h, q, v.conj() @ v.T, beta, k, g[k])
    if not k:
        return cycle, None
    av = np.asarray(apply(args, x, v[:k])).T
    defect = av - v[:k + 1].T @ cycle.hessenberg
    data = geometry(cycle, k, float(np.linalg.norm(defect, 2)))
    if k > 20:
        data["prefix20"] = geometry(cycle, 20, float(np.linalg.norm(defect[:, :20], 2)))
    return cycle, data


def reproduction(reference, rebuilt):
    if reference.k != rebuilt.k:
        return {"pass": False, "recorded_k": reference.k, "rebuilt_k": rebuilt.k}
    a, b = reference.hessenberg, rebuilt.hessenberg
    error = np.linalg.norm(a - b, axis=0) / np.maximum(np.linalg.norm(a, axis=0), np.finfo(float).tiny)
    r = reference.gk / reference.beta
    rr = rebuilt.gk / rebuilt.beta
    r_error = abs(rr - r) / max(abs(r), np.finfo(float).tiny)
    return dict(
        recorded_k=reference.k, rebuilt_k=rebuilt.k, recorded_R=r, rebuilt_R=rr,
        R_relative_error=r_error, first_column_relative_error=float(error[0]),
        max_column_relative_error=float(max(error)),
        **{"pass": r_error <= 1e-8 and error[0] <= 1e-10},
    )


def fov_probe(action, x, angles):
    started = perf_counter()
    _, adjoint = jax.vjp(action, jnp.zeros_like(x))

    def complexify(fn):
        return jax.jit(lambda z: fn(z.real) + 1j * fn(z.imag))

    op = LinearizedOperator(complexify(action), complexify(lambda z: adjoint(z)[0]), x.size)
    result = numerical_range(*op, n_angles=angles, n_restarts=2, max_iters=80)
    boundary = np.asarray(result.boundary)
    supports = (np.exp(1j * np.arange(angles) * (2 * np.pi / angles)) * boundary).real
    smallest = float(min(supports))
    scale = float(max(abs(boundary)))
    distances = None
    try:
        hull = ConvexHull(np.column_stack((boundary.real, boundary.imag)))
        distances = -hull.equations[:, -1] / np.linalg.norm(hull.equations[:, :2], axis=1)
    except QhullError:
        pass
    depth = float(min(distances)) if distances is not None else None
    separates = smallest < -1e-8 * scale
    if depth is not None and depth > 1e-8 * scale:
        verdict = "certified_inside"
    elif separates and result.supports_consistent:
        verdict = "separated"
    else:
        verdict = f"undetermined_{angles}"
    return dict(
        verdict=verdict, inner_distance=depth, smallest_support=smallest, scale=scale,
        sampled_separation=separates, origin_enclosed=bool(result.origin_enclosed),
        supports_consistent=result.supports_consistent,
        disk_rate=float(result.disk_rate), max_support_residual=float(result.max_support_residual),
        seconds=perf_counter() - started,
    )


def cycle_arrays(cycle):
    return dict(hessenberg=cycle.hessenberg, gram=cycle.gram,
                beta=cycle.beta, gk=cycle.gk, m=cycle.m)


def save_npz(path, arrays):
    pending = path.with_suffix(".pending")
    with pending.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    pending.replace(path)


def key_for(case, attempt):
    return f"{case}-{attempt}"


def replay_one(problem, sample, recorder, pairs, expected, cohort, explore, path):
    key = sample["record"]["id"]
    stage = sample["record"]["stage"]
    case = expected["A0"]["trajectory"]
    args = replay_args(problem, sample)
    row = dict(case=case, attempt=key, cohort=cohort, stage=stage, arms={})
    targets = {}
    for arm in ARMS:
        if (stage, arm) not in pairs:
            pairs[stage, arm] = replayer(problem, stage, arm, recorded_steps(recorder))
        started = perf_counter()
        recorder.replay(pairs[stage, arm], args)
        arm_row = dict(roles={}, replay_seconds=perf_counter() - started)
        for role in ROLES:
            counts = recorder.counts(role)
            solve = recorder.solves[role]
            reference = {field: expected[arm][role][field] for field in REPLAY_FIELDS}
            items = []
            for item in solve["iterations"]:
                analysed = [analyse(cycle) for cycle in item["cycles"]]
                items.append(dict(
                    iteration=item["iteration"], exhausted=item["exhausted"],
                    converged=item["converged"], cycles=analysed,
                ))
            arm_row["roles"][role] = dict(
                counts=counts, reference=reference, matches=counts == reference,
                converged=solve["converged"], iterations=items,
            )
            if explore and arm == "A0" and role == "primary" and solve["iterations"]:
                for item in (solve["iterations"][0], solve["iterations"][-1]):
                    j = item["iteration"]
                    if item["cycles"]:
                        targets.update({f"{j}_{k}": v for k, v in cycle_arrays(item["cycles"][0]).items()})
                        targets[f"{j}_iterate"] = item["iterate"]
                        for i, cycle in enumerate(item["cycles"], 1):
                            targets.update({
                                f"{j}_recorded_{i}_hessenberg": cycle.hessenberg,
                                f"{j}_recorded_{i}_beta": cycle.beta,
                                f"{j}_recorded_{i}_k": cycle.k,
                                f"{j}_recorded_{i}_delta": np.linalg.norm(
                                    cycle.gram - np.eye(cycle.k + 1), 2
                                ),
                            })
        row["arms"][arm] = arm_row
    row["matches"] = all(role["matches"] for arm in row["arms"].values() for role in arm["roles"].values())
    if explore:
        save_npz(path.with_suffix(".npz"), targets)
    dump(path, row)
    return row


def ground_system(problem, replay, args, targets, j, kernels, prior_fov, remaining_reruns):
    x = jnp.asarray(targets[f"{j}_iterate"])
    reference = Cycle(
        targets[f"{j}_hessenberg"], targets[f"{j}_gram"], float(targets[f"{j}_beta"]),
        float(targets[f"{j}_gk"]), int(targets[f"{j}_m"]),
    )
    cycles = {}
    brackets = {}
    for m in (20, 50):
        cycles[m], brackets[str(m)] = cycle_defect(kernels, args, x, m)
    reproduction_check = reproduction(reference, cycles[20])
    # The m=50 cycle is on the same recorded A0 Newton system. It does not
    # substitute an iterate from the separate A1 trajectory.
    if not reproduction_check["pass"]:
        return dict(iteration=j, reproduction=reproduction_check, brackets=brackets,
                    status="reproduction_failed"), cycles
    _, product, inverse = linear_system(problem, replay["stage"], "primary", args, x)

    def action(v):
        return inverse(product(v))

    fov = fov_probe(action, x, 32)
    rerun = None
    if fov["verdict"] == "undetermined_32" and remaining_reruns:
        rerun = fov_probe(action, x, 180)
    started = perf_counter()
    norm, res, iters, cycle_count, exhausted = jax.device_get(kernels[2](args, x))
    headroom = dict(
        iterations=int(iters), cap=min(x.size, TARGET_CAP), cycles=int(cycle_count),
        relative_left_residual=float(res / norm) if norm else None,
        budget_exhausted=bool(exhausted),
        status="valid" if res <= ARMS["A0"].krylov_tol * norm else "censored",
        seconds=perf_counter() - started,
    )
    ref = None
    if j == 1:
        ref = dict(
            recorded=prior_fov,
            origin_enclosed_equal=fov["origin_enclosed"] == prior_fov["origin_enclosed"],
            consistency_equal=fov["supports_consistent"] == prior_fov["consistent"],
            rate_difference=fov["disk_rate"] - prior_fov["rate"] if prior_fov["rate"] is not None else None,
        )
    return dict(
        iteration=j, reproduction=reproduction_check, fov_32=fov, fov_180=rerun, fov_reference=ref,
        brackets=brackets, headroom=headroom, status="measured",
    ), cycles


def ground_one(problem, sample, replay, path, prior_fov, remaining_reruns, kernels):
    iterations = replay["arms"]["A0"]["roles"]["primary"]["iterations"]
    result = dict(case=replay["case"], attempt=replay["attempt"], systems={})
    data = {}
    cache = {}
    if iterations:
        args = replay_args(problem, sample)
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as targets:
            for label, item in (("first", iterations[0]), ("last", iterations[-1])):
                j = item["iteration"]
                if f"{j}_iterate" not in targets:
                    result["systems"][label] = dict(iteration=j, status="no_cycle")
                    continue
                if j not in cache:
                    system, cycles = ground_system(
                        problem, replay, args, targets, j, kernels, prior_fov, remaining_reruns
                    )
                    cache[j] = system
                    if system.get("fov_180") is not None:
                        remaining_reruns -= 1
                    for m, cycle in cycles.items():
                        key = f'{replay["case"]}_{replay["attempt"]}_{j}_{m}'
                        for field, value in dict(
                            hessenberg=cycle.hessenberg, beta=cycle.beta, k=cycle.k,
                            delta=system["brackets"][str(m)]["delta"] if cycle.k else np.nan,
                        ).items():
                            data[f"{key}_{field}"] = value
                    system["npz_key"] = f'{replay["case"]}_{replay["attempt"]}_{j}'
                    for name in targets.files:
                        if name.startswith(f"{j}_recorded_"):
                            data[f'{system["npz_key"]}_{name.split("_", 1)[1]}'] = targets[name]
                result["systems"][label] = cache[j]
    else:
        result["systems"] = {label: dict(status="no_newton_iteration") for label in ("first", "last")}
    return result, data


def comparison_rows(replays):
    return [
        dict(case=row["case"], attempt=row["attempt"], cohort=row["cohort"], arm=arm,
             role=role, expected=solve["reference"], observed=solve["counts"], matches=solve["matches"])
        for row in replays for arm, arm_data in row["arms"].items()
        for role, solve in arm_data["roles"].items()
    ]


def cycle_rows(replays, ground):
    refs = {}
    for row in ground:
        for system in row["systems"].values():
            if system["status"] == "measured":
                refs[row["case"], row["attempt"], system["iteration"]] = system["brackets"]["20"]
    for row in replays:
        for arm, arm_data in row["arms"].items():
            for role, solve in arm_data["roles"].items():
                for item in solve["iterations"]:
                    for i, cycle in enumerate(item["cycles"], 1):
                        reference = refs.get((row["case"], row["attempt"], item["iteration"]))
                        measurement = reference if arm == "A0" and role == "primary" and i == 1 else None
                        data = cycle.copy()
                        if measurement is not None:
                            data.update(f_norm=measurement["f_norm"], eta=measurement["eta"])
                            data["certified"] = (
                                data["eta"] is not None and data["verdict"] == "inside"
                                and -data["s_upper"] > 10 * data["eta"]
                            )
                        prefix = data.pop("prefix20", None) or {}
                        yield dict(
                            case=row["case"], attempt=row["attempt"], cohort=row["cohort"], arm=arm,
                            role=role, iteration=item["iteration"], cycle=i,
                            gmres_exhausted=item["exhausted"], gmres_converged=item["converged"],
                            **data, **{f"prefix20_{k}": v for k, v in prefix.items()},
                        )


def summarise_cycles(rows):
    groups = defaultdict(list)
    for row in rows:
        key = (row["arm"], row["cohort"], row["role"], "1" if row["iteration"] == 1 else "later")
        groups[key].append(row)
    summaries = []
    for (arm, cohort, role, iteration), group in sorted(groups.items()):
        counts = Counter(row["verdict"] for row in group)
        ratios = {
            label: [row["R"] for row in group if row.get("R") is not None and row[field]]
            for label, field in (("exhausted", "gmres_exhausted"), ("converged", "gmres_converged"))
        }
        summaries.append(dict(
            arm=arm, cohort=cohort, role=role, iteration=iteration, cycles=len(group),
            inside=counts["inside"], outside=counts["outside"], undetermined=counts["undetermined"],
            certified=sum(row["certified"] for row in group),
            median_R={key: median(values) if values else None for key, values in ratios.items()},
        ))
    return summaries


def clean_numbers(value):
    """Use JSON null for undefined quantities such as an infinite disk rate."""
    if isinstance(value, dict):
        return {key: clean_numbers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clean_numbers(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def finish(output, journal, replays, ground, metadata):
    rows = list(cycle_rows(replays, ground))
    summaries = summarise_cycles(rows)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    output.mkdir(parents=True, exist_ok=True)
    with (output / "pilot_cycles.csv.gz").open("wb") as binary:
        with gzip.GzipFile(filename="", fileobj=binary, mode="wb", mtime=0) as zipped:
            with io.TextIOWrapper(zipped, encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(map(clean_numbers, rows))
    arrays = {}
    for row in ground:
        path = journal / f'ground-{key_for(row["case"], row["attempt"])}.npz'
        with np.load(path, allow_pickle=False) as stored:
            arrays.update({key: stored[key] for key in stored.files})
    save_npz(output / "pilot_hessenberg.npz", arrays)
    distinct = {
        (row["case"], row["attempt"], system.get("iteration")): system
        for row in ground for system in row["systems"].values() if system["status"] == "measured"
    }
    costs = dict(
        median_analysis_ms=1000 * median(row["analysis_seconds"] for row in rows),
        total_replay_seconds=sum(arm["replay_seconds"] for row in replays for arm in row["arms"].values()),
        fov_32_seconds=[s["fov_32"]["seconds"] for s in distinct.values()],
        fov_180_seconds=[s["fov_180"]["seconds"] for s in distinct.values() if s["fov_180"]],
    )
    violations = {name: sum(
        row["verdict"] == "outside" and row["s_lower"] > row[name] + 64 * EPS * row["h_norm"]
        for row in rows
    ) for name in ("step_bound", "cycle_bound")}
    dump(output / "pilot.json", clean_numbers(metadata | dict(
        ground_truth=ground, solve_summaries=summaries, cycle_bound_violations=violations,
        solve_counts=comparison_rows(replays), cycle_count=len(rows), costs=costs,
    )))


def read(path):
    return json.loads(path.read_text())


def pilot(args):
    check_core()
    jax.config.update("jax_enable_x64", True)
    if sha(args.stage_a) != STAGE_A_SHA:
        raise ValueError("Stage A record differs from the verified input")
    stage = read(args.stage_a)
    if stage["source_run"] != SOURCE_RUN:
        raise ValueError("Wrong source run")
    identity = provenance()
    meta = {key: identity[key] for key in ("commit", "script_sha256", "versions")}
    meta.update(stage_a_sha256=STAGE_A_SHA, source_run=SOURCE_RUN,
                cpu_model="laptop CPU (AMD Ryzen 7 5800H)")
    args.journal.mkdir(parents=True, exist_ok=True)
    stamp = args.journal / "identity.json"
    if stamp.exists() and read(stamp) != meta:
        raise ValueError("Resume requires the same code, versions and Stage A record")
    dump(stamp, meta)
    by_attempt = {(s["trajectory"], s["attempt"]): s for s in stage["exploratory"]}
    selected = {
        (case, attempt): cohort for case, cohorts in stage["selected"].items()
        for cohort, attempts in cohorts.items() for attempt in attempts
    }
    expected = {(r["trajectory"], r["attempt"], r["arm"]): r for r in stage["attempts"]}
    samples = {
        (case, s["record"]["id"]): s for case in stage["selected"]
        for s in load_samples(args.history / f"pc-m2-trajectory-{case}",
                              {attempt for c, attempt in selected if c == case})
    }
    if set(samples) != set(selected):
        raise ValueError("A selected attempt is absent from the frozen history")
    problems = {method: Problem(CONFIGS[i]) for i, method in enumerate(("cn", "bdf2"))}
    recorder = Recorder()
    pairs = {}
    kernels = {}

    def replay_attempt(key):
        case, attempt = key
        path = args.journal / f"replay-{key_for(*key)}.json"
        if path.exists():
            return read(path)
        sample = samples[key]
        problem = problems["bdf2" if "_bdf2_" in case else "cn"]
        row = replay_one(
            problem, sample, recorder, pairs, {arm: expected[case, attempt, arm] for arm in ARMS},
            selected[key], key in by_attempt, path,
        )
        print(f"Replay {case} {attempt}: {'match' if row['matches'] else 'mismatch'}", flush=True)
        return row

    started = perf_counter()
    gate_order = list(by_attempt)
    if args.prior_gate is not None:
        prior = read(args.prior_gate)
        mismatches = {(r["case"], r["attempt"]) for r in prior["comparisons"] if not r["matches"]}
        gate_order.sort(key=lambda key: key not in mismatches)
    gate = [replay_attempt(key) for key in gate_order]
    gate_data = dict(versions=meta["versions"], comparisons=comparison_rows(gate),
                     passed=all(row["matches"] for row in gate))
    dump(args.journal / "g-rep.json", gate_data)
    if not gate_data["passed"]:
        raise SystemExit("G-rep mismatch. See g-rep.json.")
    if args.phase == "gate":
        return
    replays = gate + [replay_attempt(key) for key in selected if key not in by_attempt]
    ground = []
    remaining_reruns = 15
    for key in by_attempt:
        case, attempt = key
        root = key_for(case, attempt)
        path = args.journal / f"ground-{root}.json"
        if path.exists():
            row = read(path)
        else:
            replay_path = args.journal / f"replay-{root}.json"
            replay = read(replay_path)
            stage_name = replay["stage"]
            problem = problems["bdf2" if "_bdf2_" in case else "cn"]
            if stage_name not in kernels:
                kernels[stage_name] = build_reconstruction(problem, stage_name, "primary")
            row, arrays = ground_one(
                problem, samples[key], replay, replay_path, by_attempt[key]["fov"],
                remaining_reruns, kernels[stage_name],
            )
            save_npz(path.with_suffix(".npz"), arrays)
            dump(path, clean_numbers(row))
            print(f"Ground truth {case} {attempt}: "
                  f"{[s['status'] for s in row['systems'].values()]}", flush=True)
        remaining_reruns -= len({s["iteration"] for s in row["systems"].values() if s.get("fov_180")})
        ground.append(row)
    ref = None if args.prior_gate is None else read(args.prior_gate)
    finish(args.output, args.journal, replays, ground, dict(
        provenance=meta, gates={
            "byte_identity": True, "g_rep": gate_data, "g_rep_prior_environment": ref,
            "reproduction": all(
                s["reproduction"]["pass"] for row in ground for s in row["systems"].values()
                if "reproduction" in s
            ),
        }, invocation_seconds=perf_counter() - started,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("gate", "pilot"))
    for name in ("stage-a", "history", "journal", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--prior-gate", type=Path)
    pilot(parser.parse_args())


if __name__ == "__main__":
    main()
