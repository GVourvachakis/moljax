"""Record and replay core's implicit steps for the PC-D2 comparison."""

import tempfile
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from functools import partial
from time import perf_counter
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from jax import monitoring

from benchmarks import pc_d1_run
from benchmarks.benchmark_mean_field import stats
from benchmarks.pc_d2_low_mode_block import create_low_mode_preconditioner
from moljax.core import IntegratorType, PIDParams
from moljax.core import stepping as st
from moljax.core.newton_krylov import NKParams, bdf2_alpha0
from moljax.core.preconditioners import PrecondContext
from moljax.experimental.brusselator_conditioning import REGIMES, _initial_state

ARMS = ("F", "M", "L4", "L5", "L6", "L8")
STEP_NAMES = ("be", "cn", "bdf2")
STEPS = {kind: getattr(st, kind + "_step") for kind in STEP_NAMES}


@contextmanager
def compile_events():
    """Count the same backend-duration event as the PC-M12 A1 gate."""
    events = []

    def listen(event, seconds, **_attributes):
        if event == "/jax/core/compile/backend_compile_duration":
            events.append(seconds)

    monitoring.register_event_duration_secs_listener(listen)
    try:
        yield events
    finally:
        monitoring.unregister_event_duration_listener(listen)


def timed_call(run):
    with compile_events() as events:
        start = perf_counter()
        out = jax.block_until_ready(run())
        seconds = perf_counter() - start
    return out, {"seconds": seconds, "backend_compiles": len(events)}


def build(cell, seed):
    c = cell | {"seed": seed}
    problem = pc_d1_run.build(c)
    if c["problem"] in ("hopf", "turing"):
        state = _initial_state(problem.model, REGIMES[c["problem"]], 1e-3, seed)
        problem = replace(problem, y0=state)
    return problem


def candidate(problem, cell, name):
    if name in ("F", "M"):
        inverse = problem.preconditioner("FFT" if name == "F" else "mean-field")
    else:
        mean = problem.preconditioner("mean-field")
        inverse = create_low_mode_preconditioner(problem.model, mean.fft_cache,
                                                 mean.field_diffusivity_keys, m=int(name[1:]))
    params = NKParams(newton_tol=cell["newton_tol"], restart=5,
                      max_krylov_iters=150 if name == "F" else 50, grow_basis=True)
    return inverse, params


def integrate(problem, cell, arm, horizon):
    if type(horizon) is not float:
        raise TypeError("PC-D2 end time must be a Python float")
    inverse, params = arm
    return st.adaptive_integrate(
        problem.model, problem.y0, 0.0, horizon, cell["dt0"],
        method=IntegratorType[cell["method"].upper()], max_steps=2_000_000, save_every=2_000_000,
        pid_params=PIDParams(rtol=1e-4, atol=1e-6), nk_params=params, preconditioner=inverse,
    )


def sample_indices(n, wanted):
    if n <= wanted:
        return list(range(n)), 1
    stride = 1
    for s in range(1, n // (wanted - 1) + 2, 2):
        if len(range(s // 2, n, s)) >= wanted:
            stride = s
    return list(range(stride // 2, n, stride)), stride


def record(problem, cell, limit=None):
    """Write all solves to the job's temporary file, then read the selected attempts."""
    # The driver cache includes model identity. A separate model instance
    # prevents a recorded driver from being reused by an ordinary run.
    source = replace(problem, model=replace(problem.model))
    keys = tuple(sorted(problem.y0))
    offsets, flags = [], []

    with tempfile.TemporaryFile() as spool:
        def save(kind, values, fields, newton, krylov, converged):
            offsets.append(spool.tell())
            np.save(spool, np.asarray(values), allow_pickle=False)
            np.save(spool, np.asarray(fields), allow_pickle=False)
            flags.append((kind, (int(newton), int(krylov), bool(converged))))

        def wrap(kind, original):
            def step(model, y, *args, **kwargs):
                answer, outcome = original(model, y, *args, **kwargs)
                if kind == "bdf2":
                    previous, t, dt, dt_prev = args[:4]
                    fields = jnp.stack([jnp.stack([z[k] for k in keys]) for z in (y, previous)])
                    values = jnp.stack((t, dt, dt_prev))
                else:
                    t, dt = args[:2]
                    fields = jnp.stack([y[k] for k in keys])[None, ...]
                    values = jnp.stack((t, dt))
                jax.debug.callback(partial(save, kind), values, fields, outcome.newton_iters,
                                   outcome.lin_iters, outcome.converged, ordered=True)
                return answer, outcome
            return step

        arm = candidate(source, cell, "M")
        horizon = float(cell["horizon"])
        start = perf_counter()
        with ExitStack() as edits:
            for kind, step in STEPS.items():
                edits.enter_context(patch.object(st, kind + "_step", wrap(kind, step)))
            answer = jax.block_until_ready(integrate(source, cell, arm, horizon))
            jax.effects_barrier()
        elapsed = perf_counter() - start
        result = stats(answer, horizon)
        if len(offsets) != 2 * result["attempts"]:
            raise ValueError(f"{len(offsets)} visited solves for {result['attempts']} attempts")
        attempts, stride = sample_indices(result["attempts"], 30)
        if limit is not None:
            attempts = attempts[:limit]
        records = []
        for attempt in attempts:
            pair = flags[2*attempt:2*attempt+2]
            if sorted(k for k, _ in pair) not in (["be", "cn"], ["bdf2", "be"]):
                raise ValueError(f"attempt {attempt}: an unexpected pair of step functions")
            for j in (2*attempt, 2*attempt+1):
                spool.seek(offsets[j])
                times = np.load(spool, allow_pickle=False)
                fields = np.load(spool, allow_pickle=False)
                method, counts = flags[j]
                records.append({"attempt": attempt, "kind": method, "times": times,
                                "fields": fields, "recorded": counts})
    return records, {"counts": result, "stride": stride, "sampled_attempts": len(attempts), "seconds": elapsed}


def step_inputs(problem, kind, packed):
    times, fields = packed
    keys = tuple(sorted(problem.y0))
    y = dict(zip(keys, fields[0], strict=True))
    if kind == "bdf2":
        previous = dict(zip(keys, fields[1], strict=True))
        return (y, previous, times[0], times[1], times[2])
    return (y, times[0], times[1])


def batches(records, indices):
    by_kind = {}
    for kind in STEP_NAMES:
        members = [j for j in indices if records[j]["kind"] == kind]
        if members:
            by_kind[kind] = (members, tuple(jnp.asarray(np.stack([records[j][key] for j in members]))
                                            for key in ("times", "fields")))
    return by_kind


def compile_scan(problem, kind, arm):
    inverse, params = arm

    @jax.jit
    def run(batch):
        def step(carry, packed):
            args = step_inputs(problem, kind, packed)
            _, info = STEPS[kind](problem.model, *args, inverse, params)
            return carry, (info.newton_iters, info.lin_iters, info.converged)
        return jax.lax.scan(step, (), batch)[1]

    return run


def inspect_replays(problem, cell, records, arms=ARMS):
    groups = batches(records, range(len(records)))
    programs = {name: {kind: compile_scan(problem, kind, candidate(problem, cell, name))
                       for kind in groups} for name in arms}
    first = {}
    for name in arms:
        observations = [None] * len(records)
        for kind, (indices, xs) in groups.items():
            n, k, ok = map(np.asarray, jax.block_until_ready(programs[name][kind](xs)))
            for local, j in enumerate(indices):
                observations[j] = (int(n[local]), int(k[local]), bool(ok[local]))
        first[name] = observations
    changes = [r["attempt"] for r, summary in zip(records, first["M"], strict=True)
               if r["recorded"] != summary]
    return first, programs, changes


def ordered(count, items):
    """Rotate the first position across repeats while timing all candidates in turn."""
    return items[count % len(items):] + items[:count % len(items)]


def replay_times(records, indices, programs, repeats=5):
    group = batches(records, indices)
    arms = tuple(programs)
    if not group:
        return {}
    for arm in arms:
        for kind, (_, xs) in group.items():
            jax.block_until_ready(programs[arm][kind](xs))
    passes = {name: [] for name in arms}
    for repeat in range(repeats):
        for arm in ordered(repeat, arms):
            parts = {}
            for kind, (_, xs) in group.items():
                _, event = timed_call(partial(programs[arm][kind], xs))
                parts[kind] = event
            passes[arm].append({"seconds": sum(t["seconds"] for t in parts.values()),
                                "backend_compiles": sum(t["backend_compiles"] for t in parts.values()),
                                "step_functions": parts})
    return passes


def context_for(problem, kind, times, fields):
    args = step_inputs(problem, kind, (times, fields))
    if kind == "bdf2":
        y, previous, t, dt, previous_dt = args
        state = st._bdf2_predictor(problem.model, y, previous, dt, previous_dt)
        coefficient = dt / bdf2_alpha0(dt, previous_dt)
    else:
        y, t, dt = args
        state = st._newton_start(problem.model, y, t, dt)
        coefficient = dt / 2 if kind == "cn" else dt
    return PrecondContext(grid=problem.model.grid, dt=coefficient,
                          params=problem.model.params, state=state)


def builds(problem, cell, records):
    result = {}
    for arm in ("L4", "L5", "L6", "L8"):
        inverse, _ = candidate(problem, cell, arm)
        active = []

        def inspect(kind):
            @jax.jit
            def activate(times, fields):
                context = context_for(problem, kind, times, fields)
                r = inverse.reaction_jacobian(context)
                spread = r - r.mean((-2, -1), keepdims=True)
                return context.dt * jnp.sqrt(jnp.max(jnp.sum(spread**2, axis=(0, 1)))) > inverse.threshold
            return activate

        predicates = {kind: inspect(kind) for kind in {r["kind"] for r in records}}
        for r in records:
            if bool(predicates[r["kind"]](r["times"], r["fields"])):
                active.append(r)
        per_build = []
        if active:
            sample = active[0]
            kind = sample["kind"]

            @jax.jit
            def prepare(times, fields):
                value = inverse.prepare(context_for(problem, kind, times, fields))
                return value.blocks, value.dense

            call = partial(prepare, sample["times"], sample["fields"])
            jax.block_until_ready(call())
            per_build = [timed_call(call)[1] for _ in range(5)]
        result[arm] = {"built": len(active), "solves": len(records), "prepare_trials": per_build,
                       "sample_attempt": active[0]["attempt"] if active else None,
                       "sample_kind": active[0]["kind"] if active else None}
    return result
