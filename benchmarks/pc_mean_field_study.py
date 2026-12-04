"""Reproduce the CPU mean-field preconditioner study.

Run (CPU and x64) with PYTHONPATH=. python benchmarks/pc_mean_field_study.py
WORK_DIR {states,measure,summarize}. WORK_DIR holds only scratch data.
"""

import argparse
import hashlib
import itertools
import json
import math
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

import moljax
from benchmarks.pc_mean_field_analysis import (
    APPLY_SAMPLES,
    FORCED,
    classification,
    covariates,
    descriptors,
    is_laptop_environment,
    spatial_terms,
)
from moljax.core import stepping
from moljax.core.bc import BCType
from moljax.core.dt_policy import PIDParams
from moljax.core.fft_nonperiodic import (
    laplacian_symbol_neumann_cell,
)
from moljax.core.fft_solvers import embed_interior, extract_interior
from moljax.core.grid import Grid2D
from moljax.core.model import (
    create_brusselator_model,
    create_gray_scott_periodic_fft,
    create_schnakenberg_periodic_fft,
)
from moljax.core.newton_krylov import (
    bdf2_alpha0,
    create_bdf2_residual,
    create_implicit_residual,
)
from moljax.core.preconditioners import create_fft_preconditioner
from moljax.core.stepping import IntegratorType, adaptive_integrate
from moljax.core.utils import StatusCode
from moljax.experimental import mean_field_preconditioner as mf
from moljax.experimental.brusselator_conditioning import (
    REGIMES,
    _initial_state,
    build_brusselator_system,
)

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("u", "v")
CASES = (
    *(
        (system, n, "periodic")
        for system in ("hopf", "turing", "schnakenberg", "gray_scott")
        for n in (64, 128)
    ),
    ("schnakenberg", 256, "periodic"),
    ("turing", 64, "dct"),
)
TOLS = (1e-4, 1e-6)
DRIVERS = ("cn", "bdf2")
SEED = 42
RUN_LIMIT = 20 * 60
RUNNER_PASS_LIMIT = 120 * 60
MEASURE_LIMIT = 6 * 3600
HISTORY_BUDGET = 1_000_000_000


def dump(path, obj):
    tmp = path.with_suffix(path.suffix + ".next")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def log(path, values):
    # JSON's non-finite sentinel is local to derived covariates, not residuals.
    cov = values.get("covariates", {})
    for k in ("r_infinity", "delta_mf"):
        if k in cov and cov[k] is not None and not math.isfinite(cov[k]):
            cov[k] = "Infinity"
    with path.open("a") as out:
        out.write(json.dumps(values, allow_nan=False) + "\n")


def read_log(path):
    if not path.exists():
        return []
    return [json.loads(row) for row in path.read_text().splitlines()]


def cpu_model():
    with Path("/proc/cpuinfo").open() as stream:
        return next(
            line.split(":", 1)[1].strip() for line in stream if line.startswith("model name")
        )


def environment():
    if not Path(moljax.__file__).resolve().is_relative_to(ROOT / "moljax"):
        raise RuntimeError("moljax imported from the wrong tree")
    if jax.default_backend() != "cpu" or not jax.config.jax_enable_x64:
        raise RuntimeError("Enable CPU and x64 for this study")
    return {
        "host": "GitHub-hosted runner"
        if os.environ.get("GITHUB_ACTIONS") == "true"
        else "laptop CPU (AMD Ryzen 7 5800H)",
        "run_id": os.environ.get("GITHUB_RUN_ID"),
        "matrix_index": int(os.environ["PC_MF_MATRIX_INDEX"])
        if "PC_MF_MATRIX_INDEX" in os.environ
        else None,
        "cpu_model": cpu_model(),
        "python": sys.version.split()[0],
        "jax": jax.__version__,
        "jaxlib": jax.lib.__version__,
        "numpy": np.__version__,
        "scipy": version("scipy"),
        "backend": "cpu",
        "x64": True,
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "protocol_sha256": sha(ROOT / "benchmarks" / "results" / "PC_MF_PROTOCOL.md"),
        "amendment_sha256": sha(ROOT / "benchmarks" / "results" / "PC_MF_AMENDMENT_A1.md"),
    }


@dataclass(frozen=True)
class NeumannDiffusion:
    symbol: jax.Array
    name: str = "neumann_diffusion"

    def apply(self, r, context):
        grid, dt = context.grid, context.dt
        out = {}
        for name, value in r.items():
            padded = value.shape != (grid.ny, grid.nx)
            interior = extract_interior(value, grid) if padded else value
            denominator = 1 - dt * context.params["D" + name] * self.symbol
            x = mf.apply(
                interior[..., None],
                (denominator[..., None], None, None),
                method="fft_diffusion",
                kind="dct",
            )[..., 0]
            out[name] = embed_interior(x, grid, value) if padded else x
        return out


class Problem:
    def __init__(self, system, n, kind):
        self.kind = kind
        if system in REGIMES:
            regime = REGIMES[system]
            length, final = regime.domain_length, regime.reference_final_time
            steady = (regime.a, regime.b / regime.a)
        elif system == "schnakenberg":
            length, final, steady = 1.0, 100.0, (1.0, 0.9)
        else:
            length, final, steady = 2.5, 10000.0, (1.0, 0.0)

        self.grid = grid = Grid2D.uniform(n, n, 0.0, length, 0.0, length)
        self.shape = (n, n, 2)
        self.final = final
        self.steady = jnp.broadcast_to(jnp.asarray(steady), self.shape)
        rng = np.random.RandomState(SEED)
        if system == "schnakenberg":
            model, cache, _ = create_schnakenberg_periodic_fft(
                grid, Du=1, Dv=40, a=0.1, b=0.9, gamma=1000
            )
            ic = np.stack([s + 0.01 * rng.randn(n, n) for s in steady], axis=-1)
        elif system == "gray_scott":
            model, cache, _ = create_gray_scott_periodic_fft(
                grid, Du=2e-5, Dv=1e-5, F=0.035, k=0.065
            )
            ic = np.stack([1 - 0.5 * rng.rand(n, n), 0.25 * rng.rand(n, n)], axis=-1)
        elif kind == "dct":
            cache = None
            model = create_brusselator_model(
                grid,
                Du=regime.du,
                Dv=regime.dv,
                a=regime.a,
                b=regime.b,
                bc_type=BCType.NEUMANN,
            )
        else:
            model, cache, _ = build_brusselator_system(regime, grid)

        self.model = model
        self.diffusion = jnp.asarray([model.params["Du"], model.params["Dv"]])
        if kind == "dct":
            lam = laplacian_symbol_neumann_cell(n, grid.dx)
            self.symbol = lam[:, None] + lam[None, :]
            self.preconditioner = NeumannDiffusion(self.symbol)
        else:
            self.symbol = cache.laplacian_symbol[:, : n // 2 + 1]
            self.preconditioner = create_fft_preconditioner({"u": "Du", "v": "Dv"}, cache)
        self.y0 = (
            _initial_state(model, REGIMES[system], 0.01, SEED)
            if system in REGIMES
            else model.apply_bcs(self.pad(jnp.asarray(ic)), 0.0)
        )
        self.blocks = jax.jit(
            lambda u: mf.pointwise_reaction_blocks(self.reaction, u).reshape(n, n, 2, 2)
        )
        self.assemble = jax.jit(self._action)
        self.applied = jax.jit(self._applied, static_argnames=("method",))
        self.newton_rhs = jax.jit(self._newton_rhs, static_argnames=("method",))

    def stack(self, u):
        return jnp.stack([extract_interior(u[k], self.grid) for k in FIELDS], axis=-1)

    def pad(self, u):
        return {k: jnp.pad(u[..., i], self.grid.n_ghost) for i, k in enumerate(FIELDS)}

    def reaction(self, u):
        return self.stack(self.model.nonlinear_rhs(self.pad(u), 0.0))

    def _action(self, v, blocks, gh):
        expanded = self.model.apply_bcs(self.pad(v), 0.0)
        diffusion = self.stack(self.model.linear_rhs(expanded, 0.0))
        return v - gh * (diffusion + jnp.einsum("...ij,...j->...i", blocks, v))

    def _applied(self, v, blocks, gh, data, *, method):
        pv = mf.apply(v.reshape(self.shape), data, method=method, kind=self.kind)
        return self._action(pv, blocks, gh).reshape(-1)

    def _newton_rhs(self, state, previous, t, h, ratio, *, method):
        u, u_prev = self.pad(state), self.pad(previous)
        if method == "cn":
            residual = create_implicit_residual(self.model, u, t + h, h, "cn")
            alpha0 = 1.0
        else:
            residual = create_bdf2_residual(self.model, u, u_prev, t + h, h, h / ratio)
            alpha0 = bdf2_alpha0(h, h / ratio)
        return -self.stack(residual(u)).reshape(-1) / alpha0


def key(system, n, kind, method, tol):
    return f"{system}_{n}_{kind}_{method}_{tol:g}"


class AcceptedSamples:
    """Observe selected accepted transitions of the unmodified adaptive loop."""

    def __init__(self, problem, indices):
        self.problem, self.indices = problem, jnp.asarray(indices)
        self.n = len(indices)

    def __getattr__(self, name):
        return getattr(jax.lax, name)

    def while_loop(self, cond, body, initial):
        if not isinstance(initial, stepping.AdaptiveState):
            return jax.lax.while_loop(cond, body, initial)
        n, p = self.n, self.problem
        shape = (n, *p.shape)
        extra = (jnp.zeros(shape), jnp.zeros(shape), jnp.zeros((n, 3)))

        def step(carry):
            state, saved = carry
            updated = body(state)
            selected = self.indices == updated.n_accepted
            slot = jnp.argmax(selected)

            def write(arrays):
                ys, previous, times = arrays
                meta = jnp.stack(
                    [
                        updated.t,
                        updated.dt_prev,
                        jnp.where(state.n_accepted == 0, 0.0, state.dt_prev),
                    ]
                )
                return (
                    ys.at[slot].set(p.stack(updated.y)),
                    previous.at[slot].set(p.stack(state.y)),
                    times.at[slot].set(meta),
                )

            saved = jax.lax.cond(
                (updated.n_accepted > state.n_accepted) & jnp.any(selected),
                write,
                lambda x: x,
                saved,
            )
            return updated, saved

        final, (ys, previous, times) = jax.lax.while_loop(
            lambda c: cond(c[0]), step, (initial, extra)
        )
        return final._replace(
            y_history={
                k: final.y_history[k]
                .at[: 2 * n]
                .set(jnp.concatenate((ys[..., i], previous[..., i]), axis=0))
                for i, k in enumerate(FIELDS)
            },
            t_history=final.t_history.at[:n].set(times[:, 0]),
            dt_history=final.dt_history.at[: 2 * n].set(
                jnp.concatenate((times[:, 1], times[:, 2]))
            ),
        )


def state_worker(work, system, n, kind, method, tol, *, runner=False):
    tag = key(system, n, kind, method, tol)
    p = Problem(system, n, kind)
    t0, cpu0 = time.perf_counter(), time.process_time()
    # Full history when it fits. Sparse recording preserves the adaptive
    # controller, end time, step index and BDF2 predecessor.
    capacity = HISTORY_BUDGET // (8 * math.prod(p.shape)) - 2
    params = PIDParams(rtol=tol, atol=tol * 0.01, dt_max=5.0 if system == "gray_scott" else 1.0)

    passes = []

    def integrate(max_steps, save_every):
        return jax.block_until_ready(
            adaptive_integrate(
                p.model,
                p.y0,
                0.0,
                p.final,
                0.01,
                method=getattr(IntegratorType, method.upper()),
                max_steps=max_steps,
                save_every=save_every,
                pid_params=params,
                preconditioner=p.preconditioner,
            )
        )

    def run(max_steps, save_every, phase):
        start, cpu = time.perf_counter(), time.process_time()
        if runner:
            # SIGALRM's default disposition also stops a process blocked in XLA.
            dump(work / (tag + ".pass.json"), {"phase": phase, "completed_passes": passes})
            signal.signal(signal.SIGALRM, signal.SIG_DFL)
            signal.alarm(RUNNER_PASS_LIMIT)
        try:
            answer = integrate(max_steps, save_every)
        finally:
            if runner:
                signal.alarm(0)
        passes.append(
            {
                "phase": phase,
                "elapsed_seconds": time.perf_counter() - start,
                "cpu_seconds": time.process_time() - cpu,
            }
        )
        return answer

    if runner:
        # Count-only first, so that the job never runs a third integration pass.
        result = run(2_000_000, 2_000_000, "count")
        replay = True
    else:
        result = run(capacity, 1, "dense")
        replay = int(result.status) == StatusCode.MAX_STEPS_REACHED
        if replay:
            del result
            result = run(2_000_000, 2_000_000, "count")
    n_steps = int(result.n_accepted)
    info = {
        "id": tag,
        "system": system,
        "N": n,
        "basis": kind,
        "method": method,
        "rtol": tol,
        "atol": params.atol,
        "final": p.final,
        "status": int(result.status),
        "accepted": n_steps,
        "rejected": int(result.n_rejected),
        "replay": replay,
        "states": 0,
    }
    if int(result.status) == StatusCode.SUCCESS:
        indices = np.unique(np.linspace(1, n_steps, 10, dtype=int))
        if replay:
            # Re-run the same trajectory, capturing only selected transitions.
            # A different save_every keeps the ordinary cached executable apart.
            if runner:
                dump(work / (tag + ".json"), info | {"t_final": float(result.t_final)})
            endpoint = np.asarray(p.stack(result.y_final))
            with patch.object(stepping, "lax", AcceptedSamples(p, indices)):
                sampled = run(2_000_000, 2_000_000 // 20, "replay")
            if (
                int(sampled.status) != int(result.status)
                or int(sampled.n_accepted) != n_steps
                or int(sampled.n_rejected) != int(result.n_rejected)
                or float(sampled.t_final) != float(result.t_final)
                or not np.array_equal(endpoint, np.asarray(p.stack(sampled.y_final)))
            ):
                raise RuntimeError("Sparse recording changed the adaptive trajectory")
            count = len(indices)
            history = jnp.stack([sampled.y_history[k] for k in FIELDS], axis=-1)
            states, previous = history[:count], history[count : 2 * count]
            times, steps = sampled.t_history[:count], sampled.dt_history[:count]
            h_prev = sampled.dt_history[count : 2 * count]
        else:
            history = jnp.stack([result.y_history[k] for k in FIELDS], axis=-1)
            states, previous = history[indices], history[indices - 1]
            times, steps = result.t_history[indices], result.dt_history[indices - 1]
            h_prev = jnp.where(indices > 1, result.dt_history[indices - 2], 0.0)
        path = work / (tag + ".npz")
        np.savez_compressed(
            path,
            states=states,
            previous=previous,
            times=times,
            h=steps,
            h_prev=h_prev,
            indices=indices,
        )
        info.update(file=path.name, sha256=sha(path), states=len(indices))
    info["seconds"] = time.perf_counter() - t0
    if runner:
        info |= {
            "cpu_seconds": time.process_time() - cpu0,
            "passes": passes,
            "provenance": environment(),
            "t_final": float(result.t_final),
        }
    dump(work / (tag + ".json"), info)


def is_dropped(row, dropped):
    return [row["system"], row["N"]] in dropped or (
        ["tight", 0] in dropped and row["rtol"] == TOLS[-1]
    )


def states(work, workers=1):
    plan = work / "plan.json"
    dropped = json.loads(plan.read_text())["drops"] if plan.exists() else []

    def collect(cell):
        (system, n, kind), method, tol = cell
        tag = key(system, n, kind, method, tol)
        meta = work / (tag + ".json")
        planned = {
            "id": tag,
            "system": system,
            "N": n,
            "basis": kind,
            "method": method,
            "rtol": tol,
        }
        if not meta.exists() and is_dropped(planned, dropped):
            return {
                **planned,
                "status": "dropped before integration by cost gate",
                "states": 0,
                "seconds": 0.0,
            }
        if not meta.exists():
            started = time.perf_counter()
            cmd = [
                sys.executable,
                "-m",
                "benchmarks.pc_mean_field_study",
                str(work),
                "_state",
                system,
                str(n),
                kind,
                method,
                str(tol),
            ]
            try:
                subprocess.run(cmd, check=True, timeout=RUN_LIMIT)
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
                dump(
                    meta,
                    {
                        **planned,
                        "states": 0,
                        "status": type(exc).__name__,
                        "seconds": time.perf_counter() - started,
                    },
                )
        return json.loads(meta.read_text())

    rows = []
    cells = itertools.product(CASES, DRIVERS, TOLS)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(collect, cells):
            rows.append(row)
            print(row["id"], row["status"], row["states"], round(row["seconds"], 2), flush=True)
            dump(work / "states.json", rows)


def input_rows(work, *, dropped=()):
    for row in json.loads((work / "states.json").read_text()):
        if not row["states"] or row["rtol"] is None or is_dropped(row, dropped):
            continue
        path = work / row["file"]
        if sha(path) != row["sha256"]:
            raise ValueError(f"State archive hash mismatch for {row['id']}")
        with np.load(path) as arrays:
            for i, index in enumerate(arrays["indices"]):
                yield {
                    **{k: row[k] for k in ("system", "N", "basis", "method", "rtol")},
                    "id": row["id"] + f"_{index}",
                    "index": int(index),
                    "state": arrays["states"][i],
                    "prev": arrays["previous"][i],
                    "t": float(arrays["times"][i]),
                    "h": float(arrays["h"][i]),
                    "h_prev": float(arrays["h_prev"][i]),
                    "archive": {
                        "sha256": row["sha256"],
                        "host": row.get("provenance", {}).get("host"),
                        "run_id": row.get("provenance", {}).get("run_id"),
                    },
                }


def seconds(action, x, samples=APPLY_SAMPLES):
    action = jax.jit(action)
    jax.block_until_ready(action(x))
    times = []
    for _ in range(samples):
        tick = time.perf_counter()
        jax.block_until_ready(action(x))
        times.append(time.perf_counter() - tick)
    q25, q75 = np.quantile(times, [0.25, 0.75])
    return {"median": float(np.median(times)), "iqr": float(q75 - q25), "samples": samples}


def fov(p, blocks, gh, data, method):
    from moljax.conditioning import numerical_range

    action = partial(p.applied, blocks=blocks, gh=gh, data=data, method=method)
    zero = jnp.zeros(math.prod(p.shape))
    _, vjp = jax.vjp(action, zero)

    def complexify(operator):
        return jax.jit(lambda z: operator(z.real) + 1j * operator(z.imag))

    result = numerical_range(
        complexify(action),
        complexify(lambda z: vjp(z)[0]),
        zero.size,
        n_angles=32,
        max_iters=80,
        n_restarts=2,
    )
    boundary = np.asarray(result.boundary)
    supports = (np.exp(2j * np.pi * np.arange(len(boundary)) / len(boundary)) * boundary).real
    return {
        "sampled_origin_separation": max(0.0, -float(supports.min())),
        "origin_enclosed": result.origin_enclosed,
        "disk_center": [result.center.real, result.center.imag],
        "disk_radius": result.radius,
        "supports_converged": result.supports_converged,
        "supports_corroborated": result.supports_corroborated,
        "max_support_residual": result.max_support_residual,
        "boundary": np.stack([boundary.real, boundary.imag], axis=-1).tolist(),
    }


def step_sizes(row, rho):
    if row["h"] is not None:
        yield "visited", row["h"], row["h"] * rho
    for target in FORCED:
        yield str(target), target / rho, target


def directions(p):
    z = np.random.default_rng(SEED).normal(size=p.shape)
    axes = (0, 1)
    if p.kind == "periodic":
        a, b = [np.fft.fftfreq(n) * n for n in z.shape[:2]]
        mask = a[:, None] ** 2 + b[None, :] ** 2 <= 4**2
        smooth = np.fft.ifftn(np.fft.fftn(z, axes=axes) * mask[..., None], axes=axes).real
    else:
        from scipy.fft import dctn, idctn

        a, b = map(np.arange, z.shape[:2])
        mask = a[:, None] ** 2 + b[None, :] ** 2 <= 4**2
        smooth = idctn(dctn(z, axes=axes, norm="ortho") * mask[..., None], axes=axes, norm="ortho")
    return {"gaussian": jnp.asarray(z.ravel()), "smooth": jnp.asarray(smooth.ravel())}


def measurement_methods(n, basis):
    return [
        m
        for m in mf.METHODS
        if not (n != 64 and m in ("identity", "pointwise_block_jacobi"))
        and not (basis != "periodic" and m == "mean_field_midrange")
    ]


def laptop_apply_cost(system, n, basis):
    """Time one representative prepared operator per (system, N, basis, arm)."""
    env = environment()
    if not is_laptop_environment(env):
        raise RuntimeError("The separate H6 stage needs the pinned laptop environment")
    p = Problem(system, n, basis)
    blocks = p.blocks(p.steady)
    gh = 0.01
    data = mf.prepare(blocks, p.symbol, p.diffusion, gh, kind=p.kind)
    vector = directions(p)["gaussian"].reshape(p.shape)
    matvec = seconds(partial(p.assemble, blocks=blocks, gh=gh), vector)
    records = [
        {
            "system": system,
            "N": n,
            "basis": basis,
            "method": arm,
            "apply": seconds(partial(mf.apply, data=data, method=arm, kind=basis), vector),
            "matvec": matvec,
        }
        for arm in measurement_methods(n, basis)
    ]
    return {"stage": "laptop_apply_cost", "provenance": env, "records": records}


def solve_with_status(action, inverse, preconditioned_action, b):
    if bool(jnp.all(jnp.isfinite(preconditioned_action(b)))):
        stats = mf.right_gmres(action, inverse, b, right_action=preconditioned_action)
    else:
        stats = {
            "iterations": 0,
            "converged": False,
            "breakdown": False,
            "physical_converged": False,
            "physical_relative_residual": None,
            "status": "non-finite preconditioned action",
        }
    for field in ("physical_relative_residual", "final_relative_residual"):
        if stats.get(field) is not None and not math.isfinite(stats[field]):
            stats[field] = None
    stats["classification"] = classification(stats)
    stats["rhs_zero"] = bool(jnp.linalg.norm(b) == 0)
    return stats


def run_cell(p, row, blocks, gh, h, ratio, method, probe=False):
    data = mf.prepare(blocks, p.symbol, p.diffusion, gh, kind=p.kind)
    matvec = partial(p.assemble, blocks=blocks, gh=gh)
    rhs = directions(p)
    rhs["newton"] = p.newton_rhs(row["state"], row["prev"], row["t"], h, ratio, method=method)
    solves = {}
    for name in measurement_methods(p.shape[0], p.kind):
        inverse = partial(mf.apply, data=data, method=name, kind=p.kind)
        act = partial(p.applied, blocks=blocks, gh=gh, data=data, method=name)
        results = {
            label: solve_with_status(
                lambda x: matvec(x.reshape(p.shape)).reshape(-1),
                lambda y: inverse(y.reshape(p.shape)).reshape(-1),
                act,
                b,
            )
            for label, b in rhs.items()
        }
        solves[name] = results
    spatial = spatial_terms(np.asarray(blocks), p.grid.dx, np.asarray(p.diffusion), p.kind)
    inputs = covariates(spatial, gh, p.kind)
    fallback = {"mean_field": int(data[4])}
    if p.kind == "periodic":
        fallback["mean_field_midrange"] = int(data[5])
    result = {
        "solves": solves,
        "fallback_modes": fallback,
        "covariates": inputs,
        "provenance": environment(),
    }
    if row["rtol"] is None:
        # Only the reaction blocks differ between A and P_MF. The diagonal
        # and squared norm of the FD Laplacian come from the spectral trace.
        mean = jnp.mean(blocks, axis=(0, 1))
        diag = np.asarray(p.symbol)
        if p.kind == "periodic":
            diag = np.concatenate((diag, diag[:, 1:-1]), axis=1)
        modal = np.eye(2)[None, None, :, :] - gh * (
            diag[..., None, None] * np.diag(p.diffusion) + np.asarray(mean)
        )
        fluct = gh * math.sqrt(
            np.linalg.norm(np.asarray(blocks - mean)) ** 2
            + fallback["mean_field"] * np.linalg.norm(np.asarray(mean)) ** 2
        )
        result["relative_frobenius_defect"] = float(
            fluct / math.hypot(np.linalg.norm(modal), fluct)
        )
    if probe:
        result["fov"] = {
            name: fov(p, blocks, gh, data, name) for name in ("fft_diffusion", "mean_field")
        }
    return result


def group_states(work, *, dropped=()):
    rows = sorted(
        input_rows(work, dropped=dropped), key=lambda r: (r["system"], r["N"], r["basis"], r["id"])
    )
    grouped = {
        case: list(values)
        for case, values in itertools.groupby(rows, lambda r: (r["system"], r["N"], r["basis"]))
    }
    for case in CASES:
        if list(case[:2]) in dropped:
            continue
        p = Problem(*case)
        samples = grouped.get(case, [])
        for method in DRIVERS:
            samples.append(
                {
                    "system": case[0],
                    "N": case[1],
                    "basis": case[2],
                    "method": method,
                    "rtol": None,
                    "id": f"{case[0]}_{case[1]}_{case[2]}_{method}_steady",
                    "state": p.steady,
                    "prev": p.steady,
                    "t": 0.0,
                    "h": None,
                    "h_prev": None,
                }
            )
        yield p, samples


def budget_plan(state_rows, estimates, env):
    """Price the calibrated subtotal without assuming a cost on unpriced grids."""

    def price(dropped):
        state_count = {
            f"{system}/{n}/{kind}": 0 for system, n, kind in CASES if [system, n] not in dropped
        }
        for row in state_rows:
            if not is_dropped(row, dropped):
                tag = f"{row['system']}/{row['N']}/{row['basis']}"
                state_count[tag] += row["states"]
        return float(
            sum(
                (6 * count + 10)
                * (estimates[tag]["low_seconds"] + estimates[tag]["high_seconds"])
                / 2
                for tag, count in state_count.items()
                if tag in estimates
            )
        )

    dropped = []
    projections = [price(dropped)]
    for removal in (["gray_scott", 128], ["tight", 0]):
        if projections[-1] > MEASURE_LIMIT:
            dropped.append(removal)
            projections.append(price(dropped))
    unpriced = [
        f"{system}/{n}/{kind}"
        for system, n, kind in CASES
        if f"{system}/{n}/{kind}" not in estimates and [system, n] not in dropped
    ]
    return {
        "predicted_seconds": projections,
        "drops": dropped,
        "unpriced_grids": unpriced,
        "forecast": "mean of low and high pilot durations per step cell; FoV not priced",
        "state_groups": state_rows,
        "pricing": estimates,
        "environment": env,
    }


def measure(work):
    out = work / "measurements.jsonl"
    completed = {(row["id"], row["step"]): row for row in read_log(out)}
    pricing = work / "pricing.json"
    state_rows = json.loads((work / "states.json").read_text())
    estimates = json.loads(pricing.read_text()) if pricing.exists() else {}
    env = environment()
    plan = budget_plan(state_rows, estimates, env)
    previous_plan = work / "plan.json"
    if previous_plan.exists():
        initial_gate = json.loads(previous_plan.read_text()).get("initial_gate")
    else:
        initial_gate = None
    if plan["predicted_seconds"][-1] <= MEASURE_LIMIT:
        for p, samples in group_states(work, dropped=plan["drops"]):
            relevant = [row for row in samples if row["rtol"] == TOLS[0]]
            row = relevant[len(relevant) // 2] if relevant else samples[0]
            tag = f"{row['system']}/{row['N']}/{row['basis']}"
            if tag in estimates:
                continue
            blocks = p.blocks(row["state"])
            rho = descriptors(blocks)["rho_mean"]
            tick = time.perf_counter()
            run_cell(p, row, blocks, 0.5 * 0.1 / rho, 0.1 / rho, 1.0, "cn")
            low = time.perf_counter() - tick
            tick = time.perf_counter()
            run_cell(p, row, blocks, 0.5 * 10 / rho, 10 / rho, 1.0, "cn")
            high = time.perf_counter() - tick
            estimates[tag] = {"low_seconds": low, "high_seconds": high, "state_id": row["id"]}
            print(tag, estimates[tag], flush=True)
            dump(pricing, estimates)
            plan = budget_plan(state_rows, estimates, env)
            if plan["predicted_seconds"][-1] > MEASURE_LIMIT:
                break

    if initial_gate is None:
        initial_gate = {
            "predicted_seconds": plan["predicted_seconds"],
            "unpriced_grids": plan["unpriced_grids"],
            "states_priced": [row["id"] for row in state_rows if row["states"]],
        }
    plan["initial_gate"] = initial_gate
    print(
        "Predicted measurement seconds",
        plan["predicted_seconds"],
        "drops",
        plan["drops"],
        "unpriced grids",
        plan["unpriced_grids"],
        flush=True,
    )
    if plan["predicted_seconds"][-1] > MEASURE_LIMIT:
        dump(work / "plan.json", {**plan, "status": "projection exceeds cap"})
        return
    if plan["unpriced_grids"]:
        raise RuntimeError(
            "The estimated subtotal is under the cap, but not every grid is calibrated"
        )
    dump(work / "plan.json", {**plan, "status": "running"})
    dropped = plan["drops"]
    past_seconds = sum(row["wall_seconds"] for row in completed.values())
    tick = time.perf_counter()
    # Select the largest inhomogeneity across grids, tolerances and drivers.
    maxima = {}
    for p, samples in group_states(work, dropped=dropped):
        for row in samples:
            if row["rtol"] is None:
                continue
            desc = descriptors(p.blocks(row["state"]))
            sel = (row["system"], row["basis"])
            score = desc["relative_fluctuation"]
            if score > maxima.get(sel, (-1, ""))[0]:
                maxima[sel] = (score, row["id"])

    for p, samples in group_states(work, dropped=dropped):
        for row in samples:
            blocks = p.blocks(row["state"])
            desc = descriptors(blocks)
            method = "cn" if row.get("index") == 1 else row["method"]
            ratio = row["h"] / row["h_prev"] if method == "bdf2" and row["h_prev"] else 1.0
            gamma = 0.5 if method == "cn" else 1 / bdf2_alpha0(ratio, 1.0)
            tag = row["id"]
            sel = (row["system"], row["basis"])
            homogeneous_fov = (
                row["rtol"] is None
                and row["method"] == "cn"
                and tag.split("_")[1] == maxima.get(sel, (None, "_0_"))[1].split("_")[1]
            )
            chosen_fov = homogeneous_fov or tag == maxima.get(sel, (0, None))[1]
            for label, h, scaled_h in step_sizes(row, desc["rho_mean"]):
                if (tag, label) in completed:
                    continue
                if past_seconds + time.perf_counter() - tick >= MEASURE_LIMIT:
                    dump(work / "plan.json", {**plan, "status": "runtime cap reached"})
                    return
                cell_start = time.perf_counter()
                result = run_cell(
                    p,
                    row,
                    blocks,
                    gamma * h,
                    h,
                    ratio,
                    method,
                    chosen_fov and label in ("1.0", "3.0"),
                )
                meta = {k: v for k, v in row.items() if k not in ("state", "prev")}
                log(
                    out,
                    {
                        **meta,
                        **desc,
                        **result,
                        "step": label,
                        "tested_h": h,
                        "h_rho": scaled_h,
                        "gamma": gamma,
                        "effective_method": method,
                        "wall_seconds": time.perf_counter() - cell_start,
                    },
                )
            print("Measured", tag, flush=True)
    dump(work / "plan.json", {**plan, "status": "complete"})


def homogeneous_archive(work, system, n, kind):
    p = Problem(system, n, kind)
    tag = key(system, n, kind, "homogeneous", 0.0)
    path = work / (tag + ".npz")
    np.savez_compressed(
        path,
        states=np.asarray(p.steady)[None, ...],
        indices=[0],
        times=[0.0],
        h=[0.0],
        h_prev=[0.0],
    )
    dump(
        work / (tag + ".json"),
        {
            "id": tag,
            "system": system,
            "N": n,
            "basis": kind,
            "rtol": None,
            "method": "homogeneous",
            "states": 1,
            "status": int(StatusCode.SUCCESS),
            "accepted": 0,
            "rejected": 0,
            "file": path.name,
            "sha256": sha(path),
            "seconds": 0.0,
            "cpu_seconds": 0.0,
            "passes": [],
            "t_final": 0.0,
            "provenance": environment(),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work_dir", type=Path)
    parser.add_argument(
        "command",
        choices=("states", "measure", "summarize", "_state", "_runner", "laptop-apply-cost"),
    )
    parser.add_argument("cell", nargs="*")
    parser.add_argument(
        "--workers", type=int, default=1, help="parallel trajectory workers (states only)"
    )
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    if args.command == "summarize":
        from benchmarks.pc_mean_field_analysis import summarize

        summarize(args.work_dir, ROOT / "benchmarks" / "results")
    elif args.command == "states":
        parser.error("local trajectory production is on HOLD; use the authorised runner stage")
    elif args.command == "laptop-apply-cost":
        system, n, basis = args.cell
        if int(n) != 8:
            parser.error("production laptop apply-cost timing is on HOLD")
        dump(
            args.work_dir / "laptop_apply_cost_smoke.json", laptop_apply_cost(system, int(n), basis)
        )
    elif args.command == "_runner":
        if os.environ.get("GITHUB_ACTIONS") != "true":
            parser.error("runner trajectories require GitHub Actions")
        environment()
        system, n, kind, method, tol = args.cell
        if method == "homogeneous":
            homogeneous_archive(args.work_dir, system, int(n), kind)
        else:
            state_worker(args.work_dir, system, int(n), kind, method, float(tol), runner=True)
    elif args.command == "_state":
        environment()
        system, n, kind, method, tol = args.cell
        state_worker(args.work_dir, system, int(n), kind, method, float(tol))
    else:
        parser.error("registered measurement is on HOLD; only state generation is authorised")


if __name__ == "__main__":
    main()
