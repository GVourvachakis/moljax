"""Replay the Newton-level ghost-row protocol on the archived attempts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from importlib.metadata import version
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from benchmarks import gmres_basis_growth_gpu as gpu
from benchmarks import pc_p0_krylov_flags as p0
from moljax.core import newton_krylov as nk
from moljax.core import stepping as st
from moljax.core.state import scaled_error_norm

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks/results"
PROTOCOL = RESULTS / "ghost_newton/GHOST_NEWTON_REPLAY_PROTOCOL.md"
PROTOCOL_SHA = "dd4f6d1a2ee4fd3a603b9f55422674382eadcf96faa327448b259b8d3177a03f"
AMENDMENT = RESULTS / "ghost_newton/GHOST_NEWTON_REPLAY_AMENDMENT_G1.md"
AMENDMENT_SHA = "730cbef03bf38d1f10fabf7d3a918fb3c24b601e1d9d5176b67360be177724cb"
EPS64 = 2 ** -52
PRICE_LIMIT_SECONDS = 6 * 3600
ARMS = ("N0", "N1", "N2", "N3")
SETTINGS = {"K0": nk.NKParams(), "K1": nk.NKParams()._replace(restart=50)}
TARGETS = (0.5, 1.0, 2.0)


def read(path):
    return json.loads(path.read_text())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(*args):
    return subprocess.check_output(("git", "-C", str(ROOT), *args))


def verify_core(commit):
    """Check all imported core modules against the archived source blobs."""
    for name, module in tuple(sys.modules.items()):
        if not name.startswith("moljax.core"):
            continue
        path = getattr(module, "__file__", None)
        if path is None:
            continue
        path = Path(path)
        key = name.replace(".", "/") + ("/__init__.py" if path.name == "__init__.py" else ".py")
        if sha(path.read_bytes()) != sha(git("show", f"{commit}:{key}")):
            raise ValueError(f"{name} does not match {commit}")


def provenance():
    versions = {name: version(name) for name in ("jax", "jaxlib", "numpy", "scipy")}
    versions["python"] = ".".join(map(str, sys.version_info[:3]))
    archive = read(RESULTS / "ghost_matched/ghost_matched.json")["provenance"]
    if (versions != archive["versions"] or sha(PROTOCOL.read_bytes()) != PROTOCOL_SHA
            or sha(AMENDMENT.read_bytes()) != AMENDMENT_SHA):
        raise ValueError("The package stack or registered protocol differs")
    return dict(
        commit=git("rev-parse", "HEAD").decode().strip(),
        script_sha256=sha(Path(__file__).read_bytes()), protocol_sha256=PROTOCOL_SHA,
        amendment_sha256=AMENDMENT_SHA,
        versions=versions, cpu_model="laptop CPU (AMD Ryzen 7 5800H)",
        recording_commit="6cbc061", measurement_commit="c5f180e",
    )


def ghost_zero(state, grid):
    return {name: jnp.zeros_like(field).at[grid.interior_slice].set(field[grid.interior_slice])
            for name, field in state.items()}


def interior(state, grid):
    return {name: field[grid.interior_slice] for name, field in state.items()}


def ghost_values(state, grid):
    flat, _ = ravel_pytree(state)
    mask, _ = ravel_pytree(ghost_zero(jax.tree.map(lambda x: jnp.ones_like(x, dtype=bool), state), grid))
    return np.asarray(flat)[~np.asarray(mask)]


def ghost_extrema(state, grid):
    """Measure only ghost entries, retaining both magnitude and sign."""
    masks = ghost_zero(jax.tree.map(lambda x: jnp.ones_like(x, dtype=bool), state), grid)
    flat, _ = ravel_pytree(state)
    mask, _ = ravel_pytree(masks)
    return {
        "ghost_maximum": jnp.max(jnp.where(mask, -jnp.inf, jnp.abs(flat))),
        "ghost_signed_maximum": jnp.max(jnp.where(mask, -jnp.inf, flat)),
        "signed_by_field": {
            field: {
                "minimum": jnp.min(jnp.where(masks[field], jnp.inf, array)),
                "maximum": jnp.max(jnp.where(masks[field], -jnp.inf, array)),
            }
            for field, array in state.items()
        },
    }


def split_norms(state, grid):
    flat = np.asarray(ravel_pytree(state)[0])
    selected = np.asarray(ravel_pytree(interior(state, grid))[0])
    return dict(padded=float(np.linalg.norm(flat)), interior=float(np.linalg.norm(selected)),
                ghost=float(np.linalg.norm(ghost_values(state, grid))))


def norm(state):
    return float(np.linalg.norm(np.asarray(ravel_pytree(state)[0])))


def norm_distance(actual, expected, grid, scale):
    parts = split_norms(jax.tree.map(lambda a, b: np.asarray(a) - np.asarray(b), actual, expected), grid)
    distance = parts["padded"]
    ratio = distance / (EPS64 * scale) if scale else (0.0 if distance == 0 else float("inf"))
    return dict(distance=distance, interior=parts["interior"], ghost=parts["ghost"],
                scale=scale, distance_over_eps_scale=ratio, passed=distance <= 4 * EPS64 * scale)


def loading_identity(case, attempt, archived, row, source):
    expected = case, attempt, archived["cohort"], row["stage"], row["h"], row["t"]
    observed = tuple(source[name] for name in ("case", "attempt", "cohort", "stage", "h", "t"))
    if row["id"] != attempt or observed != expected or not source["matches"]:
        raise ValueError(f"Replay identifier mismatch in {case}, attempt {attempt}")


def loading_distances(problem, stage, role, args, start, stored, rhs, rebuilt, laplace_bound):
    y, previous, t, h, h_prev = args
    grid = problem.grid
    spec = system(problem, stage, role, args, "N0")

    def rhs_scale(value, time, step):
        reaction = problem.model.rhs(value, time)
        return (abs(step) * float(np.linalg.norm(ghost_values(reaction, grid)))
                + abs(step) * laplace_bound * norm(interior(value, grid)))

    if stage == "bdf2" and role == "primary":
        omega = float(h / h_prev)
        s0 = (1 + omega) * norm(y) + omega * norm(previous)
    else:
        s0 = (norm(y) + float(h) * norm(problem.model.rhs(y, t))
              + float(h) * laplace_bound * norm(interior(y, grid)))
    s1 = sum(norm(term) for term in spec.terms(stored))
    if role == "primary" and stage != "bdf2":
        s1 += rhs_scale(stored, t + h, float(h) / 2) + rhs_scale(y, t, float(h) / 2)
    else:
        s1 += rhs_scale(stored, t + h, float(h))
    return dict(start=norm_distance(start, stored, grid, s0),
                rhs=norm_distance(rhs, rebuilt, grid, s1))


class ZeroGhostRHS:
    def __init__(self, model):
        self.model = model

    def __getattr__(self, name):
        return getattr(self.model, name)

    def rhs(self, state, time):
        return ghost_zero(self.model.rhs(state, time), self.model.grid)


@dataclass
class System:
    residual: object
    start: dict
    terms: object
    precondition_dt: object
    precondition_scale: object


def system(problem, stage, role, args, arm):
    y, previous, t, h, h_prev = args
    model = ZeroGhostRHS(problem.model) if arm == "N3" else problem.model
    if arm == "N3":
        previous = {
            name: y[name].at[problem.grid.interior_slice].set(field[problem.grid.interior_slice])
            for name, field in previous.items()
        }
    if stage == "bdf2" and role == "primary":
        alpha = nk.bdf2_alpha0(h, h_prev)
        residual = nk.create_bdf2_residual(model, y, previous, t + h, h, h_prev)
        start = st._bdf2_predictor(model, y, previous, h, h_prev)

        def terms(candidate):
            w = h / h_prev
            return (
                jax.tree.map(lambda x: alpha * x, candidate),
                jax.tree.map(lambda x: -(1 + w) * x, y),
                jax.tree.map(lambda x: (w ** 2 / (1 + w)) * x, previous),
            )
        dt = h / alpha
    else:
        cn = role == "primary"
        alpha, dt = 1.0, h / 2 if cn else h
        residual = nk.create_implicit_residual(model, y, t + h, h, "cn" if cn else "be")
        start = st._newton_start(model, y, t, h)

        def terms(candidate):
            return candidate, jax.tree.map(jnp.negative, y)
    if arm == "N2":
        base_residual = residual
        def residual(value):
            return ghost_zero(base_residual(value), problem.grid)
    return System(residual, start, terms, dt, 1 / alpha)


def configured_norm(unravel, grid, arm):
    if arm not in {"N1", "N2"}:
        return jnp.linalg.norm

    def norm(flat):
        value, _ = ravel_pytree(interior(unravel(flat), grid))
        return jnp.linalg.norm(value)

    return norm


def tracked_solver(norm, capture=None):
    """Use core's Newton and GMRES arithmetic, with extra counters in the carry."""
    gmres = gpu.clone(nk._gmres_solve, (
        ("x, _, _, iters, _ = lax.while_loop", "x, _, _, iters, cycles = lax.while_loop"),
        ("return x, iters", "return x, iters, iters + 1 + cycles"),
    ))
    edits = [
        ("        stagnated: jnp.ndarray", "        stagnated: jnp.ndarray\n        jvps: jnp.ndarray\n        trials: jnp.ndarray"),
        ("dx_flat, lin_iters = _gmres_solve", "dx_flat, lin_iters, jvps = _gmres_solve"),
        ("return lax.cond(accepted, lambda: carry, try_candidate), None",
         "return lax.cond(accepted, lambda: carry, try_candidate), ~accepted"),
        ("        if nk_params.max_backtrack == 0:",
         "        trials = jnp.array(0, jnp.int32)\n        if nk_params.max_backtrack == 0:"),
        ("r_bt_norm, accepted, best_x_flat, best_r_norm), _ = lax.scan",
         "r_bt_norm, accepted, best_x_flat, best_r_norm), tried = lax.scan"),
        ("            x_final_flat = lax.cond(accepted,",
         "            trials = jnp.sum(tried, dtype=jnp.int32)\n            x_final_flat = lax.cond(accepted,"),
        ("            stagnated=stagnated\n",
         "            stagnated=stagnated, jvps=state.jvps + jvps, trials=state.trials + trials\n"),
        ("        stagnated=jnp.array(False)\n",
         "        stagnated=jnp.array(False), jvps=jnp.int32(0), trials=jnp.int32(0)\n"),
        ("return NKResult(solution=solution, stats=stats)",
         "return NKResult(solution=solution, stats=stats), final_state.jvps, final_state.trials, final_state.stagnated"),
    ]
    edits += [(f"jnp.linalg.norm({name})", f"trial_norm({name})")
              for name in ("r_flat", "r_new_flat", "r_final_flat", "r0_flat")]
    if capture is not None:
        edits.append(("    # Run Newton iteration",
                      "    jax.debug.callback(capture, -r0_flat, ordered=True)\n    # Run Newton iteration"))
    return gpu.clone(nk.newton_krylov_solve, edits, _gmres_solve=gmres, trial_norm=norm, capture=capture)


def solve(problem, spec, args, params, arm, *, capture=None, reference=False):
    model, grid = problem.model, problem.grid
    residual, start = spec.residual, spec.start
    if reference:
        padded_residual = residual
        def residual(value):
            padded = {name: spec.start[name].at[grid.interior_slice].set(field)
                      for name, field in value.items()}
            return interior(padded_residual(padded), grid)
        start = interior(start, grid)
    _, unravel = ravel_pytree(start)
    solver = tracked_solver(configured_norm(unravel, grid, arm), capture)
    return solver(residual, start, grid, model.params, problem.preconditioner, params,
                  dt=args[3], precond_dt=spec.precondition_dt, precond_scale=spec.precondition_scale)


def relative_change(reference, other):
    difference = float(np.linalg.norm(other - reference))
    scale = float(np.linalg.norm(reference))
    return difference / scale if scale else (0.0 if difference == 0 else float("inf"))


def structure(problem, stage, role, args, rng):
    n0 = system(problem, stage, role, args, "N0")
    n3 = system(problem, stage, role, args, "N3")
    grid = problem.grid
    flat, unpack = ravel_pytree(n0.start)
    mask, _ = ravel_pytree(ghost_zero(jax.tree.map(lambda x: jnp.ones_like(x, dtype=bool), n0.start), grid))
    indexes = np.asarray(mask)
    perturbation = rng.standard_normal(np.count_nonzero(~indexes))
    perturbation *= np.linalg.norm(flat) / np.linalg.norm(perturbation)
    changed = unpack(flat.at[~indexes].add(perturbation))
    first, _ = ravel_pytree(interior(n0.residual(n0.start), grid))
    second, _ = ravel_pytree(interior(n0.residual(changed), grid))
    change = relative_change(np.asarray(first), np.asarray(second))

    flat, unpack = ravel_pytree(n3.start)
    perturbation = rng.standard_normal(np.count_nonzero(indexes))
    perturbation *= 0.01 * np.linalg.norm(flat[indexes]) / np.linalg.norm(perturbation)
    rows = []
    for candidate in (n3.start, unpack(flat.at[indexes].add(perturbation))):
        terms = [ghost_values(term, grid) for term in n3.terms(candidate)]
        difference = float(np.linalg.norm(ghost_values(n3.residual(candidate), grid) - np.add.reduce(terms)))
        tolerance = 16 * np.finfo(np.float64).eps * sum(float(np.linalg.norm(term)) for term in terms)
        rows.append(dict(difference=difference, tolerance=tolerance, passed=difference <= tolerance))
    return dict(n0_relative_change=change, n3=rows, passed=change <= 1e-13 and all(row["passed"] for row in rows))


def inputs(stage_a, history, journal):
    stage = read(stage_a)
    if sha(stage_a.read_bytes()) != p0.STAGE_A_SHA:
        raise ValueError("Wrong Stage A")
    archive = read(RESULTS / "pc_p0/attribution/attribution.json")["systems"]
    chosen = sorted({(row["case"], row["attempt"]) for row in archive})
    chosen_set = set(chosen)
    archived = {(row["trajectory"], row["attempt"]): row for row in stage["attempts"]
                if row["arm"] == "A0" and (row["trajectory"], row["attempt"]) in chosen_set}
    files, samples = {}, {}
    for case in sorted({case for case, _ in chosen}):
        directory = history / f"pc-m2-trajectory-{case}"
        for line in (directory / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            if sha((directory / name.lstrip("*")).read_bytes()) != digest:
                raise ValueError(f"Archive digest mismatch for {case}")
        for sample in p0.load_samples(directory, {attempt for key, attempt in chosen if key == case}):
            attempt = sample["record"]["id"]
            key = case, attempt
            path = journal / f"replay-{p0.key_for(*key)}.json"
            source = read(path)
            row = sample["record"]
            loading_identity(case, attempt, archived[key], row, source)
            samples[key], files[key] = sample, path.with_suffix(".npz")
    if len(chosen_set) != 40 or set(samples) != chosen_set or set(archived) != chosen_set:
        raise ValueError("Sample inventory differs from the 40 selected attempts")
    first = {(row["case"], row["attempt"], row["role"]) for row in archive if row["iteration"] == 1}
    predictor = {(row["case"], row["attempt"], row["role"]) for row in archive if row["predictor"]}
    if len(first) != 71 or len(predictor) != 3:
        raise ValueError("Frozen systems differ from the registration")
    return chosen, samples, files, archived, first, predictor


def metadata(case, attempt, row):
    return dict(case=case, attempt=attempt, stage=row["stage"], method=case.split("_")[3],
                rtol=float(case.split("_")[4]), cohort=row["cohort"],
                t=row["t"], h=row["h"], h_prev=row["h_prev"])


def load_gate(data, problems):
    chosen, samples, files, archived, first, predictors = data
    checks, mismatches, without_first = [], [], []
    for case, attempt in chosen:
        key = case, attempt
        sample = samples[key]
        stage = sample["record"]["stage"]
        problem = problems[case.split("_")[3]]
        args = p0.replay_args(problem, sample)
        found = {role: [] for role in p0.ROLES}

        def capture(role):
            def save(rhs):
                found[role].append(np.asarray(rhs))
            return save

        callbacks = {role: capture(role) for role in p0.ROLES}

        @jax.jit
        def pair(step):
            order = ("auxiliary", "primary") if stage == "bdf2_startup" else p0.ROLES
            results = {}
            for role in order:
                spec = system(problem, stage, role, step, "N0")
                result, *_ = solve(problem, spec, step, SETTINGS["K0"], "N0", capture=callbacks[role])
                results[role] = (result.stats, spec.start)
            return results

        outcomes = jax.block_until_ready(pair(args))
        jax.effects_barrier()
        for role in p0.ROLES:
            full_key = *key, role
            identity = dict(case=case, attempt=attempt, role=role)
            result, start = outcomes[role]
            old = archived[key][role]
            stats = dict(converged=bool(result.converged), newton_iters=int(result.newton_iters))
            expected = {name: old[name] for name in stats}
            if stats != expected:
                mismatches.append(identity | dict(recorded=expected, observed=stats))
            if full_key not in first:
                without_first.append(identity | dict(predictor_only=full_key in predictors))
            else:
                with np.load(files[key], allow_pickle=False) as archive:
                    x = jnp.asarray(archive[f"{role}_1_iterate"])
                evaluate, _, _ = p0.linear_system(problem, stage, role, args, x)
                rebuilt = -np.asarray(jax.jit(evaluate)(x))
                _, unravel = ravel_pytree(start)
                rhs = found[role][0] if found[role] else np.full_like(rebuilt, np.inf)
                distances = loading_distances(
                    problem, stage, role, args, start, unravel(x), unravel(rhs), unravel(rebuilt), 1_310_720
                )
                checks.append(identity | distances | {
                    "passed": all(check["passed"] for check in distances.values())
                })
        jax.clear_caches()
    return dict(passed=len(checks) == 71 and all(r["passed"] for r in checks),
                checks=checks, mismatches=mismatches, without_first=without_first)


def perturb_state(state, rng):
    return {
        name: jnp.asarray(np.asarray(state[name]) * (1 + EPS64 * rng.integers(-1, 2, state[name].shape)))
        for name in sorted(state)
    }


def realize(args, stage, attempt_index, number):
    if number == 0:
        return args
    y, previous, *time = args
    rng = np.random.default_rng([20261225, attempt_index, number])
    return (perturb_state(y, rng),
            perturb_state(previous, rng) if stage == "bdf2" else previous, *time)


def ghost_growth(arm, number):
    from benchmarks.pc_c1_problem import Problem

    baseline = Problem(64, 42)
    model = ZeroGhostRHS(baseline.model) if arm == "N3" else baseline.model
    y0 = baseline.y0 if number == 0 else perturb_state(
        baseline.y0, np.random.default_rng([20261225, 1000, number])
    )
    points = {}
    failures = 0

    def observe(accepted, converged, t, extrema):
        nonlocal failures
        if not bool(accepted):
            failures += not bool(converged)
            return
        for target in TARGETS:
            if target not in points and float(t) >= target:
                points[target] = dict(t=float(t), **jax.tree.map(float, extrema))

    def observe_step(accepted, converged, state):
        jax.debug.callback(observe, accepted, converged, state.t,
                           ghost_extrema(state.y, model.grid), ordered=True)

    build = gpu.clone(st._build_adaptive_driver, ((
        "            return new_state", "            observe_step(accept, nk_stats.converged, new_state)\n            return new_state"
    ),), observe_step=observe_step)
    run = build(model, st.IntegratorType.CN, 2_000_000, 2_000_000, st.CFLParams(), baseline_cell_pid(),
                baseline.preconditioner, SETTINGS["K0"], st._DEFAULT_MAX_REJECTIONS_PER_STEP)
    output = jax.block_until_ready(run(y0, 0.0, 2.0, 0.01))
    jax.effects_barrier()
    return dict(status=int(output.status), final_time=float(output.t_final),
                attempts=int(output.n_accepted + output.n_rejected), acceptances=int(output.n_accepted),
                solver_failure_rejections=failures, measurements={str(t): points.get(t) for t in TARGETS}), (
                    interior(output.y_final, model.grid) if float(output.t_final) == 2.0 else None)


def baseline_cell_pid():
    from benchmarks.pc_c1_problem import Cell

    return Cell(64, "cn", 1e-4).pid()


def correct_growth(output, meta):
    source = RESULTS / "ghost_newton/ghost_newton.json"
    archive = read(source)
    original = archive["ghost_growth"]["realizations"]
    corrected = {"provenance": meta, "original_sha256": sha(source.read_bytes()), "runs": []}
    report = output / "ghost_growth_correction.json"
    for row in original:
        for arm in ("N0", "N3"):
            number = row["realization"]
            replay, _ = ghost_growth(arm, number)
            saved = row[arm]
            counters = ("attempts", "acceptances", "solver_failure_rejections")
            saved_counts = {key: saved[key] for key in counters}
            mismatches = [key for key in counters if saved[key] != replay[key]]
            differences = {}
            failures = []
            for target, values in saved["measurements"].items():
                new = replay["measurements"][target]
                if values is None or new is None:
                    failures.append(f"signed maximum at {target}")
                    continue
                before, after = values["ghost_maximum"], new["ghost_signed_maximum"]
                if not math.isclose(before, after, rel_tol=1e-6):
                    failures.append(f"signed maximum at {target}")
                if before != after:
                    differences[target] = {"recorded": before, "replayed": after}
            if replay["status"] != saved["status"] or replay["final_time"] != saved["final_time"]:
                failures.append("completion")
            corrected["runs"].append({"arm": arm, "realization": number, **replay, "recorded_counts": saved_counts,
                                      "count_differences": mismatches, "signed_maximum_differences": differences,
                                      "failed_checks": failures})
            p0.dump(report, p0.clean_numbers(corrected))
            print(f"{arm} realization {number}: {'mismatch ' + ', '.join(failures) if failures else 'verified'}",
                  flush=True)
            if failures:
                return 1
            jax.clear_caches()
    totals = defaultdict(list)
    for row in archive["attempts"]:
        totals[row["setting"], row["arm"], row["realization"]].append(row["jvps"])
    corrected["recorded_total_jvps"] = [
        {"setting": setting, "arm": arm, "realization": number, "attempts": len(values), "jvps": sum(values)}
        for (setting, arm, number), values in sorted(totals.items())
    ]
    if any(row["attempts"] != 40 for row in corrected["recorded_total_jvps"]):
        raise ValueError("The archived JVP totals require 40 attempts in every group")
    p0.dump(report, p0.clean_numbers(corrected))
    changed = [row for row in corrected["runs"] if row["count_differences"] or row["signed_maximum_differences"]]
    lines = [
        "# Ghost-growth correction", "",
        "The original growth table used the largest signed ghost value. The `v` entries",
        "with the largest magnitude were negative. The corrected measure is the largest",
        "absolute ghost value across both fields. The original measurements are retained",
        "in `ghost_newton.json`. Its per-attempt `ghost_maximum` is signed and",
        "`saved_ghost_size` is absolute. No gate, decision or acceptance count uses the affected values.",
        "",
    ]
    if changed:
        lines += [
            "The rerun reproduced the signed maxima to a relative tolerance of 1e-6.",
            "The original counts remain in the archive. The pairs below show recorded and replayed",
            "attempts, acceptances and solver-failure rejections for each affected run.", "",
            "| Arm | Realization | Recorded counts | Replayed counts |",
            "| --- | ---: | --- | --- |",
        ]
        for row in changed:
            recorded = tuple(row["recorded_counts"].values())
            replayed = tuple(row[key] for key in row["recorded_counts"])
            lines.append(f'| {row["arm"]} | {row["realization"]} | {recorded} | {replayed} |')
        lines.append("")
    else:
        lines += [
            "The rerun exactly reproduced the recorded attempts, acceptances, solver-failure",
            "rejections and signed maxima for both arms in all five realizations.", "",
        ]
    lines += [
        "| Arm | Realization | Target | Observed time | Largest absolute | u min | u max | v min | v max |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in corrected["runs"]:
        for target, values in row["measurements"].items():
            u, v = (values["signed_by_field"][field] for field in ("u", "v"))
            fields = (
                row["arm"], row["realization"], target, values["t"], values["ghost_maximum"],
                u["minimum"], u["maximum"], v["minimum"], v["maximum"],
            )
            lines.append("| " + " | ".join(map(str, fields)) + " |")
    lines += [
        "", "## JVP totals from the original Newton replay", "",
        "| Setting | Arm | Realization | Attempts | Total JVPs |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in corrected["recorded_total_jvps"]:
        values = (row["setting"], row["arm"], row["realization"], row["attempts"], row["jvps"])
        lines.append("| " + " | ".join(map(str, values)) + " |")
    (output / "GHOST_GROWTH_CORRECTION.md").write_text("\n".join(lines) + "\n")
    return 0


def attempt_measurements(problem, ident, args, index, realizations):
    begun = perf_counter()
    extra_seconds = 0.0
    ref_params = nk.NKParams()._replace(newton_tol=1e-12, krylov_tol=1e-12, max_krylov_iters=1000, restart=1000)
    grid = problem.grid
    rtol = ident["rtol"]
    reference = {}
    for role in p0.ROLES:
        def run_reference(step):
            spec = system(problem, ident["stage"], role, step, "N0")
            return solve(problem, spec, step, ref_params, "N0", reference=True)
        result, *_ = jax.jit(run_reference)(args)
        norm = float(result.stats.final_res_norm)
        reference[role] = (result.solution if np.isfinite(norm) and norm < 1e-9 else None, norm)
        jax.clear_caches()
    rows = []
    steps = [realize(args, ident["stage"], index, number) for number in realizations]
    for arm, setting in product(ARMS, SETTINGS):
        @jax.jit
        def run_arm(step):
            stage = ident["stage"]
            order = ("auxiliary", "primary") if stage == "bdf2_startup" else p0.ROLES
            results = {}
            for role in order:
                spec = system(problem, stage, role, step, arm)
                result, jvps, trials, stagnated = solve(problem, spec, step, SETTINGS[setting], arm)
                first = spec.residual(spec.start) if arm == "N0" else None
                results[role] = (result, jvps, trials, stagnated, first, spec.residual(result.solution))
            return results

        for number, step in zip(realizations, steps, strict=True):
            realization_start = perf_counter()
            solves, states = {}, {}
            results = jax.block_until_ready(run_arm(step))
            stored_ghost_size = float(np.max(np.abs(ghost_values(step[0], grid))))
            for role in p0.ROLES:
                result, jvps, trials, stagnated, first, residual = results[role]
                returned = result.solution
                last = split_norms(residual, grid)
                ref, ref_norm = reference[role]
                error = None
                finite = bool(st.is_finite(returned))
                if ref is not None and finite:
                    ref_padded = {name: field.at[grid.interior_slice].set(ref[name])
                                  for name, field in returned.items()}
                    error = float(scaled_error_norm(st.tree_sub(returned, ref_padded),
                                                    returned, grid, 0.01 * rtol, rtol))
                solves[role] = dict(
                    converged=bool(result.stats.converged), finite=finite,
                    newton_iterations=int(result.stats.newton_iters), arnoldi_iterations=int(result.stats.lin_iters),
                    jvps=int(jvps), candidates=int(trials), stagnated=bool(stagnated),
                    padded_residual=last["padded"], interior_residual=last["interior"],
                    ghost_maximum=float(np.max(np.abs(ghost_values(returned, grid)))),
                    reference_residual=ref_norm, wrms_error=error,
                )
                if arm == "N0":
                    solves[role].update(first_residual=split_norms(first, grid), last_residual=last,
                                        saved_ghost_size=stored_ghost_size,
                                        saved_ghost_epsilon64=EPS64 * stored_ghost_size)
                states[role] = returned
            primary, auxiliary = (states[role] for role in p0.ROLES)
            ratio = float(jnp.maximum(scaled_error_norm(st.tree_sub(primary, auxiliary),
                                                        primary, grid, 0.01 * rtol, rtol), 1e-10))
            rows.append(ident | dict(arm=arm, setting=setting, realization=number, solves=solves, ratio=ratio,
                                     jvps=sum(s["jvps"] for s in solves.values()),
                                     accepted=ratio <= 1 and all(s["converged"] and s["finite"]
                                                                for s in solves.values())))
            if number >= 3:
                extra_seconds += perf_counter() - realization_start
        jax.clear_caches()
    elapsed = perf_counter() - begun
    return rows, dict(all=elapsed, first_three=elapsed - extra_seconds)


def realization_summary(rows):
    groups = sorted({(row["method"], row["rtol"], row["cohort"]) for row in rows})
    baseline = {(r["case"], r["attempt"], r["setting"]): r for r in rows if r["arm"] == "N0"}
    table = []
    for group, setting, arm in product([None, *groups], SETTINGS, ARMS):
        current = [r for r in rows if r["arm"] == arm and r["setting"] == setting
                   and (group is None or group == (r["method"], r["rtol"], r["cohort"]))]
        paired = [(r, baseline[r["case"], r["attempt"], setting]) for r in current]
        changes = {}
        for field in ("jvps", "newton_iterations", "arnoldi_iterations"):
            values = [r[field] - b[field] for r, b in paired] if field == "jvps" else [
                r["solves"][role][field] - b["solves"][role][field] for r, b in paired for role in p0.ROLES
            ]
            changes[field] = [median(values), min(values), max(values)]
        accuracy = [s["wrms_error"] for r in current for s in r["solves"].values() if s["wrms_error"] is not None]
        table.append(dict(group=group, setting=setting, arm=arm, n=len(current),
                          accepts=sum(r["accepted"] for r in current), differences=changes,
                          error=[len(accuracy), median(accuracy), max(accuracy)] if accuracy else [0, None, None]))
    differences = [dict(case=r["case"], attempt=r["attempt"], setting=r["setting"], arm=r["arm"], accepted=r["accepted"])
                   for r in rows if r["accepted"] != baseline[r["case"],r["attempt"],r["setting"]]["accepted"]]
    n2 = {(r["case"], r["attempt"], r["setting"]): r["accepted"] for r in rows if r["arm"] == "N2"}
    mask_vs_rhs = [dict(case=r["case"], attempt=r["attempt"], setting=r["setting"],
                        n2=n2[r["case"],r["attempt"],r["setting"]], n3=r["accepted"])
                   for r in rows if r["arm"] == "N3" and r["accepted"] != n2[r["case"],r["attempt"],r["setting"]]]
    return dict(groups=table, differences_from_n0=differences, n2_n3_disagreements=mask_vs_rhs)


def interval(values):
    values = [value for value in values if value is not None]
    return [min(values), median(values), max(values)] if values else [None] * 3


def summary(rows):
    numbers = sorted({row["realization"] for row in rows})
    tables = [realization_summary([row for row in rows if row["realization"] == number])
              for number in numbers]
    groups = []
    for copies in zip(*(table["groups"] for table in tables), strict=True):
        baseline = copies[0]
        groups.append(baseline | dict(
            accepts_range=interval([row["accepts"] for row in copies]),
            differences_ranges={
                field: [interval([row["differences"][field][i] for row in copies]) for i in range(3)]
                for field in baseline["differences"]
            },
            error_ranges=[interval([row["error"][i] for row in copies]) for i in range(3)],
        ))
    acceptance = {(row["group"], row["setting"]): row["accepts_range"]
                  for row in groups if row["arm"] == "N0"}
    for row in groups:
        low, _, high = row["accepts_range"]
        base_low, _, base_high = acceptance[row["group"], row["setting"]]
        row["accepts_separated_from_n0"] = high < base_low or low > base_high
    return dict(
        groups=groups,
        differences_from_n0=[change | {"realization": number} for number, table in zip(numbers, tables, strict=True)
                             for change in table["differences_from_n0"]],
        n2_n3_disagreements=[change | {"realization": number} for number, table in zip(numbers, tables, strict=True)
                             for change in table["n2_n3_disagreements"]],
        n2_n3_same_decision=all(not table["n2_n3_disagreements"] for table in tables),
    )


def render(result):
    rows = result["summary"]["groups"]
    out = ["## Realization 0 and acceptance ranges", "",
           "| Group | Setting | Arm | Accepted | Accepted min/median/max | Separated | Δ JVPs | Δ Newton | Δ Arnoldi | WRMS n, median, maximum |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in rows:
        group = "all" if row["group"] is None else " ".join(map(str, row["group"]))
        changes = row["differences"]
        out.append("| " + " | ".join(map(str, [group, row["setting"], row["arm"], f'{row["accepts"]}/{row["n"]}',
                    row["accepts_range"], row["accepts_separated_from_n0"], changes["jvps"],
                    changes["newton_iterations"], changes["arnoldi_iterations"], row["error"]])) + " |")
    out += ["", "## Across realizations", "",
            "Each triple is min, median, max across realizations for the corresponding statistic above.", "",
            "| Group | Setting | Arm | Δ JVPs | Δ Newton | Δ Arnoldi | WRMS |",
            "| --- | --- | --- | --- | --- | --- | --- |"]
    for row in rows:
        group = "all" if row["group"] is None else " ".join(map(str, row["group"]))
        ranges = row["differences_ranges"]
        out.append("| " + " | ".join(map(str, [group, row["setting"], row["arm"], ranges["jvps"],
                    ranges["newton_iterations"], ranges["arnoldi_iterations"], row["error_ranges"]])) + " |")
    for title, key in (("Changed decisions against N0", "differences_from_n0"),
                       ("N2 and N3 disagreements", "n2_n3_disagreements")):
        out.extend(("", "## " + title, "", "| Case | Attempt | Setting | Realization | Decisions |",
                    "| --- | --- | --- | --- | --- |"))
        changes = result["summary"][key]
        if not changes:
            out.append("| None | | | | |")
        for row in changes:
            details = (f'{row["arm"]} accepted={row["accepted"]}' if "arm" in row
                       else f'N2 accepted={row["n2"]}, N3 accepted={row["n3"]}')
            out.append(f'| {row["case"]} | {row["attempt"]} | {row["setting"]} | {row["realization"]} | {details} |')
    out.extend(("", "## Ghost growth", "",
                "| Realization | Arm | Attempts | Accepted | Solver failures | Ghost at 0.5 | Ghost at 1 | Ghost at 2 | Aligned distance at 2 |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"))
    for row in result["ghost_growth"]["realizations"]:
        for arm in ("N0", "N3"):
            run = row[arm]
            measurements = [run["measurements"][str(t)] for t in TARGETS]
            out.append("| " + " | ".join(map(str, [row["realization"], arm, run["attempts"], run["acceptances"],
                       run["solver_failure_rejections"], *measurements, row["aligned_distance_at_2"]])) + " |")
    out.extend(("", "| Arm | Solver failures min/median/max |", "| --- | --- |"))
    for arm, values in result["ghost_growth"]["solver_failure_ranges"].items():
        out.append(f"| {arm} | {values} |")
    out.extend(("", "## N0 residual decomposition", "",
                "| Case | Attempt | Setting | Realization | Solve | Stored ghost size | ε₆₄ × size | First interior | First ghost | Last interior | Last ghost |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"))
    for row in result["attempts"]:
        if row["arm"] != "N0":
            continue
        for role, solve_data in row["solves"].items():
            first, last = solve_data["first_residual"], solve_data["last_residual"]
            out.append("| " + " | ".join(map(str, [row["case"], row["attempt"], row["setting"], row["realization"],
                       role, solve_data["saved_ghost_size"], solve_data["saved_ghost_epsilon64"],
                       first["interior"], first["ghost"], last["interior"], last["ghost"]])) + " |")
    return "\n".join(out) + "\n"


def checkpoint(path, identity, compute):
    if path.exists():
        saved = read(path)
        if saved["identity"] != identity:
            raise ValueError(f"Checkpoint identity mismatch in {path.name}")
        return saved["payload"]
    payload = p0.clean_numbers(compute())
    p0.dump(path, dict(identity=identity, payload=payload))
    return payload


def price_check(records, attempts):
    projected = {key: sum(record["seconds"][key] for record in records) * attempts / len(records)
                 for key in ("all", "first_three")}
    count = 5 if projected["all"] <= PRICE_LIMIT_SECONDS else 3
    passed = projected["all" if count == 5 else "first_three"] <= PRICE_LIMIT_SECONDS
    return dict(passed=passed, realization_count=count, projected_seconds=projected,
                limit_seconds=PRICE_LIMIT_SECONDS, priced_attempts=len(records))


def structure_gate(data, problems):
    chosen, samples, _, archived, _, _ = data
    rng = np.random.default_rng(20261225)
    checks = []
    for key in chosen:
        sample = samples[key]
        row = metadata(*key, sample["record"] | {"cohort": archived[key]["cohort"]})
        problem = problems[row["method"]]
        step = p0.replay_args(problem, sample)
        for role in sorted(p0.ROLES):
            checks.append(row | {"role": role} | structure(problem, row["stage"], role, step, rng))
        # A predictor closure captures each loaded state and must not keep
        # that attempt's compiled executables alive across the other samples.
        jax.clear_caches()
    return dict(passed=all(row["passed"] for row in checks), checks=checks)


def measure(data, problems, meta, output):
    from benchmarks.pc_c1_alignment import compare

    loading = read(output / "loading.json")
    if loading["provenance"] != meta or not loading["gate"]["passed"]:
        raise ValueError("G-L is absent, failed, or from a different checked program")
    gates = {"G-L": loading["gate"]}
    result = dict(provenance=meta, gates=gates)
    file = output / "ghost_newton.json"
    chosen, samples, _, archived, _, _ = data
    gates["G-S"] = checkpoint(output / "structure.json", meta, lambda: structure_gate(data, problems))
    p0.dump(file, p0.clean_numbers(result))
    print(f'G-S: {sum(row["passed"] for row in gates["G-S"]["checks"])}/80', flush=True)
    if not gates["G-S"]["passed"]:
        return 1

    journal = output / "attempts"
    journal.mkdir(exist_ok=True)

    def attempt(index, count):
        key = chosen[index]
        sample = samples[key]
        row = metadata(*key, sample["record"] | {"cohort": archived[key]["cohort"]})
        problem = problems[row["method"]]

        def replay():
            rows, seconds = attempt_measurements(
                problem, row, p0.replay_args(problem, sample), index, range(count)
            )
            return dict(rows=rows, seconds=seconds)

        saved = checkpoint(journal / f"{index:02}.json", dict(provenance=meta, attempt=row,
                                                               realization_count=count), replay)
        print(f"Attempt {index + 1}/{len(chosen)} recorded", flush=True)
        return saved

    sampled = [attempt(index, 5) for index in range(2)]
    price = price_check(sampled, len(chosen))
    gates["price"] = price
    p0.dump(file, p0.clean_numbers(result))
    count = price["realization_count"]
    print(f'Price check: {price["projected_seconds"]}, {count} realizations', flush=True)
    if not price["passed"]:
        return 1
    rows = [row for record in sampled for row in record["rows"] if row["realization"] < count]
    for index in range(2, len(chosen)):
        rows.extend(attempt(index, count)["rows"])
    result["attempts"], result["summary"] = rows, summary(rows)
    p0.dump(file, p0.clean_numbers(result))

    def growth_pair(number):
        states, growth = {}, {"realization": number}
        for arm in ("N0", "N3"):
            growth[arm], states[arm] = ghost_growth(arm, number)
            jax.clear_caches()
        growth["aligned_distance_at_2"] = (compare(states["N0"], states["N3"])
                                           if all(state is not None for state in states.values()) else None)
        return growth

    growth_rows = [
        checkpoint(output / f"growth-{number}.json", dict(provenance=meta, realization=number),
                   lambda number=number: growth_pair(number))
        for number in range(5)
    ]
    result["ghost_growth"] = dict(
        realizations=growth_rows,
        solver_failure_ranges={arm: interval([row[arm]["solver_failure_rejections"] for row in growth_rows])
                               for arm in ("N0", "N3")},
    )
    p0.dump(file, p0.clean_numbers(result))
    (output / "GHOST_NEWTON.md").write_text(render(read(file)))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("loading", "measurement", "growth-correction"), required=True)
    parser.add_argument("--output", required=True, type=Path)
    for field in ("stage-a", "history", "journal"):
        parser.add_argument(f"--{field}", type=Path)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    verify_core("6cbc061" if args.phase == "loading" else "c5f180e")
    meta = provenance()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.phase == "growth-correction":
        return correct_growth(args.output, meta)
    if any(path is None for path in (args.stage_a, args.history, args.journal)):
        parser.error("loading and measurement require --stage-a, --history and --journal")
    data = inputs(args.stage_a, args.history, args.journal)
    chosen, _, files, _, _, _ = data
    meta["inputs_sha256"] = sha(json.dumps({
        "stage_a": sha(args.stage_a.read_bytes()),
        "trajectories": [sha((args.history / f"pc-m2-trajectory-{case}" / "SHA256SUMS").read_bytes())
                         for case in sorted({case for case, _ in chosen})],
        "replay": [[sha(files[key].read_bytes()), sha(files[key].with_suffix(".json").read_bytes())]
                   for key in chosen],
    }, sort_keys=True).encode())
    problems = {method: gpu.Problem(gpu.CONFIGS[i]) for i, method in enumerate(("cn", "bdf2"))}
    if args.phase == "loading":
        path = args.output / "loading.json"
        if path.exists():
            saved = read(path)
            if saved["provenance"] != meta:
                raise ValueError("The loading checkpoint is from a different program")
            loading = saved["gate"]
        else:
            loading = load_gate(data, problems)
            p0.dump(path, p0.clean_numbers(dict(provenance=meta, gate=loading)))
        print(f'G-L: {sum(item["passed"] for item in loading["checks"])}/71', flush=True)
        return 0 if loading["passed"] else 1
    return measure(data, problems, meta, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
