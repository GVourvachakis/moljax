"""Replay the Newton-level ghost-row protocol on the archived attempts."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass
from importlib.metadata import version
from itertools import product
from pathlib import Path
from statistics import median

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
    if versions != archive["versions"] or sha(PROTOCOL.read_bytes()) != PROTOCOL_SHA:
        raise ValueError("The package stack or registered protocol differs")
    return dict(
        commit=git("rev-parse", "HEAD").decode().strip(),
        script_sha256=sha(Path(__file__).read_bytes()), protocol_sha256=PROTOCOL_SHA,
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
        edits.append(("        # Solve J @ dx", "        jax.debug.callback(capture, state.iter_count, -r_flat, ordered=True)\n        # Solve J @ dx"))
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
            if ((source["case"], source["attempt"], source["cohort"], source["stage"], source["h"], source["t"])
                    != (case, attempt, archived[key]["cohort"], row["stage"], row["h"], row["t"])
                    or not source["matches"]):
                raise ValueError(f"Replay identifier mismatch in {case}, attempt {attempt}")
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
                rtol=float(case.split("_")[4]), cohort=row["cohort"])


def load_gate(data, problems):
    chosen, samples, files, archived, first, predictors = data
    checks, mismatches, without_first = [], [], []
    for case, attempt in chosen:
        key = case, attempt
        sample = samples[key]
        stage = sample["record"]["stage"]
        problem = problems[case.split("_")[3]]
        args = p0.replay_args(problem, sample)
        for role in p0.ROLES:
            full_key = *key, role
            identity = dict(case=case, attempt=attempt, role=role)
            found = []
            def capture(index, rhs):
                if int(index) == 0:
                    found.append(np.asarray(rhs))
            def run(step):
                spec = system(problem, stage, role, step, "N0")
                return solve(problem, spec, step, SETTINGS["K0"], "N0", capture=capture)
            result, *_ = jax.jit(run)(args)
            jax.effects_barrier()
            old = archived[key][role]
            stats = dict(converged=bool(result.stats.converged), newton_iters=int(result.stats.newton_iters))
            expected = {name: old[name] for name in stats}
            if stats != expected:
                mismatches.append(identity | dict(recorded=expected, observed=stats))
            if full_key not in first:
                without_first.append(identity | dict(predictor_only=full_key in predictors))
            else:
                with np.load(files[key], allow_pickle=False) as archive:
                    x = jnp.asarray(archive[f"{role}_1_iterate"])
                evaluate, _, _ = p0.linear_system(problem, stage, role, args, x)
                rhs = -np.asarray(jax.jit(evaluate)(x))
                discrepancy = relative_change(rhs, found[0]) if found else float("inf")
                checks.append(identity | dict(relative_distance=discrepancy, passed=discrepancy <= 1e-12))
            jax.clear_caches()
    return dict(passed=len(checks) == 71 and all(r["passed"] for r in checks),
                checks=checks, mismatches=mismatches, without_first=without_first)


def ghost_growth(arm):
    from benchmarks.pc_c1_problem import Problem

    baseline = Problem(64, 42)
    model = ZeroGhostRHS(baseline.model) if arm == "N3" else baseline.model
    points = {}
    failures = 0

    def observe(accepted, converged, t, ghost_maximum):
        nonlocal failures
        if not bool(accepted):
            failures += not bool(converged)
            return
        for target in TARGETS:
            if target not in points and float(t) >= target:
                points[target] = dict(t=float(t), ghost_maximum=float(ghost_maximum))

    def observe_step(accepted, converged, state):
        fields = state.y
        flat, _ = ravel_pytree(fields)
        mask, _ = ravel_pytree(ghost_zero(jax.tree.map(lambda x: jnp.ones_like(x, dtype=bool), fields), model.grid))
        value = jnp.max(jnp.where(mask, -jnp.inf, flat))
        jax.debug.callback(observe, accepted, converged, state.t, value, ordered=True)

    build = gpu.clone(st._build_adaptive_driver, ((
        "            return new_state", "            observe_step(accept, nk_stats.converged, new_state)\n            return new_state"
    ),), observe_step=observe_step)
    run = build(model, st.IntegratorType.CN, 2_000_000, 2_000_000, st.CFLParams(), baseline_cell_pid(),
                baseline.preconditioner, SETTINGS["K0"], st._DEFAULT_MAX_REJECTIONS_PER_STEP)
    output = jax.block_until_ready(run(baseline.y0, 0.0, 2.0, 0.01))
    jax.effects_barrier()
    return dict(status=int(output.status), final_time=float(output.t_final),
                attempts=int(output.n_accepted + output.n_rejected), acceptances=int(output.n_accepted),
                solver_failure_rejections=failures, measurements={str(t): points.get(t) for t in TARGETS}), (
                    interior(output.y_final, model.grid) if float(output.t_final) == 2.0 else None)


def baseline_cell_pid():
    from benchmarks.pc_c1_problem import Cell

    return Cell(64, "cn", 1e-4).pid()


def attempt_measurements(problem, ident, args):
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
    rows = []
    for arm, setting in product(ARMS, SETTINGS):
        solves, states = {}, {}
        for role in p0.ROLES:
            spec = system(problem, ident["stage"], role, args, arm)
            def run_arm(step):
                current = system(problem, ident["stage"], role, step, arm)
                return solve(problem, current, step, SETTINGS[setting], arm)
            result, jvps, trials, stagnated = jax.jit(run_arm)(args)
            returned = result.solution
            residual = spec.residual(returned)
            full, _ = ravel_pytree(residual)
            selected, _ = ravel_pytree(interior(residual, grid))
            ref, ref_norm = reference[role]
            error = None
            if ref is not None and bool(st.is_finite(returned)):
                ref_padded = {name: field.at[grid.interior_slice].set(ref[name]) for name, field in returned.items()}
                error = float(scaled_error_norm(st.tree_sub(returned, ref_padded), returned, grid, 0.01 * rtol, rtol))
            solves[role] = dict(
                converged=bool(result.stats.converged), finite=bool(st.is_finite(returned)),
                newton_iterations=int(result.stats.newton_iters), arnoldi_iterations=int(result.stats.lin_iters),
                jvps=int(jvps), candidates=int(trials), stagnated=bool(stagnated),
                padded_residual=float(jnp.linalg.norm(full)), interior_residual=float(jnp.linalg.norm(selected)),
                ghost_maximum=float(np.max(ghost_values(returned, grid))),
                reference_residual=ref_norm, wrms_error=error,
            )
            states[role] = returned
        primary, auxiliary = (states[role] for role in p0.ROLES)
        ratio = float(jnp.maximum(scaled_error_norm(st.tree_sub(primary, auxiliary), primary, grid, 0.01 * rtol, rtol), 1e-10))
        rows.append(ident | dict(arm=arm, setting=setting, solves=solves, ratio=ratio,
                                 jvps=sum(s["jvps"] for s in solves.values()),
                                 accepted=ratio <= 1 and all(s["converged"] and s["finite"] for s in solves.values())))
    return rows


def summary(rows):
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


def render(result):
    rows = result["summary"]["groups"]
    out = ["| Group | Setting | Arm | Accepted | Δ JVPs | Δ Newton | Δ Arnoldi | WRMS n, median, maximum |",
           "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in rows:
        group = "all" if row["group"] is None else " ".join(map(str, row["group"]))
        changes = row["differences"]
        out.append("| " + " | ".join(map(str, [group, row["setting"], row["arm"], f'{row["accepts"]}/{row["n"]}',
                    changes["jvps"], changes["newton_iterations"], changes["arnoldi_iterations"], row["error"]])) + " |")
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("loading", "measurement"), required=True)
    for field in ("stage-a", "history", "journal", "output"):
        parser.add_argument(f"--{field}", required=True, type=Path)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    verify_core("6cbc061" if args.phase == "loading" else "c5f180e")
    meta = provenance()
    args.output.mkdir(parents=True, exist_ok=True)
    data = inputs(args.stage_a, args.history, args.journal)
    problems = {method: gpu.Problem(gpu.CONFIGS[i]) for i, method in enumerate(("cn", "bdf2"))}
    if args.phase == "loading":
        loading = load_gate(data, problems)
        p0.dump(args.output / "loading.json", p0.clean_numbers(dict(provenance=meta, gate=loading)))
        print(f'G-L: {sum(item["passed"] for item in loading["checks"])}/71', flush=True)
        return 0 if loading["passed"] else 1

    from benchmarks.pc_c1_alignment import compare

    loading = read(args.output / "loading.json")
    if loading["provenance"] != meta or not loading["gate"]["passed"]:
        raise ValueError("G-L is absent, failed, or from a different checked program")
    gates = {"G-L": loading["gate"]}
    result = dict(provenance=meta, gates=gates)
    file = args.output / "ghost_newton.json"
    chosen, samples, _, archived, _, _ = data
    rng = np.random.default_rng(20261225)
    checks = []
    for case, attempt in chosen:
        key = case, attempt
        sample = samples[key]
        row = metadata(case, attempt, sample["record"] | {"cohort": archived[key]["cohort"]})
        problem = problems[row["method"]]
        step = p0.replay_args(problem, sample)
        for role in sorted(p0.ROLES):
            checks.append(row | {"role": role} | structure(problem, row["stage"], role, step, rng))
    gates["G-S"] = dict(passed=all(r["passed"] for r in checks), checks=checks)
    p0.dump(file, p0.clean_numbers(result))
    print(f'G-S: {sum(row["passed"] for row in checks)}/80', flush=True)
    if not gates["G-S"]["passed"]:
        return 1
    rows = []
    for index, (case, attempt) in enumerate(chosen, 1):
        key = case, attempt
        sample = samples[key]
        row = metadata(case, attempt, sample["record"] | {"cohort": archived[key]["cohort"]})
        problem = problems[row["method"]]
        rows.extend(attempt_measurements(problem, row, p0.replay_args(problem, sample)))
        jax.clear_caches()
        print(f"Attempts measured: {index}/40", flush=True)
    result["attempts"], result["summary"] = rows, summary(rows)
    states, growth = {}, {}
    for arm in ("N0", "N3"):
        growth[arm], states[arm] = ghost_growth(arm)
        jax.clear_caches()
    growth["aligned_distance_at_2"] = compare(states["N0"], states["N3"]) if all(s is not None for s in states.values()) else None
    result["ghost_growth"] = growth
    p0.dump(file, p0.clean_numbers(result))
    (args.output / "GHOST_NEWTON.md").write_text(render(read(file)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
