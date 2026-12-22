"""Compare padded and interior GMRES on the saved PC-P0 Newton systems."""

from __future__ import annotations

import argparse
import re
from itertools import product
from pathlib import Path
from statistics import median

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from benchmarks import pc_p0_krylov_flags as p0
from benchmarks import pc_p1_levers as p1

ROOT = Path(__file__).parent / "results"
PROTOCOL = ROOT / "ghost_matched/GHOST_MATCHED_INTERIOR_PROTOCOL.md"
PROTOCOL_SHA = "ae15d233bdd2973bf28f32f6aff44a29f6fd59102af6e8ed80f6ddf1885e2ab2"
FOLLOWUPS = ROOT / "pc_p1/followups.json"
SETTINGS = {"K0": (20, 50), "K1": (50, 50), "U": (400, 400)}
ARMS = ("S0", "S1", "S2", "S3")
TOL = 1e-6
REFERENCE_TOL = 1e-13
REFERENCE_CAP = 1_000


def system_key(row):
    return tuple(p1.record_id(row).values())


def relative(value, scale):
    return float(value / scale) if scale else (0.0 if value == 0 else float("inf"))


def reproduce(context, target):
    """Use the same returned values and expression order as E1."""
    restart, cap = SETTINGS["U"]
    interior = context.blocks.interior
    inverse = context.diffusion

    @jax.jit
    def measure(rhs):
        x, iterations, products, _, _, _, _, _ = p1.gpu.core_counted()(
            context.product, rhs, jnp.zeros_like(rhs), TOL, cap, restart, M=inverse
        )
        b = inverse(rhs)
        residual = b - inverse(context.product(x))
        return (jnp.linalg.norm(b), jnp.linalg.norm(b[interior]),
                jnp.linalg.norm(residual), jnp.linalg.norm(residual[interior]), iterations, products)

    _, norm_i, _, residual_i, iterations, _ = jax.device_get(measure(context.rhs()))
    observed = relative(residual_i, norm_i)
    expected = target["interior_relative_residual"]
    error = relative(abs(observed - expected), abs(expected))
    return {
        "iterations": int(iterations), "expected_iterations": target["iterations"],
        "interior_relative_residual": observed, "expected_residual": expected,
        "relative_difference": error, "passed": int(iterations) == target["iterations"] and error <= 1e-8,
    }


def structure(action, blocks, rng):
    x = rng.standard_normal(blocks.size)
    ghost = rng.standard_normal(blocks.ghosts.size)
    ghost *= np.linalg.norm(x) / np.linalg.norm(ghost)
    perturbation = np.zeros_like(x)
    perturbation[blocks.ghosts] = ghost
    action = jax.jit(action)
    y = np.asarray(action(jnp.asarray(x)))[blocks.interior]
    changed = np.asarray(action(jnp.asarray(x + perturbation)))[blocks.interior]
    difference = relative(np.linalg.norm(changed - y), np.linalg.norm(y))
    return {"relative_difference": difference, "passed": difference <= 1e-13}


def matched_gmres(action, rhs, interior, restart, cap):
    """Core Arnoldi and back substitution, with a true interior test per iterate."""
    segment, finish = p1.gpu.cycle_kernels(False)
    tolerance = TOL * jnp.linalg.norm(rhs[interior])
    zero = jnp.zeros_like(rhs)
    r0 = rhs - action(zero)
    max_cycles = -(-cap // restart)

    def cycle_condition(carry):
        _, _, norm, _, cycles = carry
        return (cycles < max_cycles) & (norm > tolerance)

    def run_cycle(carry):
        x0, r0, norm, iterations, cycles = carry
        initial, _ = segment(action, r0, restart, 0.0, 0)

        def inner_condition(inner):
            state, _, _, residual_norm = inner
            k = state[-1]
            return (k < restart) & (jnp.abs(state[3][k]) > 0) & (residual_norm > tolerance)

        def iterate(inner):
            state, _, _, _ = inner
            state, _ = segment(action, r0, restart, 0.0, state[-1] + 1, state=state)
            answer, _ = finish(x0, restart, state)
            residual = rhs - action(answer)
            return state, answer, residual, jnp.linalg.norm(residual[interior])

        state, answer, residual, norm = lax.while_loop(inner_condition, iterate, (initial, x0, r0, norm))
        return answer, residual, norm, iterations + state[-1], cycles + 1

    empty = jnp.int32(0)
    answer, _, _, iterations, _ = lax.while_loop(
        cycle_condition, run_cycle, (zero, r0, jnp.linalg.norm(r0[interior]), empty, empty),
    )
    return answer, iterations


def core_answer(action, rhs, tolerance, restart, cap, precondition=None):
    result = p1.gpu.core_counted()(action, rhs, jnp.zeros_like(rhs), tolerance, cap, restart, M=precondition)
    return result[0], result[1]


def measurements(context):
    blocks = context.blocks
    index = blocks.interior
    action = context.baseline_action
    reduced, *_ = blocks.actions(action)
    raw_rhs = context.rhs()
    b = context.diffusion(raw_rhs)
    b_masked = context.diffusion(raw_rhs.at[blocks.ghosts].set(0))
    b_i = b[index]
    all_i = np.arange(index.size)
    ref_cap = min(REFERENCE_CAP, index.size)

    @jax.jit
    def reference(v):
        answer, iterations = core_answer(reduced, v, REFERENCE_TOL, ref_cap, ref_cap)
        return answer, iterations, jnp.linalg.norm(v - reduced(answer)), jnp.linalg.norm(v)

    x_ref, n_ref, r_ref, b_ref = jax.device_get(reference(b_i))
    reference_row = {
        "iterations": int(n_ref), "interior_relative_residual": relative(r_ref, b_ref),
        "reached": bool(np.isfinite(r_ref) and r_ref <= REFERENCE_TOL * b_ref),
    }
    results = []
    for (setting, (restart, cap)), arm in product(SETTINGS.items(), ARMS):
        use_reduced = arm == "S3"
        supplied_rhs = {"S0": raw_rhs, "S1": b, "S2": b_masked, "S3": b_i}[arm]
        rows = all_i if use_reduced else index
        apply = reduced if use_reduced else action
        left_rhs = b if arm == "S0" else supplied_rhs

        @jax.jit
        def solve(rhs, left, expected):
            if arm == "S0":
                x, n = core_answer(context.product, rhs, TOL, restart, cap, context.diffusion)
                res = left - context.diffusion(context.product(x))
            else:
                x, n = matched_gmres(apply, rhs, rows, restart, cap)
                res = left - apply(x)
            return (n, jnp.linalg.norm(res[rows]), jnp.linalg.norm(left[rows]),
                    jnp.linalg.norm(res), jnp.linalg.norm(left),
                    jnp.linalg.norm(x[rows] - expected), jnp.linalg.norm(expected))

        n, ri, bi, ra, ba, error, scale = jax.device_get(solve(supplied_rhs, left_rhs, x_ref))
        residual, norm = (ra, ba) if arm == "S0" else (ri, bi)
        reached = bool(np.isfinite(residual) and residual <= TOL * norm)
        results.append({
            "arm": arm, "setting": setting, "iterations": int(n) if reached else None,
            "iterations_at_exit": int(n), "reached": reached,
            "interior_relative_residual": relative(ri, bi),
            "interior_relative_forward_error": relative(error, scale),
        })
    return {
        "reference": reference_row, "solves": results,
        "rhs_ghost_over_interior": relative(
            jnp.linalg.norm(raw_rhs[blocks.ghosts]), jnp.linalg.norm(raw_rhs[index]),
        ),
    }


def case_group(row):
    match = re.search(r"_periodic_(cn|bdf2)_([^_]+)_D1$", row["case"])
    if match is None:
        raise ValueError(f"Unrecognised frozen trajectory {row['case']}")
    return (*match.groups(), row["cohort"])


def stats(values):
    return {"median": median(values), "minimum": min(values), "maximum": max(values)} if values else None


def summary(rows):
    pairs = [(setting, arm) for setting, arm in product(SETTINGS, ARMS)]
    data = [{(s["setting"], s["arm"]): s["iterations"] for s in row["solves"]} for row in rows]
    summary_rows = []
    for setting, arm in pairs:
        values = [d[setting, arm] for d in data if d[setting, arm] is not None]
        summary_rows.append({"setting": setting, "arm": arm, "reached": len(values), "iterations": stats(values)})
    deltas = []
    for arm in ("S1", "S2"):
        paired = [d["U", arm] - d["U", "S3"] for d in data if None not in (d["U", arm], d["U", "S3"])]
        deltas.append({"arm": arm, "reference": "S3", "paired": len(paired), "iterations": stats(paired)})
    reached_deltas = {
        k: sum((d[k, "S1"] is not None) - (d[k, "S3"] is not None) for d in data) for k in ("K0", "K1")
    }
    return {"systems": len(data), "arms": summary_rows, "U_paired_differences": deltas,
            "S1_minus_S3_reached": reached_deltas}


def summaries(rows):
    groups, attempts = {}, {}
    for row in rows:
        groups.setdefault(case_group(row), []).append(row)
        attempts.setdefault((row["case"], row["attempt"]), []).append(row)
    return {
        "per_group": [
            {"method": method, "rtol": rtol, "cohort": cohort, **summary(members)}
            for (method, rtol, cohort), members in sorted(groups.items())
        ],
        "per_attempt": [
            {"case": case, "attempt": attempt, "t": members[0]["t"], **summary(members)}
            for (case, attempt), members in sorted(attempts.items())
        ],
    }


def render(report):
    lines = []
    for title, entries, keys in (
        ("Groups", report["summaries"]["per_group"], ("method", "rtol", "cohort")),
        ("Attempts", report["summaries"]["per_attempt"], ("case", "attempt", "t")),
    ):
        lines += [
            "## " + title, "", "| " + " | ".join(keys) + " | Setting | Arm | Reached | Iterations (median [range]) |",
            "| " + " | ".join(["---"] * (len(keys) + 4)) + " |",
        ]
        for row in entries:
            prefix = " | ".join(str(row[k]) for k in keys)
            for a in row["arms"]:
                v = a["iterations"]
                iteration = f"{v['median']:g} [{v['minimum']:g}–{v['maximum']:g}]" if v else "—"
                lines.append(f"| {prefix} | {a['setting']} | {a['arm']} | {a['reached']}/{row['systems']} | {iteration} |")
        lines += [
            "", "| " + " | ".join(keys) + " | U S1−S3 | U S2−S3 | K0 Δ reached | K1 Δ reached |",
            "| " + " | ".join(["---"] * (len(keys) + 4)) + " |",
        ]
        for row in entries:
            prefix = " | ".join(str(row[k]) for k in keys)
            fields = []
            for pair in row["U_paired_differences"]:
                v = pair["iterations"]
                fields.append(f"{v['median']:g} [{v['minimum']:g}–{v['maximum']:g}], n={pair['paired']}" if v else "—")
            fields.extend(str(row["S1_minus_S3_reached"][k]) for k in ("K0", "K1"))
            lines.append(f"| {prefix} | " + " | ".join(fields) + " |")
        lines.append("")
    lines += ["## Right-hand sides", "", "| Case | Attempt | Role | Newton iteration | t | Ghost / interior RHS norm |",
              "| --- | --- | --- | --- | --- | --- |"]
    for row in report["systems"]:
        q = row["rhs_ghost_over_interior"]
        ratio = "—" if q is None else f"{q:.9g}"
        lines.append(
            f"| {row['case']} | {row['attempt']} | {row['role']} | {row['iteration']} | {row['t']:.9g} | {ratio} |"
        )
    return "\n".join(lines) + "\n"


def run(args):
    p0.check_core()
    jax.config.update("jax_enable_x64", True)
    followups = p0.read(FOLLOWUPS)
    expected = followups["provenance"]
    identity = p0.provenance()
    cpu_model = f"laptop CPU ({identity['device'].removesuffix(' with Radeon Graphics')})"
    if identity["versions"] != expected["versions"] or cpu_model != expected["cpu_model"]:
        raise ValueError("The host or package versions differ from PC-P1")
    if p0.sha(PROTOCOL) != PROTOCOL_SHA:
        raise ValueError("The protocol differs from its registration")
    for path, digest in ((args.stage_a, expected["stage_a_sha256"]),
                         (p1.ATTRIBUTION, expected["attribution_sha256"]),
                         (p1.RESULT_ROOT / "pc_p1/levers.json", expected["levers_sha256"])):
        if p0.sha(path) != digest:
            raise ValueError(f"Frozen input hash mismatch: {path.name}")
    frozen = p0.read(p1.ATTRIBUTION)["systems"]
    reference = {system_key(row): row for row in followups["E1"]["systems"]}
    if len(frozen) != 105 or len(reference) != 105 or {system_key(s) for s in frozen} != set(reference):
        raise ValueError("E1 does not index all 105 frozen systems")
    stage = p0.read(args.stage_a)
    for case, cohorts in stage["selected"].items():
        for attempt in (i for ids in cohorts.values() for i in ids):
            base = args.journal / f"replay-{p0.key_for(case, attempt)}"
            if not all(Path(f"{base}{ext}").is_file() for ext in (".json", ".npz")):
                raise ValueError("The saved replay journal is incomplete")
    problems, samples, replays = p1.frozen_replays(args, stage)

    def context(item):
        key = item["case"], item["attempt"]
        method, _, _ = case_group(item)
        replay = replays[key]
        if any(replay[k] != item[k] for k in ("stage", "h", "t")) or replay["theta"][item["role"]] != item["theta"]:
            raise ValueError("The replay context differs from attribution")
        return p1.FrozenSystem(problems[method], samples[key], item, replay["target"])

    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "protocol": 1, "status": "checking", "gates": {},
        "provenance": {
            "commit": identity["commit"], "script_sha256": p0.sha(Path(__file__)),
            "protocol_sha256": PROTOCOL_SHA, "versions": identity["versions"],
            "cpu_model": cpu_model, "followups_sha256": p0.sha(FOLLOWUPS),
        },
    }

    def save():
        p0.dump(args.output / "ghost_matched.json", p0.clean_numbers(report))

    rng = np.random.default_rng(20261222)
    for gate, check in (
        ("G-R", lambda ctx, item: reproduce(ctx, reference[system_key(item)])),
        ("G-S", lambda ctx, _item: structure(ctx.baseline_action, ctx.blocks, rng)),
    ):
        records = []
        for item in frozen:
            result = check(context(item), item)
            records.append(p1.record_id(item) | result)
            jax.clear_caches()
            if not result["passed"]:
                break
        passed = len(records) == len(frozen) and all(row["passed"] for row in records)
        report["gates"][gate] = {"passed": passed, "records": records}
        report["status"] = "checking" if passed else f"{gate} failed"
        save()
        print(f"{gate}: {len(records)}/{len(frozen)} checked, passed={passed}", flush=True)
        if not passed:
            return 1

    systems = []
    for i, item in enumerate(frozen, start=1):
        ctx = context(item)
        method, rtol, cohort = case_group(item)
        coordinates = {
            "t": item["t"], "stage": item["stage"], "method": method,
            "rtol": float(rtol), "outcome": "accepted" if cohort == "R_A" else "solver failure",
        }
        systems.append(p1.record_id(item) | coordinates | measurements(ctx))
        jax.clear_caches()
        if i % 10 == 0 or i == len(frozen):
            print(f"Systems: {i}/{len(frozen)}", flush=True)
    report.update(status="complete", systems=systems, summaries=summaries(systems))
    save()
    (args.output / "GHOST_MATCHED.md").write_text(render(p0.clean_numbers(report)), encoding="utf-8")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stage-a", "history", "journal", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
