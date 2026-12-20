"""Descriptive tolerance and spectrum checks on the frozen PC-P1 systems."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import eigvals

from benchmarks import pc_p0_krylov_flags as p0
from benchmarks import pc_p1_levers as p1

ARNOLDI_SEED = 20261219  # Step B's interior_ritz seed.
ARNOLDI_STEPS = 200
LEVERS = p1.RESULT_ROOT / "pc_p1/levers.json"


def tolerance_record(context, reference):
    restart, cap = p1.CORE_SETTINGS["SU"]
    interior = context.blocks.interior
    inverse = context.diffusion

    @jax.jit
    def measure(rhs):
        x, iterations, products, _, _, _, _, _ = p1.gpu.core_counted()(
            context.product, rhs, jnp.zeros_like(rhs), p1.TOL, cap, restart, M=inverse
        )
        b = inverse(rhs)
        residual = b - inverse(context.product(x))
        return (jnp.linalg.norm(b), jnp.linalg.norm(b[interior]),
                jnp.linalg.norm(residual), jnp.linalg.norm(residual[interior]), iterations, products)

    norm, norm_i, residual, residual_i, iterations, products = jax.device_get(measure(context.rhs()))
    converged = bool(np.isfinite(residual) and residual <= p1.TOL * norm)
    if (int(iterations), int(products), converged) != (
        reference["iterations"], reference["products"], reference["converged"]
    ):
        raise RuntimeError(f"P0 SU replay differs for {p1.record_id(context.item)}")
    relative = float(residual / norm) if norm else 0.0
    return dict(
        b_norm=float(norm), b_interior_norm=float(norm_i),
        padded_over_interior_norm=float(norm / norm_i) if norm_i else None,
        interior_relative_residual=float(residual_i / norm_i) if norm_i else None,
        padded_relative_residual=relative,
        padded_relative_residual_difference=abs(relative - reference["relative_residual"]),
        iterations=int(iterations), products=int(products), converged=converged,
    )


def summarise_tolerance(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault((row["cohort"], row["role"]), []).append(row)
    summary = []
    for (cohort, role), records in sorted(grouped.items()):
        group = dict(cohort=cohort, role=role, systems=len(records))
        for field in ("b_norm", "b_interior_norm", "padded_over_interior_norm",
                      "interior_relative_residual"):
            values = [row[field] for row in records if row[field] is not None]
            group[field] = (
                dict(median=median(values), min=min(values), max=max(values)) if values else None
            )
        summary.append(group)
    return summary


def arnoldi_projection(action, size, steps, seed=ARNOLDI_SEED):
    """Build the rectangular CGS2 projection from Step B's starting vector."""
    steps = min(steps, size)
    v = np.zeros((steps + 1, size))
    h = np.zeros((steps + 1, steps))
    v[0] = np.random.default_rng(seed).standard_normal(size)
    v[0] /= np.linalg.norm(v[0])
    for k in range(steps):
        w = np.asarray(action(v[k]), dtype=np.float64)
        h[:k + 1, k], w = p1.cgs2(w, v[:k + 1])
        h[k + 1, k] = scale = np.linalg.norm(w)
        if scale <= p0.EPS * np.linalg.norm(h[:k + 1, k]):
            return h[:k + 2, :k + 1]
        v[k + 1] = w / scale
    return h


def projected_values(h):
    """Return ordinary and zero-shift harmonic Ritz values of the projection."""
    hm = h[:-1]
    return np.linalg.eigvals(hm), eigvals(h.conj().T @ h, hm.conj().T)


def spectrum_summary(values):
    finite = values[np.isfinite(values)]
    positive = finite.real[finite.real > 0]
    return dict(
        negative_real=int(np.count_nonzero(finite.real < 0)),
        nonfinite=int(len(values) - len(finite)),
        smallest_modulus=float(min(abs(finite))) if len(finite) else None,
        smallest_positive_real=float(min(positive)) if len(positive) else None,
    )


def spectrum_record(context):
    spectra = {}
    for name, inverse in context.inverses().items():
        interior, *_ = context.blocks.actions(context.left_action(name, inverse))
        h = arnoldi_projection(jax.jit(interior), context.blocks.interior.size, ARNOLDI_STEPS)
        ritz, harmonic = projected_values(h)
        spectra[name] = dict(steps=h.shape[1], ritz=spectrum_summary(ritz),
                             harmonic=spectrum_summary(harmonic))
    return spectra


def run(args):
    start = perf_counter()
    p0.check_core()
    jax.config.update("jax_enable_x64", True)
    provenance = p0.provenance()
    measured = p0.read(LEVERS)
    baseline = measured["provenance"]
    if provenance["versions"] != baseline["versions"]:
        raise ValueError("Follow-ups require the PC-P1 measurement environment")
    if (p0.sha(args.stage_a), p0.sha(p1.ATTRIBUTION)) != (
        baseline["stage_a_sha256"], baseline["attribution_sha256"]
    ):
        raise ValueError("The frozen source hashes disagree with the PC-P1 measurements")
    frozen = p0.read(p1.ATTRIBUTION)["systems"]
    rows = measured["systems"]
    problems, samples, replays = p1.frozen_replays(args, p0.read(args.stage_a))
    for item, row in zip(frozen, rows, strict=True):
        if (p1.record_id(item), item["reaction"]["scaled_max_norm"]) != (p1.record_id(row), row["sigma"]):
            raise ValueError("The frozen system order differs from the measured system order")

    def context(item):
        key = item["case"], item["attempt"]
        replay = replays[key]
        if any(replay[k] != item[k] for k in ("stage", "h", "t")) or replay["theta"][item["role"]] != item["theta"]:
            raise RuntimeError(f"Frozen replay context differs for {p1.record_id(item)}")
        problem = problems["bdf2" if "_bdf2_" in item["case"] else "cn"]
        return p1.FrozenSystem(problem, samples[key], item, replay["target"])

    setup_seconds = perf_counter() - start
    clock = perf_counter()
    tolerance = []
    for item, row in zip(frozen, rows, strict=True):
        reference = next(solve for solve in row["solves"]
                         if (solve["preconditioner"], solve["solver"], solve["operator"]) == ("P0", "SU", "A"))
        tolerance.append(p1.record_id(item) | tolerance_record(context(item), reference))
        jax.clear_caches()
        if len(tolerance) % 10 == 0 or len(tolerance) == len(rows):
            print(f"E1 {len(tolerance)}/{len(rows)}", flush=True)
    e1_seconds = perf_counter() - clock

    clock = perf_counter()
    selected = sorted((i for i, row in enumerate(rows) if p1.newton_first(row)),
                      key=lambda i: rows[i]["sigma"], reverse=True)[:10]
    near_origin = []
    for i in selected:
        near_origin.append(p1.record_id(frozen[i]) | dict(
            sigma=rows[i]["sigma"], spectra=spectrum_record(context(frozen[i])),
        ))
        jax.clear_caches()
        print(f"E2 {len(near_origin)}/{len(selected)}", flush=True)
    e2_seconds = perf_counter() - clock

    p0.dump(args.output, dict(
        provenance=dict(
            base_commit=provenance["commit"], script_sha256=p0.sha(Path(__file__)),
            levers_sha256=p0.sha(LEVERS), attribution_sha256=baseline["attribution_sha256"],
            stage_a_sha256=baseline["stage_a_sha256"], source_run=baseline["source_run"],
            versions=provenance["versions"], cpu_model=baseline["cpu_model"], registered=False,
        ),
        E1=dict(systems=tolerance, summary=summarise_tolerance(tolerance)),
        E2=dict(arnoldi_seed=ARNOLDI_SEED, arnoldi_steps=ARNOLDI_STEPS, systems=near_origin),
        seconds=dict(setup=setup_seconds, E1=e1_seconds, E2=e2_seconds, total=perf_counter() - start),
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stage-a", "history", "journal", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
