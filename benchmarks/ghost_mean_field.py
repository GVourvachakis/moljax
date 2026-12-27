"""Measure the N0/N3 short-run pair with the experimental preconditioner."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from statistics import median

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks.benchmark_mean_field import counted, distance, interior, schnakenberg
from benchmarks.pc_c1_stage1_artifact import seal_artifact, sha


def realization(problem, index):
    if index == 0:
        return problem
    rng = np.random.default_rng([20261225, 1000, index])
    epsilon = 2 ** -52
    y0 = {name: jnp.asarray(np.asarray(value) * (1 + epsilon * rng.integers(-1, 2, value.shape)))
          for name, value in sorted(problem.y0.items())}
    return replace(problem, y0=y0)


def max_ghost(state, grid):
    mask = np.ones(next(iter(state.values())).shape, dtype=bool)
    mask[grid.interior_slice] = False
    return max(float(np.max(np.abs(np.asarray(field)[mask]), initial=0.0))
               for field in state.values())


def run(plan, study):
    spec = json.loads(plan.read_text())
    base = schnakenberg(spec["size"], spec["seed"])
    runs, settings = [], []
    grid = base.model.grid
    for setting in spec["settings"]:
        by_arm = {"N0": [], "N3": []}
        for index in range(spec["realizations"]):
            problem = realization(base, index)
            endpoints = {}
            rows = {}
            for arm, cache in by_arm.items():
                print(setting, index, arm, flush=True)
                preconditioner = problem.preconditioner("mean-field")
                data, solution = counted(problem, spec | setting, preconditioner, zero_ghost=arm == "N3")
                row = setting | data | dict(arm=arm, realization=index,
                                            max_ghost=max_ghost(solution, grid) if data["complete"] else None)
                if data["complete"]:
                    endpoints[arm] = interior(solution, grid)
                cache.append(row)
                rows[arm] = row
                runs.append(row)
                jax.clear_caches()
            rows["N3"]["distance_to_N0"] = (
                distance(endpoints["N0"], endpoints["N3"]) if len(endpoints) == 2 else None
            )
        maximum = {arm: max(r["solver_failures"] for r in rows) for arm, rows in by_arm.items()}
        ratios = {}
        for key in ("jvps", "newton", "krylov"):
            reference = median(r[key] for r in by_arm["N0"])
            ratios[key] = median(r[key] for r in by_arm["N3"]) / reference if reference else None
        complete = all(r["complete"] for rows in by_arm.values() for r in rows)
        settings.append(setting | dict(maximum=maximum, ratios=ratios,
                                       passes=maximum["N3"] <= maximum["N0"] if complete else None))
    passes = [row["passes"] for row in settings]
    verdict = "unassessed" if None in passes else "holds" if all(passes) else "fails"
    return dict(plan_sha256=sha(plan), study_commit=study, runs=runs, settings=settings, verdict=verdict)


def report(result):
    lines = ["# G2 mean-field ghost short run", "", f"**Decision:** {result['verdict']}.", "",
             "| Method | Restart | N0 max failures | N3 max failures | Median JVP ratio | Newton ratio | Krylov ratio |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for s in result["settings"]:
        lines.append(f"| {s['method']} | {s['restart']} | {s['maximum']['N0']} | {s['maximum']['N3']} | "
                     + " | ".join(f"{r:.8g}" if r is not None else "—" for r in s["ratios"].values()) + " |")
    lines += ["", "| Method | Restart | Realization | Arm | Complete | Attempts / accepted | Errors / solver failures | JVPs | Newton / Krylov | Ghost max | Aligned u / v |",
              "| --- | ---: | ---: | --- | --- | --- | --- | ---: | --- | ---: | --- |"]
    for r in result["runs"]:
        lines.append(
            f"| {r['method']} | {r['restart']} | {r['realization']} | {r['arm']} | {r['complete']} | "
            f"{r['attempts']} / {r['accepted']} | {r['error_rejections']} / {r['solver_failures']} | "
            f"{r['jvps']} | {r['newton']} / {r['krylov']} | {r['max_ghost']} | "
            f"{(r.get('distance_to_N0') or {}).get('aligned', '—')} |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("study")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    result = run(args.plan, args.study)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "ghost_mean_field.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (args.output / "GHOST_MEAN_FIELD_RESULTS.md").write_text(report(result))
    seal_artifact(args.output)


if __name__ == "__main__":
    main()
