"""Count work and solver failures over three horizons for one seed."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import jax

from benchmarks.benchmark_mean_field import counted, schnakenberg
from benchmarks.pc_c1_stage1_artifact import seal_artifact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--study", required=True)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)

    problem = schnakenberg(64, 43)
    arms = {name: problem.preconditioner(name) for name in ("FFT", "mean-field")}
    rows = []
    for horizon in (2, 10, 30):
        for method in ("cn", "bdf2"):
            spec = dict(size=64, seed=43, method=method, horizon=horizon, dt0=0.01,
                        rtol="1e-4", restart=50, newton_tol=1e-8)
            row = {name: counted(problem, spec, inverse)[0] for name, inverse in arms.items()}
            row["jvp_gain"] = row["FFT"]["jvps"] / row["mean-field"]["jvps"]
            print(spec, row, flush=True)
            rows.append({"spec": spec, **row})
            jax.clear_caches()
    report = {"registered": False, "study_commit": args.study, "runs": rows,
              "versions": {p: version(p) for p in ("jax", "jaxlib", "numpy", "scipy")}}
    args.output.mkdir()
    (args.output / "horizon.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    seal_artifact(args.output)


if __name__ == "__main__":
    main()
