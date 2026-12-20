"""Capture an endpoint while running the unmodified PC-M2 trajectory worker."""

import argparse
from pathlib import Path
from unittest.mock import patch

import jax
import numpy as np


def main():
    from benchmarks import pc_m2_observer as original_observer
    from benchmarks import pc_m2_plan, pc_m2_worker
    from moljax.core.fft_solvers import extract_interior

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_id")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output
    build = original_observer.build_driver

    def record(model, *arguments, **kwargs):
        driver = build(model, *arguments, **kwargs)

        def wrapped(*inputs):
            result = jax.block_until_ready(driver(*inputs))
            np.savez(output / "endpoint.npz", **{
                field: np.asarray(extract_interior(value, model.grid))
                for field, value in result.y_final.items()
            })
            return result
        return wrapped

    output.mkdir(parents=True, exist_ok=True)
    with patch.object(original_observer, "build_driver", record):
        pc_m2_worker.trajectory(pc_m2_plan.configs()[args.case_id], output)


if __name__ == "__main__":
    main()
