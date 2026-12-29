"""Hosted regression check for the PC-M12 A1 timing path."""

import json

from benchmarks import benchmark_mean_field as bench
from benchmarks.pc_m12_timing import time_arm


def main():
    problem = bench.schnakenberg(8, 43)
    inverse = problem.preconditioner("FFT")
    spec = {"method": "cn", "restart": 150, "rtol": "1e-4", "newton_tol": 1e-8, "dt0": 0.01}
    warm = time_arm(problem, spec, inverse, 0.02)
    assert warm["backend_compiles"] > 0, "the listener did not see the cold compilation"
    timed = [time_arm(problem, spec, inverse, 0.05) for _ in range(2)]
    assert all(t["backend_compiles"] == 0 and t["complete"] for t in timed)
    try:
        time_arm(problem, spec, inverse, 1)
    except TypeError as error:
        assert "Python float" in str(error)
    else:
        raise AssertionError("an integer end time was accepted")
    print(json.dumps({"warm_up_compiles": warm["backend_compiles"],
                      "timed_compiles": [t["backend_compiles"] for t in timed],
                      "integer_refused": True}, sort_keys=True))


if __name__ == "__main__":
    main()
