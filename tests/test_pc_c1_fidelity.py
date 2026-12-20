import copy

import jax
import numpy as np
import pytest

from benchmarks import pc_c1_observer as observer
from benchmarks.pc_c1_fidelity import lower_python_steps, rounding_level
from benchmarks.pc_c1_problem import Cell, Problem

A1_V0 = {'accepted': False,
 'auxiliary': {'backtrack_calls': 0,
               'converged': True,
               'exhausted_corrections': 0,
               'final_res_norm': 9.543132705190217e-14,
               'finite': True,
               'first_krylov_iterations': 5,
               'gmres_cycles': 3,
               'jvps': 19,
               'krylov_budget_exhausted': False,
               'lin_iters': 13,
               'line_search_trials': 3,
               'newton_iters': 3,
               'preconditioner_applies': 22,
               'residual_evaluations': 7,
               'rhs_setup': 1,
               'stagnated': False},
 'cause': 'E',
 'error_ratio': 70.35439848715527,
 'h': 5e-05,
 'h_prev': 0.01,
 'h_rho': None,
 'id': 2,
 'primary': {'backtrack_calls': 0,
             'converged': True,
             'exhausted_corrections': 0,
             'final_res_norm': 8.188623065383875e-09,
             'finite': True,
             'first_krylov_iterations': 4,
             'gmres_cycles': 2,
             'jvps': 12,
             'krylov_budget_exhausted': False,
             'lin_iters': 8,
             'line_search_trials': 2,
             'newton_iters': 2,
             'preconditioner_applies': 14,
             'residual_evaluations': 5,
             'rhs_setup': 2,
             'stagnated': False},
 'raw_error_ratio': 70.35439848715527,
 'stage': 'cn',
 'status': 1,
 't': 0.0,
 'terminal_status': None}
A1_V1_RATIO = 70.35439848715525


def test_rl_identical():
    assert rounding_level([A1_V0], [copy.deepcopy(A1_V0)])["outcome"] == "identical"


def test_rl_a1_attempt_two():
    other = {**A1_V0, "error_ratio": A1_V1_RATIO, "raw_error_ratio": A1_V1_RATIO}
    result = rounding_level([A1_V0], [other])
    assert result["outcome"] == "rounding realization"
    assert result["k_star"] == 2
    assert {item["field"] for item in result["differences"]} == {"error_ratio", "raw_error_ratio"}


@pytest.mark.parametrize("left_digest", ["1" * 64, None])
def test_rl_checksum_difference_or_missing_checksum(left_digest):
    left = dict(A1_V0) if left_digest is None else {**A1_V0, "primary_stats_sha256": left_digest}
    right = {**A1_V0, "primary_stats_sha256": "2" * 64}
    result = rounding_level([left], [right])
    assert result["outcome"] == "rounding realization"
    assert result["k_star"] == 2
    assert result["differences"][0]["field"] == "primary_stats_sha256"


@pytest.mark.parametrize("change", [{"cause": "S"}, {"error_ratio": A1_V0["error_ratio"] * (1 + 1e-6)}])
def test_rl_stops_on_a_changed_cause_or_error_ratio(change):
    assert rounding_level([A1_V0], [A1_V0 | change])["outcome"] == "STOP"


def test_one_lowering_for_three_python_float_steps():
    from moljax.core import stepping as st

    previous = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        p = Problem(8)
        cell = Cell(8, "cn", 1e-4)
        watch = observer.Observer(lambda row: None)
        driver = observer.build_driver(
            p.model, cell.method_enum, 64, 64, cell.pid(), p.preconditioner, st.NKParams(), watch,
            rho=lambda y: observer.reaction_radius(p, y),
        )
        dt1 = float(np.nextafter(0.01, np.inf))
        steps = (0.01, dt1, float(np.nextafter(dt1, np.inf)))
        _, hashes = lower_python_steps(driver, p.y0, 0.0, 0.06, steps)
    finally:
        jax.config.update("jax_enable_x64", previous)
    assert len(steps) == len(set(steps)) == len(hashes) == 3
    assert len(set(hashes)) == 1
