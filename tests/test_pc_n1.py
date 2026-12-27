"""Check the registered PC-N1 rules and their use in the existing driver."""

import math
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from benchmarks import pc_c1_run as stage0
from benchmarks.pc_c1_fidelity import lower_python_steps
from benchmarks.pc_c1_observer import newton_with_work
from benchmarks.pc_c1_stage1_analysis import snapshot_state
from benchmarks.pc_c1_stage1_estimator import EstimatorObserver
from benchmarks.pc_c1_stage1_plan import json_bytes, read_json
from benchmarks.pc_e1 import configure_trajectory, record_trajectory, target_times
from benchmarks.pc_n1 import callback_free, new_problem, settings
from benchmarks.pc_n1_newton import eisenstat_walker, forcing, weighted_solver
from benchmarks.pc_n1_plan import FROZEN, make_plan
from moljax.core import Grid1D
from moljax.core import newton_krylov as nk
from moljax.core.state import scaled_error_norm


@pytest.fixture
def float64():
    previous = jax.config.x64_enabled
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", previous)


@pytest.mark.parametrize("control", (False, True))
def test_p_reuses_the_pc_e1_lowered_program(float64, tmp_path, control):
    job = {"problem": "gray-scott" if control else "schnakenberg", "seed": 42, "size": 4,
           "horizon": 1 if control else 2}
    problem = new_problem(job)
    spec = {"method": "cn", "rtol": "1e-4", "realization": 0, "part": "B" if control else "A",
            "arm": "P", "nk": "K0" if control else "K1"}
    targets = target_times(job["horizon"])
    chosen = settings(job, spec, tmp_path, problem, targets)
    base = configure_trajectory(
        job, spec | {"arm": "E" if control else "X1"}, tmp_path, problem, targets,
    )
    hashes = []
    for cell, port in (chosen, base):
        watch = EstimatorObserver(lambda row: None)
        port.build(problem.model, cell.method_enum, 32, 32, cell.pid(),
                   problem.preconditioner, stage0.nk_params(cell), watch)
        _, digest = lower_python_steps(port.driver, problem.y0, 0.0, job["horizon"], (port.dt0,))
        hashes.extend(digest)
    assert hashes[0] == hashes[1]


@pytest.mark.parametrize("method", ("cn", "bdf2"))
def test_weighted_stop_reuses_the_selected_residual(float64, method):
    n = 8
    grid = Grid1D.uniform(n, 0.0, 1.0, n_ghost=0)
    model = SimpleNamespace(rhs=lambda y, t: {"u": -4*y["u"]})
    old = {"u": jnp.linspace(0.5, 1.5, n)}
    start = {"u": 0.8*old["u"]}
    h = 0.125
    residual = (nk.create_implicit_residual(model, old, h, h, method="cn") if method=="cn"
                else nk.create_bdf2_residual(model, old, old, h, h, h))
    kappa = 1e-8/math.sqrt(n)

    @jax.jit
    def solve(x):
        args = dict(residual_fn=residual, x0=x, grid=grid, params={}, dt=h)
        p, p_work, _ = newton_with_work(True, return_residual=True)(**args)
        n1, n_work, n_residual = weighted_solver(1., 0., kappa, lower=1e-6, upper=1e-6)(**args)
        return p, p_work, n1, n_work, n_residual

    p, p_work, n1, n_work, saved = solve(start)
    assert int(p.stats.newton_iters) == int(n1.stats.newton_iters) == 1
    assert int(p.stats.lin_iters) == int(n1.stats.lin_iters)
    assert np.asarray(p.solution["u"]).tobytes() == np.asarray(n1.solution["u"]).tobytes()
    assert int(p_work.residual_evaluations) == int(n_work.residual_evaluations)
    evaluated = residual(n1.solution)
    fresh = float(scaled_error_norm(evaluated, n1.solution, grid, 1., 0.))
    assert n1.stats.converged and fresh <= kappa
    np.testing.assert_allclose(saved["u"], evaluated["u"], rtol=0, atol=1e-15)
    assert float(n1.stats.final_res_norm) == pytest.approx(fresh, abs=1e-15)


def test_forcing_terms_include_initial_clip_safeguard_and_floor(float64):
    actual = [
        eisenstat_walker(0, 1.0, 0.0, 0.1, 1.0, 1e-3),
        eisenstat_walker(1, 0.2, 1.0, 0.1, 1.0, 1e-3),
        eisenstat_walker(2, 0.002, 0.2, 0.036, 0.02, 1e-3),
        eisenstat_walker(3, 0.001, 1.0, 0.5, 0.1, 1e-3),
        eisenstat_walker(4, 1e-7, 1.0, 0.1, 1e5, 1e-3),
    ]
    np.testing.assert_allclose(actual, [0.1, 0.036, 0.025, 0.1, 1e-6], rtol=1e-14)
    np.testing.assert_allclose(forcing(jnp.array([1e-4, 0.01, 1e4]), 1e-3), [0.1, 0.01, 1e-6])


def test_counted_and_callback_free_n_end_at_the_same_state(float64, tmp_path):
    job = {"problem": "schnakenberg", "seed": 42, "size": 4, "horizon": 0.02}
    spec = {"method": "cn", "rtol": "1e-4", "arm": "N", "part": "C", "nk": "K1", "realization": 0}
    problem = new_problem(job)
    cell, port = settings(job, spec, tmp_path, problem, target_times(job["horizon"]))
    row, saved = record_trajectory(cell, port, tmp_path, problem)
    assert row["complete"]
    snapshot = snapshot_state(saved[job["horizon"]]["path"])
    assert all(snapshot[field].shape == problem.y0[field].shape for field in snapshot)
    clean = callback_free(problem, cell, port, stage0.MAX_STEPS)
    args = problem.y0, 0.0, job["horizon"], port.dt0
    lowering = clean.lower(*args)
    assert "callback" not in lowering.as_text()
    final = jax.block_until_ready(lowering.compile()(*args))
    result = stage0.result_fields(final)
    observed = read_json(tmp_path / "trajectory.json")
    assert all(result[key] == observed[key] for key in result if key != "endpoint_sha256")
    for field in final.y_final:
        np.testing.assert_allclose(final.y_final[field], snapshot[field], rtol=1e-13, atol=1e-13)


def test_frozen_plan_regenerates():
    plan = make_plan()
    assert FROZEN.read_bytes() == json_bytes(plan)
    assert plan["fits_ceiling"]
