from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from benchmarks import pc_c1_run as stage0
from benchmarks.pc_c1_problem import Cell
from benchmarks.pc_c1_stage1_estimator import (
    controller_input,
    estimates,
    interior_vector,
    rejection,
    zero_followups,
)
from benchmarks.pc_c1_stage1_run import TrajectoryPort, control_problem
from moljax.core import Grid2D
from moljax.core import newton_krylov as nk
from moljax.core import stepping as st
from moljax.core.fft_solvers import create_fft_cache
from moljax.core.preconditioners import create_fft_preconditioner

jax.config.update("jax_enable_x64", True)


class Nonlinear:
    def rhs(self, state, time):
        return {"u": -0.8 * state["u"] + 0.35 * state["u"] ** 2 + 0.13 * time}


@pytest.mark.parametrize("omega", [None, 0.5, 1, 2.5])
@pytest.mark.parametrize("solved", [True, False])
def test_estimator_formulas_and_defect_identity(omega, solved):
    m = Nonlinear()
    y, earlier = {"u": jnp.array([0.3, 0.8, 1.4])}, {"u": jnp.array([0.18, 0.93, 1.2])}
    h, t = 0.125, 0.625
    bdf = omega is not None
    if bdf:
        p = {"u": (1 + omega) * y["u"] - omega * earlier["u"]}
        residual = nk.create_bdf2_residual(m, y, earlier, t + h, h, h / omega)
        alpha, beta = nk.bdf2_alpha0(h, h / omega), h
        right = (1 + omega) * y["u"] - omega**2/(1 + omega)*earlier["u"]
    else:
        p = {"u": y["u"] + h*m.rhs(y,t)["u"]}
        residual = nk.create_implicit_residual(m, y, t + h, h, "cn")
        alpha, beta = 1.0, h/2
        right = y["u"] + beta*m.rhs(y,t)["u"]
    b = alpha + 0.8*beta
    right += beta * 0.13 * (t+h)
    solution = 2 * right / (b + jnp.sqrt(b*b - 4*0.35*beta*right))
    candidate = {"u": solution if solved else solution + 0.1}
    r = residual(candidate)
    assert (float(jnp.linalg.norm(r["u"])) < 1e-8) == solved
    e, d, fh, fm = estimates(candidate, p, r, h, omega or 0, bdf, None, None, {})
    expected_e = (candidate["u"] - p["u"]) * (omega / (1 + omega) if bdf else 1)
    np.testing.assert_array_equal(e["u"], expected_e)
    np.testing.assert_allclose(d["u"], y["u"] + h*m.rhs(candidate,t+h)["u"] - candidate["u"], atol=1e-15)
    np.testing.assert_array_equal(fh["u"], e["u"])
    np.testing.assert_array_equal(fm["u"], e["u"])


def test_cn_uses_unguarded_predictor_after_fallback():
    from benchmarks.pc_c1_observer import raw_predictor

    grid = Grid2D.uniform(3, 3, 0., 1., 0., 1.)
    y = {"u": jnp.ones((5, 5))}
    model = SimpleNamespace(grid=grid, rhs=lambda state, time: jax.tree.map(lambda x: 1000*x, state))
    start, p, fallback = raw_predictor(st._newton_start)(model, y, 0., 1.)
    assert bool(fallback)
    np.testing.assert_array_equal(start["u"], y["u"])
    result = estimates(start, p, {"u": jnp.zeros_like(y["u"])}, 1., 0., False, None, grid, {})[0]
    np.testing.assert_array_equal(result["u"], -1000.)


@pytest.mark.parametrize("bdf", [False, True])
def test_filter_uses_discrete_symbol_and_keeps_ghosts(bdf):
    grid = Grid2D.uniform(8, 8, 0., 1., 0., 1.)
    x = jnp.arange(8)
    u = jnp.broadcast_to(jnp.cos(2*jnp.pi*x/8), (8, 8))
    y = {"u": jnp.pad(u, 1, constant_values=2.)}
    z = jax.tree.map(jnp.zeros_like, y)
    h, w, diffusion = 0.125, 2.5, 1.4
    preconditioner = create_fft_preconditioner({"u": "D"}, create_fft_cache(grid))
    e, _, fh, fm = estimates(y, z, z, h, w, bdf, preconditioner, grid, {"D": diffusion})
    eig = 4*np.sin(np.pi/8)**2 / grid.dx**2
    for actual, step in ((fh, h), (fm, h / ((1+2*w)/(1+w) if bdf else 2))):
        np.testing.assert_allclose(actual["u"][grid.interior_slice],
                                   e["u"][grid.interior_slice]/(1+diffusion*eig*step), atol=1e-14)
        np.testing.assert_array_equal(actual["u"][0], e["u"][0])


def test_zero_bdf2_formula_and_nonfinite_controls():
    grid = Grid2D.uniform(3, 3, 0., 1., 0., 1.)
    p = {"u": jnp.ones((5, 5))}
    r = {"u": jnp.full((5, 5), 1e-9)}
    e, d, *_ = estimates(p, p, r, .125, 1., True, None, grid, {})
    np.testing.assert_array_equal(e["u"], 0.)
    np.testing.assert_array_equal(d["u"], -r["u"])
    stats = SimpleNamespace(converged=True)
    assert tuple(controller_input(jnp.array(0.), e, p, stats, grid)) == (1e-10, True, False)
    cases = ((jnp.array(1.), {"u": e["u"].at[2, 2].set(jnp.nan)}), (jnp.array(jnp.inf), e))
    dt = jnp.array(0.125)
    for raw, vector in cases:
        ratio, conv, nonfinite = controller_input(raw, vector, p, stats, grid)
        assert jnp.isposinf(ratio) and not conv and nonfinite
        nk_stats = nk.NKStats(conv, jnp.int32(0), jnp.int32(0), jnp.array(0.))
        from moljax.core.dt_policy import create_initial_controller_state, propose_dt

        proposed, _ = propose_dt(st.IntegratorType.BDF2, grid, {}, p, 0., dt, ratio,
                                 create_initial_controller_state(), nk_stats, order=2, accepted=False)
        assert float(proposed * 0.5 / dt) == pytest.approx(0.05)
    assert tuple(controller_input(jnp.array(0.), {"u": e["u"].at[0, :].set(jnp.nan)}, p, stats, grid)) == (
        1e-10, True, False
    )


@pytest.mark.parametrize("method", ["cn", "bdf2"])
def test_short_estimator_logs_one_solve_and_previous_residual(tmp_path, method):
    cell = Cell(8, method, 1e-4)
    port = TrajectoryPort("E", 0, 0.06, tmp_path)
    with patch.object(st, "be_step", side_effect=AssertionError("Arm E cannot call BE")):
        port.record(cell, tmp_path, short=True)
    rows = list(stage0.read_rows(tmp_path / "attempts.jsonl.gz"))
    assert rows and all(row["auxiliary"] is None for row in rows)
    prior = None
    for row in rows:
        est = row["estimate"]
        assert est["r_int_prev"] == prior
        assert est["r_int"] <= row["primary"]["final_res_norm"] * (1 + 1e-14)
        if row["accepted"]:
            assert row["cause"] is None
            prior = est["r_int"]


@pytest.mark.parametrize(("accepted", "converged", "finite", "bad", "raw", "status", "cause"), [
    (True, True, True, False, 0., st.StatusCode.RUNNING, None),
    (False, False, False, True, 2., st.StatusCode.DT_TOO_SMALL, "O-terminal"),
    (False, False, True, True, 2., st.StatusCode.RUNNING, "S"),
    (False, True, True, True, 2., st.StatusCode.RUNNING, "N"),
    (False, True, True, False, 2., st.StatusCode.RUNNING, "E"),
    (False, True, False, True, 2., st.StatusCode.RUNNING, "O"),
])
def test_estimator_cause_precedence(accepted, converged, finite, bad, raw, status, cause):
    assert rejection(accepted, {"converged": converged, "finite": finite}, bad, raw, status) == cause


def test_interior_residual_and_zero_estimate_followup():
    grid = Grid2D.uniform(3, 3, 0., 1., 0., 1.)
    r = jnp.zeros((5, 5)).at[1, 1].set(3.)
    perturbed = r.at[0, :].set(900.)
    assert float(jnp.linalg.norm(interior_vector({"u": r}, grid))) == float(jnp.linalg.norm(r))
    np.testing.assert_array_equal(interior_vector({"u": r}, grid), interior_vector({"u": perturbed}, grid))
    rows = [
        dict(t=t, accepted=accepted, estimate={"zero_estimate":zero}, h=0.25, proposal={"controller": proposal})
        for t, accepted, zero, proposal in [(0., True, True, 1.), (.25, False, True, .01), (.25, True, False, .125)]
    ]
    assert zero_followups(rows) == {
        "attempted": 2, "accepted": 1, "factor_count": 1, "below_one": 1, "minimum": .5,
        "followups": [{"t": .25, "ratio": .5, "intervening_rejections": 1}],
    }


def test_control_replicates_attempt_the_requested_binary64_step(tmp_path):
    cell = Cell(8, "cn", 1e-4)
    for replicate in (1, 2):
        output = tmp_path / str(replicate)
        port = TrajectoryPort("E", replicate, 0.125, output, nominal=0.05)
        with patch.object(stage0, "Problem", lambda size, _seed: control_problem("gray-scott", size)):
            result = port.record(cell, output, short=True)
        requested = 0.05
        for _ in range(replicate):
            requested = float(np.nextafter(requested, 0.0))
        assert result["attempted_dt0"] == requested
