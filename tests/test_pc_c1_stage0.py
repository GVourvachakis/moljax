"""Unit checks for the PC-C1 Stage 0 baseline, hooks and reference."""

from importlib import import_module
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from benchmarks import pc_c1_hooks as hooks
from benchmarks import pc_c1_observer as observe
from benchmarks.pc_c1_problem import Cell, Problem
from benchmarks.pc_c1_reference import rhs_identity, split
from benchmarks.pc_c1_run import first_difference, read_rows, run_baseline
from moljax.core import stepping as st

jax.config.update("jax_enable_x64", True)


def test_stage0_modules_import_with_upstream_core():
    directory = Path(__file__).resolve().parents[1] / "benchmarks"
    modules = sorted(directory.glob("pc_c1_*.py"))
    assert modules
    for module in modules:
        loaded = import_module(f"benchmarks.{module.stem}")
        assert Path(loaded.__file__).resolve() == module


def test_projection_keeps_legacy_hashes_and_causes():
    row = {
        "id": 3, "h": 0.01, "cause": "O-terminal", "terminal_status": 4,
        "primary_stats_sha256": "1", "auxiliary_stats_sha256": "2",
        "primary": {"jvps": 4, "termination_cause": "converged", "corrections": []},
        "auxiliary": {"jvps": 6, "newton_residual_norms": [0.2]},
        "proposal": {"pre_hook": 0.005}, "shadow": {}, "estimate_guard_failed": True,
    }
    assert observe.projection(row) == {
        "id": 3, "h": 0.01, "cause": "O-terminal", "terminal_status": 4,
        "primary_stats_sha256": "1", "auxiliary_stats_sha256": "2",
        "primary": {"jvps": 4}, "auxiliary": {"jvps": 6},
    }


def test_hook_floor_and_memory_transitions():
    arm = hooks.Arm(memory=(0.7, 2, 1.2))
    state = hooks.hook_state(jnp.float64)
    dt, state = hooks.update_hook(arm, state, 0.09, 0.1, False, True)
    assert float(dt) == pytest.approx(0.07)
    assert int(state.holds) == 2 and bool(state.previous_rejected)
    dt, state = hooks.update_hook(arm, state, 0.2, 0.04, True, False)
    assert float(dt) == pytest.approx(0.048)
    assert int(state.holds) == 1 and not bool(state.previous_rejected)
    dt, state = hooks.update_hook(arm, state, 0.2, 0.05, True, False)
    assert float(dt) == pytest.approx(0.06)
    assert int(state.holds) == 0
    dt, state = hooks.update_hook(arm, state, 1e-12, 1.1e-12, False, True)
    assert float(dt) == 1e-12 and int(state.holds) == 2


def test_h1_holds_first_accepted_attempt_after_rejection():
    arm = hooks.Arm(hold=True)
    state = hooks.hook_state(jnp.float64)
    _, state = hooks.update_hook(arm, state, 0.025, 0.1, False, False)
    assert float(hooks.apply_caps(arm, 0.1, 0.025, True, state.previous_rejected, 0.0, 0)) == 0.025
    dt, state = hooks.update_hook(arm, state, 0.1, 0.025, True, False)
    assert float(dt) == 0.025
    dt, _ = hooks.update_hook(arm, state, 0.2, 0.04, True, False)
    assert float(dt) == 0.2


@pytest.mark.parametrize("sigma", [90, 150, 250, 400])
def test_c_fixed_cap_and_first_step_clip(sigma):
    pid = Cell(8, "cn", 1e-4).pid(hooks.fixed_cap(sigma))
    expected = sigma / (27.7 * 1000)
    assert pid.dt_max.hex() == expected.hex()
    assert float(jnp.clip(0.01, pid.dt_min, pid.dt_max)).hex() == min(0.01, expected).hex()


def test_snapshot_is_first_accepted_end_for_each_target():
    snapshots = []
    observer = observe.Observer(lambda _: None, save_snapshot=lambda t, end, _: snapshots.append((t, end)))
    observer.snapshot(0.0, 0.17, {})
    observer.snapshot(0.17, 0.76, {})
    observer.snapshot(0.76, 1.04, {})
    assert snapshots == [(0.25, 0.76), (0.5, 0.76), (1.0, 1.04)]


def test_shadow_formulas_on_two_fields():
    y_prev = {"u": 2.0, "v": 3.0}
    f_prev = {"u": 1.0, "v": -2.0}
    y = {"u": 2.4, "v": 2.4}
    d = observe.tr_derivative(y, y_prev, f_prev, 0.2)
    assert d == pytest.approx({"u": 3.0, "v": -4.0})
    assert observe.ab2_predictor(y, d, f_prev, 0.1, 0.2) == pytest.approx({"u": 2.75, "v": 1.95})


def test_raw_predictors_preserve_both_guard_fallbacks():
    p = Problem(8)
    actual, raw, fallback = observe.raw_predictor(st._newton_start)(p.model, p.y0, 0.0, 1.0)
    assert bool(fallback)
    np.testing.assert_array_equal(actual["v"], p.y0["v"])
    assert not np.array_equal(raw["v"], actual["v"])
    previous = jax.tree.map(jnp.zeros_like, p.y0)
    actual, raw, fallback = observe.raw_predictor(st._bdf2_predictor)(p.model, p.y0, previous, 1, 1e-3)
    assert bool(fallback)
    np.testing.assert_array_equal(actual["v"], p.y0["v"])
    assert not np.array_equal(raw["v"], actual["v"])


def test_schnakenberg_seed_parameter_matches_the_pc_m2_field_order():
    p = Problem(8, 42)
    rng = np.random.RandomState(42)
    expected = np.stack([s + 0.01 * rng.randn(8, 8) for s in (1.0, 0.9)], axis=-1)
    np.testing.assert_array_equal(p.stack(p.y0), expected)
    assert not np.array_equal(p.stack(Problem(8, 43).y0), expected)


def test_reference_and_mol_rhs_identity_on_the_same_states():
    problem = Problem(8)
    operators, reaction = split(problem)
    assert rhs_identity(problem, 42, operators, reaction)["passed"]


@pytest.mark.parametrize("method", ["cn", "bdf2"])
def test_hooks_off_short_projection_and_shadow_availability(tmp_path, method):
    work = Cell(8, method, 1e-4)
    on, off = tmp_path / "on", tmp_path / "off"
    first = run_baseline(work, on, short=True)
    second = run_baseline(work, off, short=True, instruments=False)
    assert first["core_status"] == second["core_status"] == st.StatusCode.MAX_STEPS_REACHED
    for field in ("accepted", "rejected", "final_time", "endpoint_sha256"):
        assert first[field] == second[field], field
    assert first_difference(off / "attempts.jsonl.gz", on / "attempts.jsonl.gz") is None
    rows = list(read_rows(on / "attempts.jsonl.gz"))
    assert rows[-1]["proposal"]["attempted_next"] is None
    assert [row["proposal"]["attempted_next"] for row in rows[:-1]] == [row["h"] for row in rows[1:]]
    first_accepted = next(i for i, row in enumerate(rows) if row["accepted"])
    for row in rows[:first_accepted + 1]:
        assert row["shadow"]["ab2"] is None
        assert row["shadow"]["bdf2_pred"] is None
    if method == "cn":
        assert any(row["shadow"]["ab2"] is not None for row in rows[first_accepted + 1:])
    else:
        assert any(row["shadow"]["bdf2_pred"] is not None for row in rows[first_accepted + 1:])
    jax.clear_caches()
    st.clear_compiled_drivers()
