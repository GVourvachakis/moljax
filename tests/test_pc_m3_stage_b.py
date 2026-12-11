"""N=8 replay checks and synthetic guards for the Stage B measurements."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from benchmarks import pc_m2_smoke as smoke
from benchmarks import pc_m2_worker as worker
from benchmarks import pc_m3_stage_b as study
from moljax.core import newton_krylov as nk
from moljax.core import stepping as st


@pytest.fixture(autouse=True)
def x64():
    previous = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", previous)


@pytest.mark.parametrize(
    "method,arm", [(m, a) for m in ("cn", "bdf2") for a in ("B0", "B1", "B2")] + [("cn", "BX")]
)
def test_observer_and_unobserved_loop_are_bitwise(method, arm):
    # BX has no stock-core code path. Its reference is the core loop with the same LU correction.
    tag = study.TIMED[0] if arm == "BX" else f"turing_64_periodic_{method}_0.0001_D1"
    problem, method_id, pid = worker.setup(study.CASES[tag] | {"N": 8})
    counts = study.Totals()
    observed, unobserved, observer = study.make_drivers(problem, method_id, pid, arm, counts, 64, 1)
    # The N=8 Schnakenberg fixture is stiffer than the Turing smoke states.
    # Keep it inside the same 64-step cap without changing the registered run.
    args = (problem.y0, 0.0, 0.004 if arm == "BX" else 0.06, 0.01)
    reference = jax.block_until_ready(unobserved(*args))
    measured = jax.block_until_ready(observed(*args))
    jax.effects_barrier()
    observer.finish(measured.status)
    assert int(reference.status) == st.StatusCode.SUCCESS
    assert smoke.bitwise(reference, measured)
    assert len(counts.h) == int(reference.n_accepted) > 0
    assert sum(counts.causes.values()) == int(reference.n_rejected)
    assert counts.counts["jvps"] == 0 if arm == "BX" else counts.counts["jvps"] > 0


def test_trace_supplies_tolerance_without_changing_the_cycle():
    x = jnp.zeros(24)
    b = jnp.ones_like(x)
    diagonal = jnp.linspace(1.0, 20.0, len(x))

    def op(v):
        return diagonal * v

    trace = study.history_cycle()
    expected = nk._gmres_cycle(op, b, x, 12, 0.0)
    trial, used, history = trace(op, b, x, 12, 0.0)
    assert smoke.bitwise(expected, (trial, used))
    tolerance = study.fixed_tolerance(np.asarray(history), 5)
    assert tolerance is not None
    assert int(nk._gmres_cycle(op, b, x, 10, tolerance)[1]) == 5
    assert int(nk._gmres_cycle(op, b, x, 12, tolerance)[1]) == 5
    assert study.fixed_tolerance([2.0, 1.0, 1.0], 2) is None


def test_job_matrix_and_small_output_roundtrip(tmp_path):
    assert len(study.JOBS) == len(set(study.JOBS)) == 31
    assert study.JOBS[-1] == (study.TIMED[0], "BX")
    fields = {"u": np.arange(6.0).reshape(2, 3)}
    data = {"endpoint_sha256": study.obs.digest(fields), "status": "complete"}
    path = tmp_path / "sample.npz"
    study.save_result(path, data, fields)
    observed, actual = study.read_result(path)
    assert observed == data
    np.testing.assert_array_equal(actual["u"], fields["u"])


def test_registered_comparisons_and_missing_data():
    from benchmarks import pc_m3_stage_b_summary as summary

    rows = {
        k: {
            "status": "complete",
            "counts": {"jvps": 100 if k[1] == "B0" else 75},
            "accepted": 3,
            "rejected": 1,
            "causes": {"S": 10 if k[1] == "B0" else 1},
        }
        for k in study.JOBS
    }
    timing = {
        c: {
            "arms": {
                a: {
                    "complete": True,
                    "minimum": 5.0,
                    "maximum": 4.0 if a != "B0" else 5.0,
                    "median": 5.0,
                }
                for a in (("B0", "B1", "B2") if c in study.TIMED else ("B0", "B1"))
            }
        }
        for c in study.TIMED + study.CONTROLS
    }
    e = {c: {a: {"B0": 0.1, "B1": 0.2, "B2": 0.19} for a in ("B0", "B2")} for c in summary.LOW}
    result = summary.registered(rows, timing, e)
    assert all(v["status"] == "pass" for v in result.values())
    assert "restart-free" in summary.decision(result)
    timing[study.TIMED[0]]["arms"]["B1"]["maximum"] = 5.0
    rows[study.PRIMARY[0], "B1"]["status"] = "missing"
    for key in summary.LOW[:2]:
        e[key]["B2"]["B0"] = 0.5
    result = summary.registered(rows, timing, e)
    assert result["HB1"]["status"] == "not assessable"
    assert result["HB3"]["status"] == "fail"
    assert result["HB4"]["status"] == "not assessable"


def test_short_warmup_and_other_horizon_use_one_executable(monkeypatch):
    monkeypatch.setattr(study.plan, "MAX_STEPS", 64)
    problem, method, pid = worker.setup(study.CASES[study.CONTROLS[-1]] | {"N": 8})
    executable = study.timed_driver(problem, method, pid, "B1")
    result = jax.block_until_ready(executable(problem.y0, 0.0, 0.09, 0.01))
    assert int(result.status) == st.StatusCode.SUCCESS
    assert float(result.t_final) == 0.09
