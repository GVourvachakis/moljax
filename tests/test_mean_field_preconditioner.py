"""Dense and matrix-free checks for the experimental mean-field applies."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from benchmarks.pc_mean_field_study import Problem
from moljax.core.fft_nonperiodic import (
    laplacian_symbol_dirichlet,
    laplacian_symbol_neumann_cell,
)
from moljax.experimental import mean_field_preconditioner as mf

pytestmark = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="x64 study")


@pytest.mark.parametrize("name", ["hopf", "schnakenberg"])
def test_locality_and_jvp_blocks(name):
    p = Problem(name, 8, "periodic")
    u = p.stack(p.y0)
    jacobian = np.array(jax.jacfwd(p.reaction)(u)).reshape(64, 2, 64, 2)
    extracted = mf.pointwise_reaction_blocks(p.reaction, u)
    np.testing.assert_array_equal(jacobian[np.arange(64), :, np.arange(64), :], extracted)
    jacobian[np.arange(64), :, np.arange(64), :] = 0
    assert np.count_nonzero(jacobian) == 0


def dense(action, shape):
    n = np.prod(shape)
    vectors = jnp.eye(n).reshape(n, *shape)
    return np.asarray(jax.vmap(action)(vectors)).reshape(n, n).T


@pytest.mark.parametrize("kind", ["periodic", "dct"])
def test_homogeneous_matrix_and_gmres(kind):
    p = Problem("turing", 8, kind)
    u = p.steady
    gh = 0.3
    blocks = p.blocks(u)
    data = mf.prepare(blocks, p.symbol, p.diffusion, gh, kind=kind)

    def action(v):
        return p.assemble(v, blocks, gh)

    def inv(v):
        return mf.apply(v, data, method="mean_field", kind=kind)

    A, Pinv = dense(action, u.shape), dense(inv, u.shape)
    assert np.linalg.norm(A - np.linalg.inv(Pinv)) <= 1e-12 * np.linalg.norm(A)
    b = jax.random.normal(jax.random.PRNGKey(42), (u.size,), dtype=u.dtype)
    stats = mf.right_gmres(
        lambda x: action(x.reshape(u.shape)).ravel(),
        lambda y: inv(y.reshape(u.shape)).ravel(),
        b,
    )
    from benchmarks.pc_mean_field_analysis import classification

    assert stats["converged"] and not stats["breakdown"] and stats["iterations"] == 1
    assert classification(stats) == "valid"
    assert stats["physical_relative_residual"] < 1e-12


def test_circulant_optimality():
    p = Problem("hopf", 8, "periodic")
    u = p.stack(p.y0)
    gh = 0.3
    blocks = p.blocks(u)
    data = mf.prepare(blocks, p.symbol, p.diffusion, gh)
    A = dense(lambda x: p.assemble(x, blocks, gh), u.shape)
    P = np.linalg.inv(dense(lambda x: mf.apply(x, data, method="mean_field"), u.shape))
    rng = np.random.default_rng(42)
    minimum = np.linalg.norm(A - P)
    for i in range(20):
        kernel = rng.normal(size=(8, 8, 2, 2)) * 10 ** (-i % 8 - 7)
        C = np.stack(
            [np.roll(kernel, (y, x), axis=(0, 1)) for y, x in np.ndindex(8, 8)],
            axis=3,
        ).reshape(A.shape)
        assert minimum <= np.linalg.norm(A - P - C) + 1e-14


@pytest.mark.parametrize("kind", ["dct", "dst"])
def test_trig_projection(kind):
    n, m = 5, 6
    rng = np.random.default_rng(42)
    blocks = jnp.asarray(rng.normal(size=(n, m, 2, 2)))
    j, k = np.arange(n)[:, None], np.arange(n)[None, :]
    j2, q = np.arange(m)[:, None], np.arange(m)[None, :]
    if kind == "dct":
        Qn = np.cos(np.pi * (j + 0.5) * k / n) * np.sqrt((2 - (k == 0)) / n)
        Qm = np.cos(np.pi * (j2 + 0.5) * q / m) * np.sqrt((2 - (q == 0)) / m)
        symbol = laplacian_symbol_neumann_cell
    else:
        Qn = np.sin(np.pi * (j + 1) * (k + 1) / (n + 1)) * np.sqrt(2 / (n + 1))
        Qm = np.sin(np.pi * (j2 + 1) * (q + 1) / (m + 1)) * np.sqrt(2 / (m + 1))
        symbol = laplacian_symbol_dirichlet
    Q = np.kron(Qn, Qm)
    expected = np.einsum("jk,jab->kab", Q**2, blocks.reshape(n * m, 2, 2))
    np.testing.assert_allclose(
        mf.trig_reaction_means(blocks, kind).reshape(expected.shape), expected, rtol=0, atol=1e-14
    )
    spectrum = symbol(n, 1.0)[:, None] + symbol(m, 1.0)[None, :]
    B = np.kron(Q, np.eye(2))
    dd = np.array([0.1, 0.5])
    h = 0.2
    R = np.asarray(jax.scipy.linalg.block_diag(*blocks.reshape(n * m, 2, 2)))
    A = np.eye(n * m * 2) - h * (B @ np.diag((spectrum[..., None] * dd).ravel()) @ B.T + R)
    Ahat = (B.T @ A @ B).reshape(n * m, 2, n * m, 2)
    diagonal = jax.scipy.linalg.block_diag(*Ahat[np.arange(n * m), :, np.arange(n * m), :])
    P = B @ diagonal @ B.T
    data = mf.prepare(blocks, spectrum, jnp.asarray(dd), h, kind=kind)
    actual = dense(lambda x: mf.apply(x, data, method="mean_field", kind=kind), (n, m, 2))
    np.testing.assert_allclose(actual, np.linalg.inv(P), rtol=0, atol=1e-14)


def test_right_residual_at_convergence_and_cap(monkeypatch):
    import sys

    from moljax.experimental import pme_conditioning as pme

    original = pme._counted_gmres
    residual = pme._candidate_relative_residual
    names = ("basis", "triangular", "rotated_rhs")
    final_refs, residual_refs = [], []

    def spy_counted(*args, **kwargs):
        def collect(frame, event, _):
            if event == "return" and frame.f_code is original.__code__:
                final_refs.append(tuple(frame.f_locals[k] for k in names))

        previous = sys.getprofile()
        sys.setprofile(collect)
        try:
            return original(*args, **kwargs)
        finally:
            sys.setprofile(previous)

    def spy_residual(*args):
        residual_refs.append(args[3:6])
        return residual(*args)

    monkeypatch.setattr(pme, "_counted_gmres", spy_counted)
    monkeypatch.setattr(pme, "_candidate_relative_residual", spy_residual)
    A = jnp.array([[2.0, -0.5, 0.25], [0.1, 3.0, 0.75], [-0.2, 0.1, 5.0]])
    b = jnp.array([2.0, -0.125, 0.375])
    p = jnp.array([1.0, 0.25, 0.5])
    for cap in (1, 3):
        stats = mf.right_gmres(lambda x: A @ x, lambda y: p * y, b, cap=cap)
        assert stats["iterations"] == cap
        assert all(x is y for x, y in zip(final_refs[-1], residual_refs[-1], strict=True))
        assert len(residual_refs[-1][1]) == (stats["iterations"] if cap == 3 else cap)
        assert stats["converged"] == stats["physical_converged"] == (cap == 3)
        if cap == 3:
            assert stats["physical_relative_residual"] <= 1e-8
        assert abs(stats["final_relative_residual"] - stats["physical_relative_residual"]) < 1e-14


@pytest.mark.parametrize("kind", ["periodic", "dct", "dst"])
def test_jit_and_batch(kind):
    p = Problem("turing", 8, kind if kind != "dst" else "dct")
    u = p.stack(p.y0)
    data = mf.prepare(p.blocks(u), p.symbol, p.diffusion, 0.04, kind=kind)
    rhs = jnp.stack([u, 2 * u])
    for method in mf.METHODS if kind == "periodic" else mf.METHODS[:-1]:

        def invert(x, method=method):
            return mf.apply(x, data, method=method, kind=kind)

        actual = jax.jit(jax.vmap(invert))(rhs)
        assert np.isfinite(actual).all()
        np.testing.assert_allclose(actual[0], invert(u), rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(actual[1], 2 * invert(u), rtol=1e-14, atol=1e-14)


def test_sparse_recorder_matches_accepted_history():
    from unittest.mock import patch

    from benchmarks.pc_mean_field_study import AcceptedSamples
    from moljax.core import stepping
    from moljax.core.dt_policy import PIDParams

    p = Problem("hopf", 8, "periodic")
    pid = PIDParams(rtol=1e-4, atol=1e-6)

    def run(save_every):
        return jax.block_until_ready(
            stepping.adaptive_integrate(
                p.model,
                p.y0,
                0.0,
                0.15,
                0.01,
                method=stepping.IntegratorType.BDF2,
                max_steps=100,
                save_every=save_every,
                pid_params=pid,
                preconditioner=p.preconditioner,
            )
        )

    full = run(1)
    indices = np.array([1, 2, int(full.n_accepted)])
    with patch.object(stepping, "lax", AcceptedSamples(p, indices)):
        sampled = run(10)
    assert int(full.n_accepted) == int(sampled.n_accepted)
    assert int(full.n_rejected) == int(sampled.n_rejected)
    np.testing.assert_array_equal(p.stack(sampled.y_final), p.stack(full.y_final))
    np.testing.assert_array_equal(sampled.t_history[:3], full.t_history[indices])
    np.testing.assert_array_equal(sampled.dt_history[:3], full.dt_history[indices - 1])
    for name in ("u", "v"):
        np.testing.assert_array_equal(sampled.y_history[name][:3], full.y_history[name][indices])
        np.testing.assert_array_equal(
            sampled.y_history[name][3:6], full.y_history[name][indices - 1]
        )


def test_budget_uses_preregistered_drop_order_and_unpriced_subtotal():
    from benchmarks.pc_mean_field_study import MEASURE_LIMIT, budget_plan

    rows = [
        {"system": system, "N": n, "basis": "periodic", "rtol": rtol, "states": 20}
        for system, n in (("hopf", 64), ("gray_scott", 128))
        for rtol in (1e-4, 1e-6)
    ]
    prices = {
        tag: {"low_seconds": 200.0, "high_seconds": 200.0}
        for tag in ("hopf/64/periodic", "gray_scott/128/periodic")
    }
    plan = budget_plan(rows, prices, {})
    assert plan["drops"] == [["gray_scott", 128], ["tight", 0]]
    assert plan["predicted_seconds"] == [100_000, 50_000, 26_000]
    assert plan["predicted_seconds"][-1] > MEASURE_LIMIT
    assert "turing/64/dct" in plan["unpriced_grids"]


def solve(count, *, converged=True, residual=0.0, breakdown=False):
    return {
        "iterations": count,
        "converged": converged,
        "physical_relative_residual": residual,
        "breakdown": breakdown,
        "physical_converged": residual <= 1e-8,
    }


@pytest.mark.parametrize(
    ("record", "expected"),
    [
        (solve(400), "valid"),
        (solve(1, breakdown=True), "valid"),
        (solve(400, converged=False, residual=1, breakdown=True), "defective"),
        (solve(10, converged=False, residual=1, breakdown=True), "defective"),
        (solve(400, converged=False, residual=float("inf")), "defective"),
        (solve(17, converged=False, residual=1), "defective"),
        (solve(400, converged=False, residual=0), "defective"),
        (solve(33, converged=True, residual=1), "defective"),
        (solve(400, converged=False, residual=1), "censored"),
    ],
)
def test_a1_classification(record, expected):
    from benchmarks.pc_mean_field_analysis import classification

    assert classification(record) == expected
    assert "iterations" in record


def test_a1_censor_middle_pair_and_cap_ties():
    from benchmarks.pc_mean_field_analysis import count_median

    capped = solve(400, converged=False, residual=1)
    interval = count_median([solve(10), capped], 0)
    assert interval["median"] == interval["stored_median"] == 205
    assert interval["censored"]
    assert count_median([solve(400)], 0)["n_censored"] == 0
    assert count_median([solve(400), capped], 0)["n_censored"] == 1
    low = count_median([solve(10), capped], 0)
    assert low["median"] < count_median([solve(300), solve(300)], np.inf)["median"]


def test_a1_h8a_bound():
    from benchmarks.pc_mean_field_analysis import h8a

    capped = solve(400, converged=False, residual=1)
    assert h8a(solve(0), 0.1, rhs_zero=True) == "passed"
    assert h8a(solve(1), 0) == "passed"
    assert h8a(solve(3), 0) == "violation"
    assert h8a(capped, 0.9) == "violation"
    assert h8a(capped, 0.99) == "unassessable"


def test_a1_defective_imputations():
    from benchmarks.pc_mean_field_analysis import (
        FFT,
        MF,
        assess,
        comparison,
        laptop_timing_index,
        pairs,
        saturation,
    )

    defective = solve(20, converged=False, residual=1, breakdown=True)

    def state(mf_result, fft_result, **kwargs):
        return {
            "id": "test",
            "rtol": 1e-4,
            "system": "hopf",
            "basis": "periodic",
            "N": 64,
            "step": "3.0",
            "h_rho": 3.0,
            "relative_frobenius_defect": 0.0,
            "solves": {
                MF: {"gaussian": mf_result},
                FFT: {"gaussian": fft_result},
                "point_after_fft": {"gaussian": defective},
                "fft_after_point": {"gaussian": solve(10)},
            },
            "apply_seconds": {MF: {"median": 1}, FFT: {"median": 1}},
            "matvec_seconds": {"median": 1},
        } | kwargs

    row = state(defective, solve(400))
    assert comparison([row])["median_ratio"] == np.inf
    assert comparison([row])["no_more"] == 0
    assert comparison([state(solve(1), defective)])["median_ratio"] == np.inf
    timings = laptop_timing_index(timing_payload())
    assert list(pairs([row], MF, FFT, laptop_timings=timings)) == [np.inf]
    assert list(pairs([state(solve(1), defective)], MF, FFT, laptop_timings=timings)) == [np.inf]
    passing = state(solve(10), solve(100), apply_seconds={MF: {"median": 99}})
    assert assess([passing], [], True)["H6"]["supported"] is None
    h6 = assess([passing], [], True, laptop_costs=timing_payload())["H6"]
    assert h6["supported"] is True
    assert h6["median_apply_ratio"] == 1
    assert h6["median_estimated_time_ratios_on_H2_systems"] == {"hopf/64/3.0": 0.1}
    runner_cost = timing_payload()
    runner_cost["provenance"]["host"] = "GitHub-hosted runner"
    with pytest.raises(ValueError, match="separate laptop apply-cost stage"):
        assess([passing], [], True, laptop_costs=runner_cost)
    homo = state(defective, solve(1), rtol=None)
    assert assess([homo], [], True)["H1"]["supported"] is False
    finer = state(solve(20), solve(40), N=128)
    result = assess([row, finer], [], True)
    assert result["H3"]["comparisons"]["hopf/3.0/64-128"]["within_25_percent"] is False
    assert result["H4"]["supported"] is False
    assert not saturation([defective], [solve(1)], [defective], [solve(10)])["supported"]
    assert not saturation([solve(10)], [defective], [solve(1)], [defective])["supported"]


def timing_payload():
    from benchmarks.pc_mean_field_analysis import FFT, LAPTOP, LAPTOP_VERSIONS, MF

    samples = {"samples": 50, "median": 1.0, "iqr": 0.1}
    return {
        "stage": "laptop_apply_cost",
        "provenance": LAPTOP_VERSIONS
        | {
            "host": LAPTOP,
            "cpu_model": "AMD Ryzen 7 5800H",
            "backend": "cpu",
            "x64": True,
        },
        "records": [
            {
                "system": "hopf",
                "N": 64,
                "basis": "periodic",
                "method": arm,
                "apply": samples,
                "matvec": samples,
            }
            for arm in (MF, FFT)
        ],
    }


def test_nonfinite_action_and_zero_fft_pair_are_not_dropped():
    from benchmarks.pc_mean_field_analysis import FFT, MF, comparison
    from benchmarks.pc_mean_field_study import solve_with_status

    b = jnp.ones(2)

    def leaked(*_args):
        pytest.fail("Non-finite action must not enter GMRES")

    broken = solve_with_status(leaked, leaked, lambda v: v * jnp.nan, b)
    assert broken["classification"] == "defective"
    assert broken["status"] == "non-finite preconditioned action"
    result = comparison(
        [
            {
                "solves": {
                    MF: {"bad": broken, "zero": solve(0), "positive": solve(1)},
                    FFT: {"bad": solve(1), "zero": solve(0), "positive": solve(0)},
                }
            }
        ]
    )
    assert (result["pairs"], result["n_defective"], result["no_more"]) == (3, 1, 0)
    assert result["median_ratio"] == np.inf


def test_laptop_apply_cost_smoke():
    from benchmarks.pc_mean_field_analysis import is_laptop_environment, laptop_timing_index
    from benchmarks.pc_mean_field_study import environment, laptop_apply_cost, measurement_methods

    if not is_laptop_environment(environment()):
        pytest.skip("timing smoke requires the pinned laptop environment")
    timings = laptop_timing_index(laptop_apply_cost("hopf", 8, "periodic"))
    assert set(timings) == {
        ("hopf", 8, "periodic", arm) for arm in measurement_methods(8, "periodic")
    }


def test_a1_no_favourable_censor_or_defect_flip():
    from statistics import median

    from benchmarks.pc_mean_field_analysis import (
        FFT,
        MF,
        assess,
        comparison,
        count_median,
        h8a,
        laptop_timing_index,
        pairs,
        saturation,
    )

    timings = laptop_timing_index(timing_payload())
    config = {"system": "hopf", "basis": "periodic", "N": 64}
    rng = np.random.default_rng(42)
    patterns = [
        lambda: solve(3, converged=False, residual=1, breakdown=True),
        lambda: solve(400, converged=False, residual=float("inf")),
        lambda: solve(400, converged=False, residual=0),
        lambda: solve(5, converged=True, residual=1),
    ]

    def hide(count, defect):
        if defect >= 0:
            return patterns[defect]()
        if count > 400:
            return solve(400, converged=False, residual=1)
        return solve(count)

    for i in range(10_000):
        size = 1 + i % 8
        center = (240, 400, 380, 400) if i % 2 else (395, 400, 320, 400)
        true = rng.integers(-20, 21, size=(4, size)) + np.asarray(center)[:, None]
        masked = rng.choice([-1, 0, 1, 2, 3], p=[0.78, 0.06, 0.06, 0.05, 0.05], size=(4, size))
        a, b, c, d = masked_counts = [
            [hide(int(v), int(flag)) for v, flag in zip(group, flags, strict=True)]
            for group, flags in zip(true, masked, strict=True)
        ]
        rows = [
            config | {"solves": {MF: {"g": x}, FFT: {"g": y}}} for x, y in zip(a, b, strict=True)
        ]
        h2 = comparison(rows)
        if h2["median_ratio"] <= 0.6 and h2["no_more"] >= 0.9 * size:
            assert median(true[0] / true[1]) <= 0.6
            assert np.count_nonzero(true[0] <= true[1]) >= 0.9 * size

        if median(pairs(rows, MF, FFT, laptop_timings=timings)) <= 1:
            assert median(true[0] / true[1]) <= 1

        small = rng.integers(1, 4, size=size)
        masked_small = [hide(int(v), int(flag)) for v, flag in zip(small, masked[0], strict=True)]
        homo = config | {
            "rtol": None,
            "relative_frobenius_defect": 0.0,
            "id": "test",
            "step": "1.0",
            "solves": {MF: dict(enumerate(masked_small))},
        }
        # H1 and H8a cannot be made to pass by replacing a valid count with a defect.
        homo["solves"][MF] = {str(k): v for k, v in homo["solves"][MF].items()}
        if assess([homo], [], True)["H1"]["supported"]:
            assert max(small) <= 2
        for record, count in zip(masked_small, small, strict=True):
            if h8a(record, 0) == "passed":
                assert count <= 2

        split, fft = count_median(a, 0), count_median(b, np.inf)
        if not fft["censored"] and split["median"] > fft["median"]:
            assert median(true[0]) > median(true[1])
        if (
            not split["censored"]
            and not fft["censored"]
            and not (split["n_defective"] or fft["n_defective"])
        ):
            assert split["median"] == median(true[0]) and fft["median"] == median(true[1])
        if saturation(*masked_counts)["supported"]:
            assert median(true[1]) <= 1.25 * median(true[0])
            assert median(true[3]) >= 1.25 * median(true[2])


def test_a1_numpy_chemistry_and_fallback():
    from benchmarks.pc_mean_field_analysis import covariates, reaction_blocks, spatial_terms

    for system in ("hopf", "turing", "schnakenberg", "gray_scott"):
        p = Problem(system, 8, "periodic")
        state = p.stack(p.y0)
        np.testing.assert_allclose(p.blocks(state), reaction_blocks(system, state), atol=1e-12)

    p = Problem("hopf", 8, "periodic")
    blocks = jnp.broadcast_to(jnp.eye(2), (8, 8, 2, 2))
    spatial = spatial_terms(np.asarray(blocks), p.grid.dx, np.asarray(p.diffusion), p.kind)
    derived = covariates(spatial, 1.0, p.kind)
    data = mf.prepare(blocks, p.symbol, p.diffusion, 1.0)
    assert derived["fallback_modes"] == derived["midrange_fallback_modes"] == 1
    assert int(data[4]) == int(data[5]) == 1
    x = jnp.ones((8, 8, 2))
    for arm in ("mean_field", "mean_field_midrange"):
        np.testing.assert_allclose(mf.apply(x, data, method=arm), x, atol=1e-14)


def test_a1_host_gate_uses_matrix_order_and_classification():
    from benchmarks.pc_mean_field_analysis import host_gate

    h1 = solve(1) | {"homogeneous": True}
    visited = solve(400) | {"homogeneous": False}
    capped = solve(400, converged=False, residual=1) | {"homogeneous": False}
    reference = {"steady": h1, "visited": visited}
    jobs = {20: {"steady": h1, "visited": capped}, 3: reference, 5: reference}
    assert host_gate(jobs) == {"reference": 3, "pool": [3, 5], "separate": [20]}


def test_archive_scan_does_not_read_nested_runs_or_pilots(tmp_path):
    import json

    from benchmarks.pc_mean_field_analysis import archive_rows

    tag = "hopf_64_periodic_cn_0.0001"
    name = tag + ".json"
    remote = tmp_path / "runner" / "123"
    artifact = remote / ("pc-state-" + tag)
    artifact.mkdir(parents=True)
    metadata = {"id": tag, "system": "hopf", "states": 0}
    (tmp_path / name).write_text(json.dumps(metadata | {"accepted": 10}))
    (artifact / name).write_text(json.dumps(metadata | {"accepted": 11}))
    (tmp_path / "pilot_anchor.json").write_text("sealed, not an archive")
    assert archive_rows(tmp_path)[tag][0]["accepted"] == 10
    assert archive_rows(remote)[tag][0]["accepted"] == 11
