"""Reconstruction, numerical-range bounds and frozen-attempt tap tests."""

import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from benchmarks import gmres_basis_growth_gpu as gpu
from benchmarks import pc_p0_krylov_flags as pilot
from moljax.core import newton_krylov as nk


@pytest.fixture(autouse=True)
def x64():
    original = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", original)


def test_cycle_body_and_anchors():
    source = inspect.getsource(nk._gmres_cycle)
    edited = pilot.recording_source(source)
    assert pilot.section(source, "    def body(state):", pilot.CYCLE_LOOP) == pilot.section(
        edited, "    def body(state):", pilot.TAPPED_LOOP
    )
    for anchor, _ in pilot.CYCLE_EDITS:
        for bad in (source.replace(anchor, ""), source + "\n" + anchor):
            with pytest.raises(ValueError, match="Missing or duplicate"):
                pilot.recording_source(bad)


def fixture_system(kind):
    rng = np.random.default_rng(20261212)
    n = 64
    b = rng.normal(size=n)
    if kind == "short":
        return np.diag(np.linspace(1.0, 2.0, n)), b
    off_diagonal = -0.75
    if kind == "complex":
        off_diagonal += 0.08j
        b = b + 1j * b[::-1]
    return np.eye(n) + np.diag(np.full(n - 1, off_diagonal), 1), b


def arnoldi(matrix, rhs, k):
    """Independent host CGS2 using only the already-built vectors."""
    vectors = np.zeros((rhs.size, k + 1), dtype=rhs.dtype)
    vectors[:, 0] = rhs / np.linalg.norm(rhs)
    raw = np.zeros((k + 1, k), dtype=rhs.dtype)
    for j in range(k):
        w = matrix @ vectors[:, j]
        previous = vectors[:, :j + 1]
        for _ in range(2):
            coefficients = previous.conj().T @ w
            raw[:j + 1, j] += coefficients
            w -= previous @ coefficients
        raw[j + 1, j] = length = np.linalg.norm(w)
        vectors[:, j + 1] = w / length
    return vectors, raw


@pytest.mark.parametrize("kind", ["short", "real", "complex"])
def test_cycle_bitwise_reconstruction_and_residual(kind):
    matrix, rhs = fixture_system(kind)
    captures = []

    def tap(*values):
        captures.append(pilot.Cycle.from_tap(*values))

    def solve(cycle, a, b):
        return cycle(lambda v: a @ v, b, jnp.zeros_like(b), 50,
                     nk.NKParams().krylov_tol * jnp.linalg.norm(b))

    expected = jax.block_until_ready(jax.jit(lambda a, b: solve(nk._gmres_cycle, a, b))(matrix, rhs))
    tapped = pilot.recording_cycle(tap)
    actual = jax.block_until_ready(jax.jit(lambda a, b: solve(tapped, a, b))(matrix, rhs))
    jax.effects_barrier()
    assert all(gpu.bitwise(a, b) for a, b in zip(expected, actual, strict=True))
    cycle, = captures
    vectors, raw = arnoldi(matrix, rhs, cycle.k)
    assert np.linalg.norm(cycle.hessenberg - raw) <= 1e-12 * np.linalg.norm(raw)
    defect = matrix @ vectors[:, :-1] - vectors @ cycle.hessenberg
    assert np.linalg.norm(defect, 2) <= 1e-12 * np.linalg.norm(matrix, 2)
    assert abs(np.prod(pilot.residual_ratios(cycle.hessenberg)) - cycle.gk / cycle.beta) <= 1e-10


@pytest.mark.parametrize(("matrix", "known"), [
    (np.diag([1, 2, 4]), 1),
    (np.diag([-2, 1, 3]), 0),
    (np.diag([1 + 1j, 1 - 1j, 3]), 1),
    (np.diag([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j]), -1),
    *[(np.array([[1, 0], [c, 1]]), 1 - c / 2) for c in (1, 2.5, 4)],
])
def test_signed_distance(matrix, known):
    result = pilot.signed_distance(matrix)
    assert result["s_lower"] <= known + 1e-14
    assert result["s_upper"] >= known - 1e-14
    if known:
        assert result["s_upper"] - result["s_lower"] <= 1e-3 * np.linalg.norm(matrix, 2)
    assert result["verdict"] == ("inside" if known < 0 else "outside" if known > 0 else "undetermined")


def test_small_evaluation_budget():
    result = pilot.signed_distance(np.array([[1, 0], [2, 1]]), budget=10)
    assert result["verdict"] == "undetermined"
    assert result["evaluations"] == 10


def grid_verdict(matrix, angles):
    """Check all grid angles, bounding the minimum by a fixed Rayleigh quotient per block."""
    hermitian = matrix.conj().T
    for block in np.array_split(angles, 32):
        theta = block[block.size // 2]
        rotation = np.exp(-1j * theta)
        values, vectors = np.linalg.eigh((rotation * matrix + rotation.conjugate() * hermitian) / 2)
        if values[0] > 0:
            return "outside"
        v = vectors[:, 0]
        upper = (np.exp(-1j * block) * np.vdot(v, matrix @ v)).real
        for angle in block[upper >= -64 * np.finfo(float).eps * np.linalg.norm(matrix, 2)]:
            rotation = np.exp(-1j * angle)
            if np.linalg.eigvalsh((rotation * matrix + rotation.conjugate() * hermitian) / 2)[0] > 0:
                return "outside"
    return "inside"


def test_signed_distance_dense_grid():
    rng = np.random.default_rng(20261219)
    grid = np.arange(200_000) * (2 * np.pi / 200_000)
    sides = set()
    for i in range(200):
        raw = (rng.normal(size=(20, 20)) + 1j * rng.normal(size=(20, 20))) / np.sqrt(40)
        shift = (0.25 + 2.25 * (i % 20) / 19) * np.exp(1j * rng.uniform(0, 2 * np.pi))
        matrix = raw + shift * np.eye(20)
        computed = pilot.signed_distance(matrix)["verdict"]
        reference = grid_verdict(matrix, grid)
        assert computed in (reference, "undetermined")
        sides.add(computed)
    assert {"inside", "outside"} <= sides


def test_step_and_cycle_bounds():
    rng = np.random.default_rng(20261219)
    for _ in range(5):
        matrix = rng.normal(size=(30, 30))
        rhs = rng.normal(size=30)
        vectors, raw = arnoldi(matrix, rhs, 12)
        for k in range(1, 13):
            h = raw[:k + 1, :k]
            ratios = pilot.residual_ratios(h)
            beta = np.linalg.norm(rhs)
            cycle = pilot.Cycle(h, vectors[:, :k + 1].T @ vectors[:, :k + 1],
                                beta, beta * np.prod(ratios), 12)
            row = pilot.analyse(cycle)
            slack = 1e-12 * row["h_norm"]
            assert row["sigma_min"] <= row["step_bound"] + slack
            assert max(0, row["s_lower"]) <= row["sigma_min"] + slack
            assert max(0, row["s_lower"]) <= row["cycle_bound"] + slack


@pytest.mark.parametrize("arm", ["A0", "A1"])
@pytest.mark.parametrize("stage", ["cn", "bdf2"])
def test_replay_matches_counted_steps(arm, stage):
    problem = gpu.Problem(gpu.CONFIGS[stage == "bdf2"], 8)
    start = problem.initial_state(42)
    previous = problem.initial_state(43)
    sample = dict(start=start, previous=previous, record=dict(stage=stage, t=0.01, h=0.01, h_prev=0.01))
    args = pilot.replay_args(problem, sample)
    recorder = pilot.Recorder()
    pair = pilot.replayer(problem, stage, arm, pilot.recorded_steps(recorder))
    actual = recorder.replay(pair, args)
    counted = gpu.steps("D0" if arm == "A0" else "D1", counted=True)
    reference = jax.block_until_ready(pilot.replayer(problem, stage, arm, counted)(*args))
    for role, seen, (state, stats, work) in zip(pilot.ROLES, actual, reference, strict=True):
        assert all(gpu.bitwise(a, b) for a, b in zip(
            jax.tree.leaves(seen), jax.tree.leaves((state, stats)), strict=True
        ))
        counts = dict(zip(gpu.WORK, map(int, work), strict=True))
        assert recorder.counts(role) == {field: counts[field] for field in pilot.REPLAY_FIELDS}


@pytest.mark.parametrize("method", ["cn", "be", "bdf2"])
def test_split_agrees_with_dense_jacobian(method):
    problem = gpu.Problem(gpu.CONFIGS[method == "bdf2"], 8)
    start, previous = (problem.initial_state(seed) for seed in (42, 43))
    sample = dict(
        start=start, previous=previous,
        record=dict(stage=method, t=0.01, h=0.014, h_prev=0.01),
    )
    args = pilot.replay_args(problem, sample)
    x, _ = pilot.ravel_pytree(start)
    role = "auxiliary" if method == "be" else "primary"
    evaluate, product, inverse = pilot.linear_system(problem, method, role, args, x)
    dense = np.asarray(jax.jit(lambda: jax.vmap(inverse, in_axes=1, out_axes=1)(jax.jacfwd(evaluate)(x)))())
    blocks = pilot.Blocks.from_state(start)

    def action(v):
        return inverse(product(v))

    b, c, u, g = blocks.actions(action)
    i, ghosts = blocks.interior, blocks.ghosts
    for op, rows, columns in ((b, i, i), (c, ghosts, i), (u, i, ghosts), (g, ghosts, ghosts)):
        actual = np.asarray(jax.jit(jax.vmap(op, in_axes=1, out_axes=1))(jnp.eye(columns.size)))
        np.testing.assert_allclose(actual, dense[np.ix_(rows, columns)], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dense[np.ix_(i, ghosts)], 0, atol=1e-12)
    np.testing.assert_allclose(dense[np.ix_(ghosts, ghosts)], np.eye(ghosts.size), rtol=1e-12, atol=1e-12)
    identity, _ = pilot.operator_identity(evaluate, action, inverse, x, 1.0)
    assert identity["passed"]
    structure = pilot.structure_gate(jax.jit(u), jax.jit(g), ghosts.size, x.dtype,
                                     identity["operator_norm_estimate"])
    assert structure["passed"]
    assert structure["lambda_g"] == pytest.approx(1.0, rel=1e-12)
    norm, right, left, products, status = pilot.ghost_singular_pair(c, i.size, ghosts.size)
    assert status == "converged"
    assert products <= 300
    assert norm == pytest.approx(np.linalg.norm(dense[np.ix_(ghosts, i)], 2), rel=1e-8)
    np.testing.assert_allclose(c(jnp.asarray(right)), norm * left, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(("a", "c", "inside"), [(1.0, 1.0, False), (1.0, 2.5, True),
                                              (-2.0, 0.1, True), (1 + 1j, 2.0, False),
                                              (1 + 1j, 3.0, True)])
def test_ghost_lemma(a, c, inside):
    assert pilot.ghost_lemma(c, a)["holds"] == inside
    result = pilot.signed_distance(np.array([[a, 0], [c, 1]]))
    assert result["verdict"] == ("inside" if inside else "outside")


def test_schnakenberg_reaction_jacobian():
    problem = gpu.Problem(gpu.CONFIGS[0], 8)
    shape = problem.initial_state(42)["u"].shape
    point = jnp.array([1.23, 0.83])

    def uniform_rhs(value):
        state = {name: jnp.full(shape, entry) for name, entry in zip(("u", "v"), value, strict=True)}
        rhs = problem.model.rhs(state, 0.0)
        return jnp.asarray([rhs[name][2, 2] for name in ("u", "v")])

    actual = pilot.reaction_jacobian(*np.asarray(point), problem.model.params["gamma"])
    np.testing.assert_allclose(actual, jax.jacfwd(uniform_rhs)(point), rtol=1e-14)


def test_corrected_cycle_bound():
    rng = np.random.default_rng(20261220)
    for shift in (-4.0, 0.0, 4.0):
        matrix = rng.normal(size=(30, 30))
        matrix = (matrix + matrix.T) / 2 + shift * np.eye(30)
        rhs = rng.normal(size=30)
        vectors, raw = arnoldi(matrix, rhs, 12)
        for k in range(1, 13):
            h = raw[:k + 1, :k]
            beta = np.linalg.norm(rhs)
            cycle = pilot.Cycle(h, vectors[:, :k + 1].T @ vectors[:, :k + 1],
                                beta, beta * np.prod(pilot.residual_ratios(h)), 12)
            row = pilot.analyse(cycle, attribution=True)
            eigenvalues = np.linalg.eigvalsh((h[:k] + h[:k].T) / 2)
            exact_distance = max(0, eigenvalues[0], -eigenvalues[-1])
            assert exact_distance <= row["corrected_cycle_bound"] + 1e-12 * row["h_norm"]
            if k >= 5:
                assert row["prefix5_s_lower"] <= row["prefix5_s_upper"]
            assert len(row["rho_profile"]) == k


def test_numpy_json_round_trip(tmp_path):
    path = tmp_path / "scalars.json"
    values = {"list": [np.bool_(True), np.int64(13), np.float32(0.5), np.longdouble(np.inf)]}
    pilot.dump(path, pilot.clean_numbers(values))
    assert pilot.read(path) == {"list": [True, 13, 0.5, None]}


def test_script_provenance_hashes_the_runner():
    from pathlib import Path

    identity = pilot.provenance()
    assert identity["script_sha256"] == gpu.sha(Path(pilot.__file__))
    assert identity["helper_script_sha256"] == gpu.sha(Path(gpu.__file__))
