"""Synthetic checks of the registered PC-C0 offline replay."""

from itertools import product

import numpy as np

from benchmarks import pc_c0_replay as replay


def test_s_cause_partition_is_exhaustive_and_exclusive():
    counts = dict(S_aux=0, S_pri=0, S_both=0)
    for pc, pf, ac, af in product((False, True), repeat=4):
        primary = dict(converged=pc, finite=pf)
        auxiliary = dict(converged=ac, finite=af)
        cause = replay.rejection(False, 2.0, primary, auxiliary, 1)
        if cause != "S":
            continue
        expected = {"S_aux": pc and not (ac and af), "S_pri": not pc and ac and af,
                    "S_both": not pc and not (ac and af)}
        assert sum(expected.values()) == 1
        label = replay.s_cause(primary, auxiliary)
        assert expected[label]
        counts[label] += 1
    assert counts == {"S_aux": 6, "S_pri": 2, "S_both": 6}
    assert replay.rejection(True, 0.1, primary, auxiliary, 1) is None
    assert replay.rejection(False, 0.1, primary, auxiliary, 4) == "O-terminal"


def test_episodes_include_mixed_rejection_runs_and_count_intervening_e_episodes():
    cause = list("ASESAAEEASAS")
    h = np.ones(len(cause))
    h[[1, 9, 11]] = [0.02, 0.04, 0.05]
    assert replay.episode_pairs(cause, h) == [(3, 2.0, 1), (1, 1.25, 0)]


def test_controller_matches_the_pinned_core():
    gate = replay.controller_unit()
    assert gate["passed"], gate


def tiny_case():
    rows = np.zeros(48, dtype=replay.ROWS)
    rows["t"] = np.linspace(0, 0.56, len(rows))
    rows["h"] = np.linspace(0.01, 0.19, len(rows))
    rows["h"][0] = 0.034
    rows["h_prev"] = rows["h"]
    rows["stage"] = "cn"
    rows["rho"] = 800.0
    rows["error"] = 1e-7 * rows["h"] ** 2
    rows["cause"] = np.resize(list("AES"), len(rows))
    rows["valid"] = rows["cause"] != "S"
    rows["jvps"] = 10 + np.arange(len(rows))
    rows["load"] = np.arange(len(rows)) / 60
    case = replay.Case((64, "cn", "0.0001"), rows, 0.6, 1)
    return replay.Simulation.from_case(case, 1.0)


def constant_probability(h, *_):
    return np.full_like(h, 0.3)


def test_identity_arm_matches_baseline_bit_for_bit():
    sim = tiny_case()
    reps = [0, 1, 7]
    baseline = replay.simulate(sim, replay.BASELINE, constant_probability, reps)
    trial = replay.simulate(sim, replay.Arm("identity", "control"), constant_probability, reps)
    for key in baseline:
        assert trial[key].tobytes() == baseline[key].tobytes()


def test_analytic_cycle_regrows_by_1_125_until_the_retry_is_above_the_limit():
    sim = tiny_case()
    steps = []

    def trace(h, outcome):
        steps.append((h[0], "AES"[outcome[0]]))

    replay.simulate(sim, replay.BASELINE, lambda h, *_: h > 0.04, [0], trace=trace)
    first, retry, second, too_large = steps[:4]
    assert [s[1] for s in steps[:4]] == ["S", "A", "S", "S"]
    assert 0.04 < first[0] <= 0.04 / 0.225 < second[0]
    np.testing.assert_allclose([retry[0], second[0], too_large[0]],
                               [0.225 * first[0], 1.125 * first[0], 0.225 * second[0]], rtol=1e-14)


def test_vectorised_simulator_matches_each_replication_running_alone():
    sim = tiny_case()
    arm = replay.Arm("memory", "M", memory=(0.7, 5, 1.2))
    replications = [2, 5, 8, 11]
    batch = replay.simulate(sim, arm, constant_probability, replications)
    reference = [replay.simulate(sim, arm, constant_probability, [rep]) for rep in replications]
    for key, values in batch.items():
        np.testing.assert_array_equal(values, np.concatenate([r[key] for r in reference]))


def test_loto_holds_out_one_whole_case_per_fold():
    cases = ["cn loose", "cn tight", "bdf2 loose", "bdf2 tight"]
    folds = list(replay.leave_one_out(cases))
    assert [held for held, _ in folds] == cases
    for held, train in folds:
        assert train == [case for case in cases if case != held]
