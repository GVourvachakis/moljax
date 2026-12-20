"""Replay failure-aware CN/BDF2 step control on the frozen PC-M2 attempt streams."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import platform
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

DT_MIN, DT_MAX = 1e-12, 1.0
REPLICATIONS = 100
STREAMS = {
    (64, "bdf2", "0.0001"): ("fb5e8db3759d958bbff41c6b9db6d958b35cc3aafefd02c355a03da422dc4a39", (15290, 7631)),
    (64, "bdf2", "1e-06"): ("dca6a89032ea18ca0666f6e62f1cef071089f3c98a80af63b931d19d52f5c818", (20802, 7765)),
    (64, "cn", "0.0001"): ("9f9bcda0e150106ceb74ae6972f195725621c0f20431e6d19ddee161aa2aa8fe", (12464, 6167)),
    (64, "cn", "1e-06"): ("e4f98dfddb50574d86e9f4604ed33c1242dc21c395048c38cf9388c534d4a8c7", (16121, 5340)),
    (128, "bdf2", "0.0001"): ("978c36ddb6e99601c5a16423395e9a14a35510e741f0613838588b0f5c71ffc7", None),
    (128, "bdf2", "1e-06"): ("8456b26efb69555c0c2c778441e253e4516f68c8b580ad3e0b925f200376cd5b", None),
    (128, "cn", "0.0001"): ("0c9ef8eba3e1988e3826cb3953ab09db4e4015e8b2b8c8c065acf8dfa3f948cb", None),
    (128, "cn", "1e-06"): ("3613b133b666fa53ea4baf0b7fa90d86f95bd202a9a3c1157f23bfef9fa1e9c9", None),
}
ROWS = np.dtype([
    ("t", "f8"), ("h", "f8"), ("h_prev", "f8"), ("rho", "f8"), ("error", "f8"),
    ("cause", "U10"), ("stage", "U12"), ("s_cause", "U6"), ("valid", "?"),
    ("load", "f8"), ("exhausted", "?"), ("jvps", "i8"), ("aux_jvps", "i8"), ("residuals", "i8"),
])
FEATURES = ("log_h", "bdf2", "log_rho_last", "K_prev", "exhausted_prev", "log_h_over_h_prev")
MODELS = {"M0": 2, "M1": 3, "M2": 6}
SOURCE_RUN = 47703751061
EXPECTED_VERSIONS = {"python": "3.12.3", "jax": "0.11.2", "jaxlib": "0.11.2",
                     "numpy": "2.5.4", "scipy": "1.18.1"}


@dataclass
class Case:
    key: tuple[int, str, str]
    rows: np.ndarray
    final_time: float
    prefix: int

    @property
    def name(self):
        size, method, tolerance = self.key
        return f"schnakenberg_{size}_periodic_{method}_{tolerance}_D1"


def rejection(accepted, error, primary, auxiliary, status):
    """PC-M2's raw cause, including JSON null on acceptance."""
    if accepted:
        return None
    if status != 1:  # StatusCode.RUNNING at the archive commit.
        return "O-terminal"
    if not primary["converged"] or not auxiliary["converged"] or not auxiliary["finite"]:
        return "S"
    if primary["finite"] and np.isfinite(error) and error > 1:
        return "E"
    return "O"


def s_cause(primary, auxiliary):
    auxiliary_ok = auxiliary["converged"] and auxiliary["finite"]
    if primary["converged"] and not auxiliary_ok:
        return "S_aux"
    if not primary["converged"] and auxiliary_ok:
        return "S_pri"
    return "S_both"


def load_case(history, key):
    case = Case(key, np.empty(0, ROWS), 0.0, 0)
    folder = history / f"pc-m2-trajectory-{case.name}"
    stream = folder / "attempts.jsonl.gz"
    checksum = hashlib.sha256()
    with stream.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(chunk)
    digest = checksum.hexdigest()
    expected_hash, expected_counts = STREAMS[key]
    if digest != expected_hash:
        raise ValueError(f"{case.name}: stream SHA-256 {digest} != {expected_hash}")
    check = dict(case=case.name, sha256=digest, consecutive_ids=True,
                 cause_mismatches=0, accepted_time_mismatches=0)
    meta = json.loads((folder / "trajectory.json").read_text())
    if meta["id"] != case.name or not meta["complete"]:
        raise ValueError(f"{case.name}: trajectory metadata does not identify a complete run")
    case.final_time = float(meta["final_time"])
    last_t = -np.inf
    records = []
    with gzip.open(stream, "rt", encoding="utf-8") as source:
        for index, row in enumerate(map(json.loads, source)):
            primary, auxiliary = row["primary"], row["auxiliary"]
            accepted = row["accepted"]
            error, t, h = float(row["error_ratio"]), row["t"], row["h"]
            cause = rejection(accepted, error, primary, auxiliary, row["status"])
            check["cause_mismatches"] += cause != row["cause"]
            check["consecutive_ids"] &= index == row["id"]
            if accepted:
                check["accepted_time_mismatches"] += t < last_t
                last_t = t
                if not case.prefix:
                    case.prefix = index + 1
            records.append((
                t, h, row["h_prev"], float(row["h_rho"]) / h if accepted else np.nan,
                error, "A" if accepted else row["cause"], row["stage"],
                s_cause(primary, auxiliary) if row["cause"] == "S" else "",
                all(s["converged"] and s["finite"] for s in (primary, auxiliary)),
                max(s["first_krylov_iterations"] for s in (primary, auxiliary)) / 60,
                any(s["krylov_budget_exhausted"] for s in (primary, auxiliary)),
                primary["jvps"] + auxiliary["jvps"],
                auxiliary["jvps"],
                primary["residual_evaluations"] + auxiliary["residual_evaluations"],
            ))
    case.rows = np.array(records, dtype=ROWS)
    counts = len(case.rows), int(np.count_nonzero(case.rows["cause"] == "S"))
    check.update(attempts=counts[0], solver_rejections=counts[1], expected_counts=expected_counts,
                 pass_counts=expected_counts is None or counts == expected_counts)
    check["passed"] = (check["pass_counts"] and check["consecutive_ids"] and case.prefix > 0
                       and check["cause_mismatches"] == check["accepted_time_mismatches"] == 0)
    return case, check


def proposal(h, error, previous_error, accepted, valid, growth=5.0):
    """Compose the PI/reject branch, implicit limiter, and driver's reject floor."""
    safe = np.maximum(error, 1e-10)
    with np.errstate(invalid="ignore", over="ignore"):
        pi = ((1.0 / safe) ** 0.35 * (np.maximum(previous_error, 1e-10) / safe) ** 0.2) * 0.9
        shrink = 0.9 * (1.0 / np.maximum(error, 1.0)) ** 0.35
    factor = np.where(accepted, np.clip(pi, 0.2, growth), np.clip(shrink, 0.2, 1.0))
    adaptive = np.clip(h * factor, DT_MIN, DT_MAX)
    robust = np.clip(np.where(valid, adaptive, 0.5 * adaptive), DT_MIN, DT_MAX)
    return np.where(accepted, robust, np.maximum(0.5 * robust, DT_MIN))


def controller_unit():
    """Compare the NumPy copy with JAX's pinned controller on 10,000 inputs."""
    import jax
    import jax.numpy as jnp

    from moljax.core import dt_policy as core

    rng = np.random.default_rng(20261220)
    size = 10_000
    h = np.power(10.0, rng.uniform(-14, 1, size))
    error, previous = (np.power(10.0, rng.uniform(-14, 6, size)) for _ in range(2))
    flags = rng.random((4, size)) < 0.8
    valid = flags.all(axis=0)
    accepted = (error <= 1) & valid
    settings = core.PIDParams()

    def reference(h, error, previous, accepted, valid):
        state = core.create_initial_controller_state()._replace(prev_err_ratio=previous)
        base, _ = jax.lax.cond(
            accepted, lambda: core.pid_controller_dt(h, error, state, settings, 2),
            lambda: core.handle_rejected_step(h, error, state, settings, 2),
        )
        stats = core.NKStats(valid, 0, 0, 0.0)
        dt = core.implicit_robustness_dt(base, stats, settings.dt_min, settings.dt_max)
        dt = jnp.clip(dt, settings.dt_min, settings.dt_max)
        return jnp.where(accepted, dt, jnp.maximum(0.5 * dt, settings.dt_min))

    original_x64 = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        expected = np.asarray(jax.jit(jax.vmap(reference))(h, error, previous, accepted, valid))
    finally:
        jax.config.update("jax_enable_x64", original_x64)
    actual = proposal(h, error, previous, accepted, valid)
    relative = float(np.max(np.abs(actual - expected) / expected))
    tolerance = 4 * np.finfo(float).eps
    return dict(inputs=size, seed=20261220, max_relative_difference=relative,
                tolerance=tolerance, passed=bool(relative <= tolerance))


def preceding_accepts(rows):
    accepted = np.flatnonzero(rows["cause"] == "A")
    return accepted, np.searchsorted(accepted, np.arange(len(rows)), side="left") - 1


def controller_replay(case):
    rows = case.rows
    accepted, prior = preceding_accepts(rows)
    last_error = np.where(prior >= 0, rows["error"][accepted[prior]], 1.0)
    expected = proposal(rows["h"], rows["error"], last_error, rows["cause"] == "A", rows["valid"])[:-1]
    observed = rows["h"][1:]
    last_span = case.final_time - rows["t"][-1]
    clamped = bool(observed[-1] == last_span and expected[-1] > last_span)
    relative = np.abs(expected - observed) / observed
    include = np.ones(len(relative), dtype=bool)
    include[-1] = not clamped
    mismatch = include & (~np.isfinite(relative) | (relative > 1e-12))
    classes = []
    for stage in np.unique(rows["stage"]):
        for cause in np.unique(rows["cause"][:-1][mismatch]):
            mask = mismatch & (rows["stage"][:-1] == stage) & (rows["cause"][:-1] == cause)
            if np.any(mask):
                classes.append(dict(stage=str(stage), cause=str(cause), mismatches=int(mask.sum()),
                                    first_id=int(np.flatnonzero(mask)[0])))
    checked, matches = int(include.sum()), int(include.sum() - mismatch.sum())
    return dict(case=case.name, checked=checked, matched=matches, match_rate=matches / checked,
                excluded_final_clamp=clamped, mismatch_classes=classes, passed=matches / checked >= 0.995)


def episode_pairs(cause, h):
    """Return pairs of S-episode anchors and the E-episode counts between them."""
    accepted = e_episodes = 0
    previous = None
    pairs = []
    for i, label in enumerate(cause):
        if label == "A":
            accepted += 1
        elif i == 0 or cause[i - 1] == "A":
            if label == "E":
                e_episodes += 1
            if label == "S":
                if previous is not None:
                    old_a, old_h, old_e = previous
                    pairs.append((accepted - old_a, h[i] / old_h, e_episodes - old_e))
                previous = accepted, h[i], e_episodes
    return pairs


def auc(labels, scores):
    n_s = int(labels.sum())
    n_other = len(labels) - n_s
    return float((rankdata(scores)[labels].sum() - n_s * (n_s + 1) / 2) / (n_s * n_other))


@dataclass
class Logistic:
    mean: np.ndarray
    scale: np.ndarray
    intercept: float
    coef: np.ndarray

    def logit(self, values):
        return (values - self.mean) / self.scale @ self.coef + self.intercept

    def record(self, names):
        return dict(features=list(names), centre=self.mean.tolist(), scale=self.scale.tolist(),
                    intercept=self.intercept, coefficients=self.coef.tolist())


def fit_logistic(values, labels, penalty=1e-6):
    mean = values.mean(axis=0)
    scale = values.std(axis=0)
    scale = np.where(scale == 0, 1.0, scale)
    x = (values - mean) / scale

    def objective(parameters):
        slope = parameters[1:]
        score = parameters[0] + x @ slope
        residual = expit(score) - labels
        loss = log_loss(labels, score) + (penalty / 2) * np.dot(slope, slope)
        gradient = np.r_[residual.mean(), x.T @ residual / len(labels) + penalty * slope]
        return loss, gradient

    result = minimize(objective, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B",
                      options=dict(ftol=1e-13, gtol=1e-8, maxiter=1000))
    if not result.success:
        raise RuntimeError(f"Logistic fit did not converge: {result.message}")
    return Logistic(mean, scale, float(result.x[0]), result.x[1:])


def log_loss(labels, score):
    return float(np.mean(np.logaddexp(0, np.where(labels, -score, score))))


def feature_rows(case):
    rows = case.rows
    accepted, prior = preceding_accepts(rows)
    post = rows[case.prefix:]
    last = rows[accepted[prior[case.prefix:]]]
    return np.column_stack((
        np.log(post["h"]), post["stage"] == "bdf2", np.log(last["rho"]),
        last["load"], last["exhausted"], np.log(post["h"] / post["h_prev"]),
    )), post["cause"] == "S"


def calibration(labels, probability):
    indices = np.minimum((10 * probability).astype(int), 9)
    bins = []
    for i in range(10):
        inside = indices == i
        size = int(inside.sum())
        predicted = float(probability[inside].mean()) if size else None
        observed = float(labels[inside].mean()) if size else None
        bins.append(dict(low=i / 10, high=(i + 1) / 10, attempts=size, observed=observed,
                         predicted=predicted, gap=abs(observed - predicted) if size else None))
    return bins, max(b["gap"] for b in bins if b["attempts"] >= 100)


def leave_one_out(items):
    for i, item in enumerate(items):
        yield item, [other for j, other in enumerate(items) if i != j]


def outcome_models(cases, data):
    reports, fits = {}, {}
    for name, width in MODELS.items():
        folds, all_scores, all_labels = [], [], []
        for held, train in leave_one_out(list(range(len(cases)))):
            x = np.concatenate([data[i][0][:, :width] for i in train])
            y = np.concatenate([data[i][1] for i in train])
            fit = fit_logistic(x, y)
            held_x, held_y = data[held]
            score = fit.logit(held_x[:, :width])
            bins, maximum = calibration(held_y, expit(score))
            area = auc(held_y, score)
            folds.append(dict(
                held_out=cases[held].name, train=[cases[i].name for i in train], attempts=len(held_y),
                auc=area, calibration_maximum=maximum, calibration_bins=bins,
                log_loss=log_loss(held_y, score), fit=fit.record(FEATURES[:width]),
                passed=area >= 0.95 and maximum <= 0.10,
            ))
            all_scores.append(score)
            all_labels.append(held_y)
        pooled_loss = log_loss(np.concatenate(all_labels), np.concatenate(all_scores))
        fit = fit_logistic(np.concatenate([x[:, :width] for x, _ in data]),
                           np.concatenate([y for _, y in data]))
        reports[name] = dict(pooled_loto_log_loss=pooled_loss, folds=folds, fit=fit.record(FEATURES[:width]))
        fits[name] = fit
    best = min(r["pooled_loto_log_loss"] for r in reports.values())
    selected = next(name for name, r in reports.items() if r["pooled_loto_log_loss"] <= 1.01 * best)
    passed = all(row["passed"] for row in reports[selected]["folds"])
    return dict(models=reports, selected=selected, G1=passed,
                prefix_excluded={case.name: case.prefix for case in cases}), fits[selected]


def h50(case):
    rows = case.rows[case.prefix:]
    fit = fit_logistic(np.log(rows["h"])[:, None], rows["cause"] == "S", penalty=0)
    return float(np.exp(fit.mean[0] - fit.intercept * fit.scale[0] / fit.coef[0]))


def descriptive(cases, held_out, data):
    cause_table, episode_table, error_table, summaries = {}, {}, {}, {}
    pairs_by_case = {}
    thresholds = {}
    total_jvps = S_jvps = aux_S_jvps = 0
    for case in cases:
        rows = case.rows
        solver = rows["cause"] == "S"
        count_s = int(solver.sum())
        counts = {label: int(np.count_nonzero(rows["s_cause"] == label))
                  for label in ("S_aux", "S_pri", "S_both")}
        cause_table[case.name] = {label: dict(count=n, share=n / count_s) for label, n in counts.items()}
        pairs = np.asarray(episode_pairs(rows["cause"], rows["h"]))
        pairs_by_case[case.key] = pairs
        gap, ratio, errors = pairs.T
        episode_table[case.name] = dict(
            pairs=len(pairs), gaps={str(i): int(np.count_nonzero(gap == i)) for i in (1, 2, 3)}
            | {"4+": int(np.count_nonzero(gap >= 4))}, gap_one_share=float(np.mean(gap == 1)),
            ratio_median=float(np.median(ratio)), ratio_iqr=np.percentile(ratio, [25, 75]).tolist(),
            E_episodes_between=int(errors.sum()),
        )
        accepted = rows[(rows["cause"] == "A") & np.isfinite(rows["error"])]
        log_c = np.log(accepted["error"]) - 2 * np.log(accepted["h"])
        drift = float(np.median(np.abs(np.diff(log_c))))
        error_table[case.name] = dict(median_log_change=drift, threshold=float(np.log(2)), flagged=bool(drift > np.log(2)))
        summaries[case.name] = {label: int(np.count_nonzero(rows["cause"] == label))
                                for label in ("A", "S", "E", "O", "O-terminal")}
        total_jvps += int(rows["jvps"].sum())
        S_jvps += int(rows["jvps"][solver].sum())
        aux_S_jvps += int(rows["aux_jvps"][rows["s_cause"] == "S_aux"].sum())
        thresholds[case.key] = h50(case)

    counts = {label: sum(group[label]["count"] for group in cause_table.values())
              for label in ("S_aux", "S_pri", "S_both")}
    aux_share = counts["S_aux"] / sum(counts.values())
    pri_share = counts["S_pri"] / sum(counts.values())
    cn_greater = {
        rtol: cause_table[next(c.name for c in cases if c.key == (64, "cn", rtol))]["S_aux"]["share"]
        > cause_table[next(c.name for c in cases if c.key == (64, "bdf2", rtol))]["S_aux"]["share"]
        for rtol in ("0.0001", "1e-06")
    }
    large_tol = np.concatenate([pairs for key, pairs in pairs_by_case.items() if key[2] == "0.0001"])
    g_share, median_r = float(np.mean(large_tol[:, 0] == 1)), float(np.median(large_tol[:, 1]))
    tightened_share = {method: float(np.mean(pairs_by_case[64, method, "1e-06"][:, 0] == 1))
                       < float(np.mean(pairs_by_case[64, method, "0.0001"][:, 0] == 1))
                       for method in ("cn", "bdf2")}
    x, y = np.concatenate([x for x, _ in data]), np.concatenate([y for _, y in data])
    area_h, area_sigma = auc(y, x[:, 0]), auc(y, x[:, 0] + x[:, 2])
    variation = max(thresholds.values()) / min(thresholds.values())
    comparisons = {}
    for case in held_out:
        here, there = thresholds[(64, *case.key[1:])], h50(case)
        comparisons[case.name] = dict(h50_64=here, h50_128=there, ratio=there / here,
                                      passes=1 / 1.5 <= there / here <= 1.5)
    predictions = {
        "P1": dict(threshold="S_aux/S in [0.52, 0.80], S_pri/S <= 0.05, CN share larger at each rtol",
                   values=dict(aux_share=aux_share, primary_share=pri_share, cn_greater=cn_greater),
                   passed=0.52 <= aux_share <= 0.80 and pri_share <= 0.05 and all(cn_greater.values())),
        "P2": dict(threshold="g=1 share >= 0.80 and median r in [1.0, 1.25] at 1e-4; g=1 less common at 1e-6",
                   values=dict(g_one_share=g_share, median_r=median_r, lowered_at_1e_6=tightened_share),
                   passed=g_share >= 0.80 and 1 <= median_r <= 1.25 and all(tightened_share.values())),
        "P3": dict(threshold="AUC(sigma) <= AUC(h) + 0.005 and max(h50)/min(h50) <= 2",
                   values=dict(AUC_h=area_h, AUC_sigma=area_sigma, h50_factor=variation,
                               h50={case.name: thresholds[case.key] for case in cases}, attempts=len(y)),
                   passed=area_sigma <= area_h + 0.005 and variation <= 2),
        "P5": dict(threshold="S JVP share >= 0.50 and S_aux auxiliary JVP share >= 0.15",
                   values=dict(S_jvps=S_jvps, S_aux_auxiliary_jvps=aux_S_jvps, total_jvps=total_jvps,
                               S_share=S_jvps / total_jvps, S_aux_auxiliary_share=aux_S_jvps / total_jvps),
                   passed=S_jvps / total_jvps >= 0.50 and aux_S_jvps / total_jvps >= 0.15),
        "P7": dict(threshold="Every 128/64 h50 ratio in [1/1.5, 1.5]",
                   values=comparisons, passed=all(row["passes"] for row in comparisons.values())),
    }
    rho = np.concatenate([c.rows["rho"][c.rows["cause"] == "A"] for c in cases])
    return dict(predictions=predictions, S_causes=cause_table, S_episodes=episode_table,
                G_err=error_table, outcomes=summaries, c_rho=float(np.median(27_700.0 / rho)))


@dataclass(frozen=True)
class Arm:
    name: str
    family: str
    hold: bool = False
    memory: tuple[float, int, float] | None = None
    growth: float = 5.0
    fixed: float = np.inf
    rho: float = np.inf
    krylov: float = np.inf


BASELINE = Arm("B", "baseline")
LITERATURE_HOLD = Arm("H1", "H1", hold=True)
DEFAULT_MEMORY = (0.7, 5, 1.2)


def fixed_cap(sigma):
    return sigma / 27_700.0


def arm_grid():
    arms = [BASELINE, LITERATURE_HOLD]
    arms.extend(Arm(f"M({beta:g},{n},{eta:g})", "M", memory=(beta, n, eta))
                for beta in (0.25, 0.5, 0.7, 0.9) for n in (1, 5, 20) for eta in (1.0, 1.2, 1.5))
    arms.extend(Arm(f"G({eta})", "G", growth=eta) for eta in (2, 10))
    arms.extend(Arm(f"C_fixed({sigma})", "C_fixed", fixed=fixed_cap(sigma))
                for sigma in (90, 150, 250, 400))
    arms.extend(Arm(f"C_rho({sigma})", "C_rho", rho=sigma) for sigma in (90, 150, 250, 400))
    arms.extend(Arm(f"K({fraction:g})", "K", krylov=fraction) for fraction in (0.33, 0.5, 0.8))
    arms.extend((
        Arm("M(0.7,5,1.2)+C_fixed(150)", "combinations", memory=DEFAULT_MEMORY, fixed=fixed_cap(150)),
        Arm("M(0.7,5,1.2)+K(0.5)", "combinations", memory=DEFAULT_MEMORY, krylov=0.5),
        Arm("H1+C_fixed(150)", "combinations", hold=True, fixed=fixed_cap(150)),
        Arm("M(0.7,5,1.2)+G(2)", "combinations", memory=DEFAULT_MEMORY, growth=2),
    ))
    return arms


@dataclass
class StepFunction:
    knots: np.ndarray
    values: np.ndarray

    def __call__(self, t):
        index = np.searchsorted(self.knots, t, side="right") - 1
        if np.any(index < 0):
            raise ValueError("A simulated time precedes the first available logged value")
        return self.values[index]


@dataclass
class RecordPools:
    edges: np.ndarray
    index: np.ndarray
    offset: np.ndarray
    length: np.ndarray
    fallback: np.ndarray

    def draw(self, h, outcome, uniform):
        raw_bin = np.searchsorted(self.edges, np.log(h), side="right") - 1
        raw_bin = np.where(np.log(h) == self.edges[-1], 19, raw_bin)
        bin_id = np.clip(raw_bin, 0, 19)
        length = self.length[outcome, bin_id]
        if np.any(length == 0):
            missing = outcome[length == 0][0]
            raise ValueError(f"No record for outcome {'AES'[missing]} in this case and stage")
        position = self.offset[outcome, bin_id] + (uniform * length).astype(int)
        return self.index[position], self.fallback[outcome, bin_id] | (bin_id != raw_bin)


def record_pools(case):
    rows = case.rows
    logs = np.log(rows["h"])
    edges = np.linspace(logs.min(), logs.max(), 21)
    bins = np.clip(np.searchsorted(edges, logs, side="right") - 1, 0, 19)
    stage = case.key[1]
    groups = []
    offset, length = np.zeros((3, 20), int), np.zeros((3, 20), int)
    position = 0
    for i, label in enumerate("AES"):
        matching = (rows["cause"] == label) & (rows["stage"] == stage)
        for j in range(20):
            group = np.flatnonzero(matching & (bins == j))
            offset[i, j] = position
            length[i, j] = len(group)
            position += len(group)
            groups.append(group)
    fallback = length == 0
    for i in range(3):
        available = np.flatnonzero(~fallback[i])
        if len(available):
            for j in np.flatnonzero(fallback[i]):
                nearest = available[np.argmin(abs(available - j))]
                offset[i, j], length[i, j] = offset[i, nearest], length[i, nearest]
    return RecordPools(edges, np.concatenate(groups), offset, length, fallback)


@dataclass
class Simulation:
    case: Case
    c_rho: float
    rho: StepFunction
    error: StepFunction
    pools: RecordPools

    @classmethod
    def from_case(cls, case, c_rho):
        rows = case.rows
        accepted = rows[rows["cause"] == "A"]
        error = rows[np.isin(rows["cause"], ["A", "E"]) & np.isfinite(rows["error"])]
        return cls(case, c_rho,
                   StepFunction(accepted["t"] + accepted["h"], accepted["rho"]),
                   StepFunction(error["t"], error["error"] / error["h"] ** 2),
                   record_pools(case))


def s_probability(fit, method):
    """Convert the standardised fit to a direct evaluator for the simulation."""
    weight = fit.coef / fit.scale
    intercept = fit.intercept - fit.mean @ weight + weight[1] * (method == "bdf2")

    def probability(h, rho, load, exhausted, h_prev):
        score = intercept + weight[0] * np.log(h)
        if len(weight) >= 3:
            score += weight[2] * np.log(rho)
        if len(weight) == 6:
            score += weight[3] * load + weight[4] * exhausted + weight[5] * np.log(h / h_prev)
        return expit(score)

    return probability


def common_random_numbers(case, replications):
    case_index = list(STREAMS).index(case.key)
    limit = 2 * len(case.rows) - case.prefix
    return tuple(np.stack([
        np.random.default_rng(np.random.SeedSequence([rep, case_index, stream])).random(limit)
        for rep in replications
    ], axis=1) for stream in (0, 1))


def apply_caps(sim, arm, dt, h, next_t, accepted, just_rejected, anchor, holds, load, exhausted):
    """Apply the arm after a proposal and before consuming an accepted hold."""
    if arm.hold:
        dt = np.where(accepted & just_rejected, np.minimum(dt, h), dt)
    if arm.memory is not None:
        beta, _, eta = arm.memory
        bound = np.where(accepted, np.minimum(beta * anchor, eta * h), beta * anchor)
        dt = np.where(holds > 0, np.minimum(dt, bound), dt)
    if np.isfinite(arm.fixed):
        dt = np.minimum(dt, arm.fixed)
    if np.isfinite(arm.rho):
        dt = np.minimum(dt, arm.rho / (sim.c_rho * sim.rho(next_t)))
    if np.isfinite(arm.krylov):
        dt = np.where((load >= arm.krylov) | exhausted, np.minimum(dt, h), dt)
    return np.maximum(DT_MIN, dt)


def simulate(sim, arm, probability, replications, uniforms=None, trace=None):
    """Replay the common prefix, then advance independent replications in a batch."""
    case = sim.case
    rows = case.rows
    prefix = rows[:case.prefix]
    first = prefix[-1]
    count = len(replications)
    time = np.full(count, first["t"] + first["h"])
    h_prev = np.full(count, first["h"])
    previous_error = np.full(count, first["error"])
    load = np.full(count, first["load"])
    exhausted = np.full(count, first["exhausted"])
    prefix_s = prefix[prefix["cause"] == "S"]
    anchor = np.full(count, prefix_s["h"][-1] if len(prefix_s) else 0.0)
    hold_budget = arm.memory[1] if arm.memory is not None else 0
    holds = np.full(count, hold_budget if len(prefix_s) else 0)
    initial = proposal(h_prev, previous_error, 1.0, True, True, arm.growth)
    h = apply_caps(sim, arm, initial, h_prev, time, True, case.prefix > 1, anchor, holds, load, exhausted)
    holds = np.maximum(holds - 1, 0)
    consecutive = np.zeros(count, dtype=int)
    totals = {
        "attempts": np.full(count, case.prefix),
        "S": np.full(count, len(prefix_s)),
        "E": np.full(count, np.count_nonzero(prefix["cause"] == "E")),
        "accepted": np.ones(count, dtype=int),
        "jvps": np.full(count, prefix["jvps"].sum()),
        "residuals": np.full(count, prefix["residuals"].sum()),
        "terminal_events": np.zeros(count, dtype=int),
        "extrapolated_draws": np.zeros(count, dtype=int),
    }
    if uniforms is None:
        uniforms = common_random_numbers(case, replications)
    outcomes, draws = uniforms
    for outcome_draw, record_draw in zip(outcomes, draws, strict=True):
        active = np.flatnonzero(time < case.final_time)
        if not len(active):
            break
        t = time[active]
        step = np.minimum(h[active], case.final_time - t)
        solver = outcome_draw[active] < probability(step, sim.rho(t), load[active],
                                                    exhausted[active], h_prev[active])
        error_ratio = sim.error(t) * step ** 2
        error_rejected = ~solver & (error_ratio > 1)
        accepted = ~(solver | error_rejected)
        outcome = np.where(solver, 2, np.where(error_rejected, 1, 0))
        if trace is not None:
            trace(step.copy(), outcome.copy())
        index, extrapolated = sim.pools.draw(step, outcome, record_draw[active])
        record = rows[index]
        error_ratio = np.maximum(np.where(solver, record["error"], error_ratio), 1e-10)
        dt = proposal(step, error_ratio, previous_error[active], accepted, ~solver, arm.growth)

        rejected_before = consecutive[active] > 0
        consecutive[active] = np.where(accepted, 0, consecutive[active] + 1)
        time[active] = t + np.where(accepted, step, 0)
        previous_error[active] = np.where(accepted, error_ratio, previous_error[active])
        h_prev[active] = np.where(accepted, step, h_prev[active])
        load[active] = np.where(accepted, record["load"], load[active])
        exhausted[active] = np.where(accepted, record["exhausted"], exhausted[active])
        if arm.memory is not None:
            anchor[active] = np.where(solver, step, anchor[active])
            holds[active] = np.where(solver, hold_budget, holds[active])
        h[active] = apply_caps(sim, arm, dt, step, time[active], accepted, rejected_before,
                               anchor[active], holds[active], load[active], exhausted[active])
        if arm.memory is not None:
            holds[active] = np.maximum(holds[active] - accepted, 0)
        for field, value in (
            ("attempts", 1), ("S", solver), ("E", error_rejected), ("accepted", accepted),
            ("jvps", record["jvps"]), ("residuals", record["residuals"]),
            ("extrapolated_draws", extrapolated), ("terminal_events", consecutive[active] == 10),
        ):
            totals[field][active] += value

    totals["simulated_time"] = time - rows["t"][0]
    totals["attempt_cap"] = totals["attempts"] >= 2 * len(rows)
    totals["draws"] = totals["attempts"] - case.prefix
    return totals


def compare_baseline(case, baseline):
    rows = case.rows
    logged_time = case.final_time - rows["t"][0]
    total_time = baseline["simulated_time"].sum()
    logged = dict(S_share=float(np.mean(rows["cause"] == "S")),
                  attempts_per_time=float(len(rows) / logged_time),
                  JVPs_per_time=float(rows["jvps"].sum() / logged_time))
    simulated = dict(S_share=float(baseline["S"].sum() / baseline["attempts"].sum()),
                     attempts_per_time=float(baseline["attempts"].sum() / total_time),
                     JVPs_per_time=float(baseline["jvps"].sum() / total_time))
    changes = dict(S_share=simulated["S_share"] - logged["S_share"],
                   attempts_per_time=simulated["attempts_per_time"] / logged["attempts_per_time"] - 1,
                   JVPs_per_time=simulated["JVPs_per_time"] / logged["JVPs_per_time"] - 1)
    return dict(logged=logged, simulated=simulated, differences=changes,
                passed=abs(changes["S_share"]) <= 0.05 and abs(changes["attempts_per_time"]) <= 0.20
                and abs(changes["JVPs_per_time"]) <= 0.20)


def arm_summary(arm, sim_data, baseline_data, names):
    pooled_work, base_work = (np.sum([case["jvps"] for case in data], axis=0)
                              for data in (sim_data, baseline_data))
    ratios = pooled_work / base_work
    W_c = {name: float(np.mean((d["jvps"] / d["simulated_time"]) / (b["jvps"] / b["simulated_time"])))
           for name, d, b in zip(names, sim_data, baseline_data, strict=True)}
    W = float(pooled_work.sum() / base_work.sum())
    band = np.percentile(ratios, [5, 95]).tolist()
    sums = {field: sum(int(c[field].sum()) for c in sim_data)
            for field in ("S", "E", "attempts", "jvps", "residuals", "terminal_events",
                          "extrapolated_draws", "draws", "attempt_cap")}
    base_S = sum(int(case["S"].sum()) for case in baseline_data)
    flags = []
    if sums["extrapolated_draws"] > 0.05 * sums["draws"]:
        flags.append("cost extrapolated")
    if sums["attempt_cap"]:
        flags.append("attempt cap")
    passes = (W <= 0.75 and max(W_c.values()) <= 1.05 and sums["S"] <= 0.5 * base_S
              and band[1] <= 1.0 and not flags)
    return dict(arm=arm.name, family=arm.family, W_c=W_c, pooled_W=W, paired_band=band,
                flags=flags, passes=passes, **sums)


def shortlist(summaries):
    families = {}
    for row in sorted(summaries, key=lambda a: a["pooled_W"]):
        if row["passes"] and row["family"] not in ("baseline", "H1"):
            families.setdefault(row["family"], row["arm"])
    return [*list(families.values())[:3], "H1", "B"] if any(r["passes"] for r in summaries) else []


def rule_prediction(summaries, valid):
    threshold = "Default M below H1 in every case; C_fixed(400) best fixed cap; at least one passing arm"
    if not valid:
        return dict(threshold=threshold, values=None, passed=None)
    by_name = {row["arm"]: row for row in summaries}
    memory, hold = by_name["M(0.7,5,1.2)"]["W_c"], by_name["H1"]["W_c"]
    faster = {case: memory[case] < hold[case] for case in memory}
    best_fixed = min((row for row in summaries if row["family"] == "C_fixed"), key=lambda row: row["pooled_W"])
    passing = [row["arm"] for row in summaries if row["passes"]]
    return dict(threshold=threshold,
                values=dict(default_M_below_H1=faster, best_fixed=best_fixed["arm"], passing=passing),
                passed=all(faster.values()) and best_fixed["arm"] == "C_fixed(400)" and bool(passing))


def dump(path, values):
    path.write_text(json.dumps(values, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def csv_records(path, pairs):
    with path.open("wb") as fd, gzip.GzipFile(filename="", fileobj=fd, mode="wb", mtime=0) as zipped:
        with io.TextIOWrapper(zipped, encoding="utf-8", newline="") as output:
            writer = None
            for arm, case, records in pairs:
                for rep in range(len(records["attempts"])):
                    row = dict(arm=arm, case=case, replication=rep)
                    row.update({name: values[rep].item() for name, values in records.items()})
                    if writer is None:
                        writer = csv.DictWriter(output, row.keys())
                        writer.writeheader()
                    writer.writerow(row)


def markdown_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines.extend("| " + " | ".join(str(x).replace("|", "\\|") for x in row) + " |" for row in rows)
    return "\n".join(lines)


def report_tables(path, descriptive_doc, model_doc, replay):
    blocks = [
        ("Stream hashes", markdown_table(
            ("Case", "SHA-256", "Attempts", "S", "G0"),
            ((r["case"], r["sha256"], r["attempts"], r["solver_rejections"], r["passed"])
             for r in descriptive_doc["G0"]["streams"]),
        )),
        ("Predictions", markdown_table(
            ("Prediction", "Threshold", "Measured", "Passed"),
            ((name, row["threshold"], json.dumps(row["values"]), row["passed"])
             for name, row in sorted(descriptive_doc["predictions"].items())),
        )),
        ("S causes", markdown_table(
            ("Case", "S_aux count / share", "S_pri count / share", "S_both count / share"),
            ((name, *(f"{row[label]['count']} / {row[label]['share']:.6g}"
                      for label in ("S_aux", "S_pri", "S_both")))
             for name, row in descriptive_doc["S_causes"].items()),
        )),
        ("Episodes", markdown_table(
            ("Case", "g=1", "g=2", "g=3", "g≥4", "Median r", "IQR r", "E episodes between"),
            ((name, *row["gaps"].values(), row["ratio_median"], row["ratio_iqr"], row["E_episodes_between"])
             for name, row in descriptive_doc["S_episodes"].items()),
        )),
        ("Controller replay", markdown_table(
            ("Case", "Matches", "Checked", "Match rate", "Mismatch classes"),
            ((r["case"], r["matched"], r["checked"], r["match_rate"], json.dumps(r["mismatch_classes"]))
             for r in descriptive_doc["G0b"]["cases"]),
        )),
        ("Error model", markdown_table(
            ("Case", "Median log change", "Flagged"),
            ((name, row["median_log_change"], row["flagged"]) for name, row in descriptive_doc["G_err"].items()),
        )),
        ("Outcome models", markdown_table(
            ("Model", "Pooled LOTO log-loss", "Coefficients", "Selected"),
            ((name, row["pooled_loto_log_loss"], json.dumps(row["fit"]), name == model_doc["selected"])
             for name, row in model_doc["models"].items()),
        )),
        ("G1", markdown_table(
            ("Held out", "AUC", "Calibration max", "Pass"),
            ((f["held_out"], f["auc"], f["calibration_maximum"], f["passed"])
             for f in model_doc["models"][model_doc["selected"]]["folds"]),
        )),
        ("G2", markdown_table(
            ("Case", "Logged", "Simulated", "Pass"),
            ((name, json.dumps(row["logged"]), json.dumps(row["simulated"]), row["passed"])
             for name, row in replay["G2"]["cases"].items()),
        )),
        ("Arms", markdown_table(
            ("Arm", "Case W", "Pooled W", "5–95%", "S", "E", "Attempts", "Flags", "Pass"),
            ((row["arm"], json.dumps(row["W_c"]), row["pooled_W"], row["paired_band"], row["S"],
              row["E"], row["attempts"], ", ".join(row["flags"]), row["passes"])
             for row in sorted(replay["arms"], key=lambda a: a["pooled_W"])),
        )),
        ("Shortlist", markdown_table(("Decision", "Arms"), [(replay["decision"], ", ".join(replay["shortlist"]))])),
        ("Phase times", markdown_table(("Phase", "Seconds"), replay["seconds"].items())),
    ]
    path.write_text("# PC-C0 report tables\n\n" + "\n\n".join(
        f"## {title}\n\n{table}" for title, table in blocks
    ) + "\n", encoding="utf-8")


def execute(history, output):
    versions = {name: version(name) for name in EXPECTED_VERSIONS if name != "python"}
    versions["python"] = platform.python_version()
    if versions != EXPECTED_VERSIONS:
        raise ValueError(f"PC-C0 requires the PC-P1 environment: {versions} != {EXPECTED_VERSIONS}")
    output.mkdir(parents=True, exist_ok=True)
    times = {}
    clock = perf_counter()
    cases, held, checks = [], [], []
    for key in STREAMS:
        try:
            case, check = load_case(history, key)
        except (OSError, KeyError, ValueError) as error:
            check = dict(case=Case(key, np.empty(0, ROWS), 0.0, 0).name, passed=False,
                         error=str(error).replace(str(history), "<history>"))
        else:
            (cases if key[0] == 64 else held).append(case)
        checks.append(check)
    times["G0"] = perf_counter() - clock
    g0 = dict(passed=all(r["passed"] for r in checks), streams=checks, source_run=SOURCE_RUN)
    initial = {"G0": g0, "seconds": times, "versions": versions}
    dump(output / "descriptive.json", initial)
    print(f"G0 {'passed' if g0['passed'] else 'failed'}", flush=True)
    if not g0["passed"]:
        return False

    clock = perf_counter()
    unit = controller_unit()
    replay_checks = [controller_replay(case) for case in cases]
    g0b = dict(unit=unit, cases=replay_checks,
               match_rate=sum(r["matched"] for r in replay_checks) / sum(r["checked"] for r in replay_checks),
               passed=unit["passed"] and all(r["passed"] for r in replay_checks))
    times["G0b"] = perf_counter() - clock
    initial["G0b"] = g0b
    dump(output / "descriptive.json", initial)
    print(f"G0b {'passed' if g0b['passed'] else 'failed'}", flush=True)
    if not g0b["passed"]:
        return False

    clock = perf_counter()
    data = [feature_rows(case) for case in cases]
    desc = initial | descriptive(cases, held, data)
    times["descriptive"] = perf_counter() - clock
    clock = perf_counter()
    models, selected = outcome_models(cases, data)
    losses = models["models"]
    improvement = 1 - losses["M2"]["pooled_loto_log_loss"] / losses["M1"]["pooled_loto_log_loss"]
    desc["predictions"]["P4"] = dict(threshold="M2 relative LOTO improvement over M1 < 0.02",
                                     values=dict(relative_improvement=improvement), passed=improvement < 0.02)
    times["models_and_G1"] = perf_counter() - clock
    dump(output / "outcome_model.json", models)
    dump(output / "descriptive.json", desc)
    print(f"G1 {'passed' if models['G1'] else 'failed'} ({models['selected']})", flush=True)

    clock = perf_counter()
    simulations = [Simulation.from_case(case, desc["c_rho"]) for case in cases]
    probabilities = [s_probability(selected, case.key[1]) for case in cases]
    largest = max(range(len(cases)), key=lambda i: len(cases[i].rows))
    pilot = simulate(simulations[largest], BASELINE, probabilities[largest], range(10))
    estimate_seconds = perf_counter() - clock
    arms = arm_grid()
    ratio = sum(len(c.rows) for c in cases) / len(cases[largest].rows)
    estimated_full = estimate_seconds * ratio * len(arms) * (REPLICATIONS / 10)
    times["runtime_estimate"] = estimate_seconds
    runtime = dict(case=cases[largest].name, arm="B", replications=10, pilot_seconds=estimate_seconds,
                   pilot_attempts=int(pilot["attempts"].sum()), estimated_full_seconds=estimated_full)
    print(f"Runtime estimate {estimated_full:.0f} seconds", flush=True)
    if estimated_full > 7200:
        dump(output / "replay.json", dict(runtime_estimate=runtime, seconds=times, stopped="runtime"))
        return False

    clock = perf_counter()
    reps = tuple(range(REPLICATIONS))
    uniforms = [common_random_numbers(case, reps) for case in cases]
    baseline = [simulate(sim, BASELINE, probability, reps, draws)
                for sim, probability, draws in zip(simulations, probabilities, uniforms, strict=True)]
    g2_cases = {case.name: compare_baseline(case, record) for case, record in zip(cases, baseline, strict=True)}
    g2 = dict(cases=g2_cases, passed=all(row["passed"] for row in g2_cases.values()))
    times["G2"] = perf_counter() - clock
    print(f"G2 {'passed' if g2['passed'] else 'failed'}", flush=True)

    clock = perf_counter()
    names = [case.name for case in cases]
    valid = models["G1"] and g2["passed"]
    summaries = [arm_summary(BASELINE, baseline, baseline, names)]
    records = [(BASELINE.name, case.name, r) for case, r in zip(cases, baseline, strict=True)]
    if valid:
        for arm in arms[1:]:
            runs = [simulate(sim, arm, probability, reps, draws)
                    for sim, probability, draws in zip(simulations, probabilities, uniforms, strict=True)]
            summaries.append(arm_summary(arm, runs, baseline, names))
            records.extend((arm.name, case.name, r) for case, r in zip(cases, runs, strict=True))
            print(f"Arm {arm.name} finished", flush=True)
    else:
        summaries[0]["passes"] = None
    times["arms"] = perf_counter() - clock
    chosen = shortlist(summaries) if valid else []
    decision = ("shortlist" if chosen else "no arm passes") if valid else "replay not valid"
    replay = dict(runtime_estimate=runtime, G2=g2, arms=summaries, shortlist=chosen,
                  decision=decision, arm_results_are_evidence=valid, seconds=times)
    desc["predictions"]["P6"] = rule_prediction(summaries, valid)
    dump(output / "descriptive.json", desc)
    dump(output / "replay.json", replay)
    csv_records(output / "arms.csv.gz", records)
    report_tables(output / "PC_C0_REPORT_TABLES.md", desc, models, replay)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not execute(args.history, args.output):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
