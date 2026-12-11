"""Registered PC-M3 Stage B, using the pinned PC-M2 solver and observer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks import pc_m2_observer as obs
from benchmarks import pc_m2_plan as plan
from benchmarks import pc_m2_probes as probes
from benchmarks import pc_m2_replay as exact
from benchmarks import pc_m2_worker as worker
from benchmarks import pc_mean_field_study as mf
from benchmarks.pc_m3_stage_a import with_globals
from moljax.core import newton_krylov as nk
from moljax.core import stepping as st

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks/results/pc_m3"
PROTOCOL = RESULTS / "PC_M3_STAGE_B_PROTOCOL.md"
BASELINE = ROOT / "benchmarks/results/pc_m2/pc_m2.json"
SOURCE_RUN = "47703751061"
CASES = plan.configs()
PRIMARY = tuple(
    key
    for key, row in CASES.items()
    if row["primary"] == key and row["system"] == "schnakenberg" and row["D"] == 1
)
CONTROLS = tuple(
    f"{system}_64_periodic_cn_0.0001_D1" for system in ("gray_scott", "hopf", "turing")
)
TIMED = tuple(f"schnakenberg_64_periodic_{method}_0.0001_D1" for method in ("cn", "bdf2"))
JOBS = (
    tuple((key, arm) for key in PRIMARY for arm in ("B0", "B1", "B2"))
    + tuple((key, arm) for key in CONTROLS for arm in ("B0", "B1"))
    + ((TIMED[0], "BX"),)
)
OPERATIONS = (
    "jvps",
    "preconditioner_applies",
    "residual_evaluations",
    "lin_iters",
    "exhausted_corrections",
    "newton_iters",
)
CAUSES = ("S", "E", "O", "O-terminal")


def params(arm):
    default = nk.NKParams()
    overrides = {
        "B0": {},
        "B1": {"restart": 50},
        "B2": {"restart": 50, "max_krylov_iters": 150},
        "BX": {},
    }
    return default._replace(**overrides[arm])


def sha(path):
    return mf.sha(path)


def read(path):
    return json.loads(path.read_text())


def dump(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".writing")
    temp.write_text(json.dumps(doc, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def environment():
    return mf.environment() | {"stage_b_protocol_sha256": sha(PROTOCOL)}


class Totals:
    def __init__(self):
        self.h = []
        self.causes = dict.fromkeys(CAUSES, 0)
        self.counts = dict.fromkeys(OPERATIONS, 0)

    def __call__(self, row):
        if row["accepted"]:
            self.h.append(row["h"])
        else:
            self.causes[row["cause"]] += 1
        for key in self.counts:
            self.counts[key] += row["primary"][key] + row["auxiliary"][key]


def oracle_steps(problem):
    """The PC-M2 LU correction in both CN and its BE error estimator."""
    matrix = exact.SparseNewton(problem, "schnakenberg")
    solver = obs.newton_with_work(exact=True)

    def solve(factor, multistep=False):
        def newton(**kw):
            beta = kw["dt"] * factor
            alpha = 1.0 / kw["precond_scale"] if multistep else 1.0

            def correction(y, rhs):
                return jax.pure_callback(
                    matrix.correction,
                    jax.ShapeDtypeStruct(rhs.shape, rhs.dtype),
                    y,
                    rhs,
                    alpha,
                    beta,
                )

            return solver(**kw, linear_solver=correction)

        return newton

    # lax.cond traces both branches even when static CN will never take BDF2.
    return (
        obs.step_with_work(st.be_step, solve(1.0)),
        obs.step_with_work(st.cn_step, solve(0.5)),
        obs.step_with_work(st.bdf2_step, solve(1.0, multistep=True)),
    )


def make_drivers(problem, method, pid, arm, total, cap, save):
    nkparams = params(arm)
    observer = obs.Observer(total, sample_size=0)
    if arm == "BX":
        steps = oracle_steps(problem)
        observed = with_globals(obs.build_driver, observed_steps=lambda: steps)

        def without_work(step):
            def plain(*args):
                solution, stats, _ = step(*args)
                return solution, stats

            return plain

        builder = obs.clone(
            st._build_adaptive_driver,
            be_step=without_work(steps[0]),
            cn_step=without_work(steps[1]),
            bdf2_step=without_work(steps[2]),
        )
    else:
        observed, builder = obs.build_driver, st._build_adaptive_driver
    observed = observed(
        problem.model, method, cap, save, pid, problem.preconditioner, nkparams, observer
    )
    plain = builder(
        problem.model,
        method,
        cap,
        save,
        st.CFLParams(),
        pid,
        problem.preconditioner,
        nkparams,
        st._DEFAULT_MAX_REJECTIONS_PER_STEP,
    )
    return observed, plain, observer


def trajectory(config, arm, *, smoke=False):
    row = CASES[config] | ({"N": 8} if smoke else {})
    problem, method, pid = worker.setup(row)
    cap = 64 if smoke else plan.MAX_STEPS
    totals = Totals()
    driver, _, observer = make_drivers(problem, method, pid, arm, totals, cap, cap)
    final = 0.06 if smoke else problem.final
    started = perf_counter()
    result = jax.block_until_ready(driver(problem.y0, 0.0, final, 0.01))
    jax.effects_barrier()
    seconds = perf_counter() - started
    observer.finish(result.status)
    accepted, rejected = int(result.n_accepted), int(result.n_rejected)
    assert accepted == len(totals.h) and rejected == sum(totals.causes.values())
    complete = int(result.status) == st.StatusCode.SUCCESS and float(result.t_final) == final
    values = {k: np.asarray(v) for k, v in result.y_final.items()}
    data = {
        "config": config,
        "arm": arm,
        "status": "complete" if complete else "incomplete",
        "core_status": int(result.status),
        "planned_time": final,
        "final_time": float(result.t_final),
        "accepted": accepted,
        "rejected": rejected,
        "causes": totals.causes,
        "counts": totals.counts,
        "accepted_h": dict(
            zip(("median", "p90"), np.quantile(totals.h, [0.5, 0.9]).tolist(), strict=True)
        )
        if totals.h
        else None,
        "endpoint_sha256": obs.digest(values),
        "runner_seconds": seconds,
        "environment": environment(),
    }
    return data, values


def save_result(output, data, fields):
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as stream:
        np.savez_compressed(
            stream, metadata=json.dumps(data, sort_keys=True, allow_nan=False), **fields
        )


def read_result(path):
    with np.load(path, allow_pickle=False) as archive:
        data = json.loads(archive["metadata"].item())
        fields = {k: archive[k] for k in archive.files if k != "metadata"}
    if fields and data["endpoint_sha256"] != obs.digest(fields):
        raise ValueError(f"bad state digest for {data['config']}, {data['arm']}")
    return data, fields


def timed_driver(problem, method, pid, arm):
    """Compile a short horizon, then call that very executable for the full horizon."""
    driver = st._build_adaptive_driver(
        problem.model,
        method,
        plan.MAX_STEPS,
        plan.MAX_STEPS,
        st.CFLParams(),
        pid,
        problem.preconditioner,
        params(arm),
        st._DEFAULT_MAX_REJECTIONS_PER_STEP,
    )
    executable = driver.lower(problem.y0, 0.0, 0.06, 0.01).compile()
    warm = jax.block_until_ready(executable(problem.y0, 0.0, 0.06, 0.01))
    if int(warm.status) != st.StatusCode.SUCCESS:
        raise RuntimeError(f"same-executable warm-up did not reach its horizon for {arm}")
    return executable


def measure_time(config, output, repeat, *, first=False):
    problem, method, pid = worker.setup(CASES[config])
    arms = ("B0", "B1", "B2") if config in TIMED else ("B0", "B1")
    if output.exists():
        data = read(output)
        if data["config"] != config or data["environment"] != environment():
            raise ValueError("timing file has a different configuration or environment")
    else:
        data = {
            "config": config,
            "environment": environment(),
            "records": [],
            "warmup": {
                "t_end": 0.06,
                "full_t_end": problem.final,
                "timed_path": "same_aot_executable_no_tracing_or_compilation",
            },
        }
    order = list(arms) * repeat
    existing = [row["arm"] for row in data["records"]]
    if order[: len(existing)] != existing or (first and existing):
        raise ValueError("timing records are not a prefix of the declared interleaving")
    todo = order[len(existing) :]
    if first:
        todo = todo[:1]
    drivers = {arm: timed_driver(problem, method, pid, arm) for arm in dict.fromkeys(todo)}
    for arm in todo:
        started = perf_counter()
        result = jax.block_until_ready(drivers[arm](problem.y0, 0.0, problem.final, 0.01))
        elapsed = perf_counter() - started
        data["records"].append(
            {
                "arm": arm,
                "seconds": elapsed,
                "status": int(result.status),
                "accepted": int(result.n_accepted),
                "rejected": int(result.n_rejected),
                "complete": int(result.status) == st.StatusCode.SUCCESS
                and float(result.t_final) == problem.final,
                "endpoint_sha256": obs.digest(result.y_final),
            }
        )
        dump(output, data)
        print(config, arm, len(data["records"]), f"{elapsed:.3f}s", flush=True)


def history_cycle():
    """Read the residual at each Arnoldi step, not the subsequently rotated g."""
    return obs.clone(
        nk._gmres_cycle,
        [
            ("_, _, _, g, k = state", "_, _, _, g, k, _ = state"),
            ("V, H, Q, g, k = state", "V, H, Q, g, k, history = state"),
            (
                "return V, H.at[:, k].set(h), Q, g, k + 1",
                "return V, H.at[:, k].set(h), Q, g, k + 1, history.at[k + 1].set(jnp.abs(g[k + 1]))",
            ),
            ("V, H, _, g, k = lax.while_loop", "V, H, _, g, k, history = lax.while_loop"),
            (
                "Q0, g0, jnp.array(0, dtype=jnp.int32)))",
                "Q0, g0, jnp.array(0, dtype=jnp.int32), jnp.zeros((m + 1,), g0.dtype).at[0].set(beta)))",
            ),
            ("return x0 + y @ V[:m], k", "return x0 + y @ V[:m], k, history"),
        ],
    )


def fixed_tolerance(history, k):
    # The midpoint is strictly between the stopping residual and all earlier ones.
    low, high = float(history[k]), float(min(history[:k]))
    midpoint = low + (high - low) / 2
    return midpoint if np.isfinite(midpoint) and low < midpoint < high else None


def micro(history_root, n, output):
    from benchmarks import pc_m2_summary as summary

    config = f"schnakenberg_{n}_periodic_cn_0.0001_D1"
    folder = history_root / SOURCE_RUN / f"pc-m2-trajectory-{config}"
    summary.verify(folder)
    meta = read(folder / "trajectory.json")
    assert meta["source"] == plan.code() and meta["id"] == config
    attempt = min(meta["reservoirs"]["R_A"])
    (sample,) = worker.unpack(folder, [attempt])
    assert sample["record"]["accepted"]
    problem, _, _ = worker.setup(CASES[config])
    evaluate, product, inverse, x, _, _ = probes.linear_system(problem, sample)
    rhs = inverse(-evaluate(x))
    zero = jnp.zeros_like(rhs)

    def action(v):
        return inverse(product(x, v))

    traced = history_cycle()
    _, built, hist = jax.block_until_ready(
        jax.jit(lambda b, z: traced(action, b, z, 80, 0.0))(rhs, zero)
    )
    hist = np.asarray(hist[: int(built) + 1])
    records = []
    for k in (5, 20):
        tol = fixed_tolerance(hist, k) if k < len(hist) else None
        for m in (10, 20, 30, 50, 80):
            if k > m:
                continue
            record = {"m": m, "k": k, "tolerance": tol, "status": "not_assessable"}
            if tol is not None:
                fn = jax.jit(lambda b, z, tol: nk._gmres_cycle(action, b, z, m, tol))
                _, actual = jax.block_until_ready(fn(rhs, zero, tol))
                record["observed_k"] = int(actual)
                # At m == k, the dimension limit alone would also return k.
                # Verify the residual crossed the same frozen tolerance.
                if int(actual) == k:
                    traced_m = jax.jit(lambda b, z, t: traced(action, b, z, m, t))
                    _, observed, residuals = jax.block_until_ready(traced_m(rhs, zero, tol))
                    final_residual = float(residuals[int(observed)])
                    record["observed_residual"] = obs.number(final_residual)
                else:
                    observed, final_residual = -1, float("inf")
                if int(observed) == k and final_residual <= tol:
                    times, counts = [], []
                    for _ in range(50):
                        t = perf_counter()
                        _, count = jax.block_until_ready(fn(rhs, zero, tol))
                        times.append(perf_counter() - t)
                        counts.append(int(count))
                    assert set(counts) == {k}
                    a, b = np.quantile(times, [0.25, 0.75])
                    record.update(
                        status="complete",
                        samples=times,
                        median=float(np.median(times)),
                        iqr=float(b - a),
                    )
            records.append(record)
    dump(
        output,
        {
            "environment": environment(),
            "N": n,
            "case": config,
            "attempt": attempt,
            "selection": "lowest saved R_A ID",
            "run": int(SOURCE_RUN),
            "forcing_history_m": 80,
            "forcing_history": [obs.number(x) for x in hist],
            "records": records,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    job = sub.add_parser("job")
    job.add_argument("index", type=int, choices=range(len(JOBS)))
    job.add_argument("output", type=Path)
    job.add_argument("--failure", type=int)
    job.add_argument("--elapsed", type=int)
    time = sub.add_parser("time")
    time.add_argument("config", choices=TIMED + CONTROLS)
    time.add_argument("output", type=Path)
    time.add_argument("--repeat", type=int, choices=(1, 3, 5), required=True)
    time.add_argument("--first", action="store_true")
    bench = sub.add_parser("micro")
    bench.add_argument("history", type=Path)
    bench.add_argument("n", type=int, choices=(64, 128))
    bench.add_argument("output", type=Path)
    args = parser.parse_args()
    obs.check_core()
    if args.mode == "job":
        config, arm = JOBS[args.index]
        if args.failure is None:
            data, fields = trajectory(config, arm)
        else:
            status = "censored" if arm == "BX" and args.failure in (124, 137) else "failed"
            data, fields = (
                {
                    "config": config,
                    "arm": arm,
                    "status": status,
                    "exit": args.failure,
                    "runner_seconds": args.elapsed,
                    "environment": environment(),
                },
                {},
            )
        save_result(args.output, data | {"index": args.index}, fields)
        print(
            {
                k: data.get(k)
                for k in ("config", "arm", "status", "accepted", "rejected", "runner_seconds")
            }
        )
    elif args.mode == "time":
        measure_time(args.config, args.output, args.repeat, first=args.first)
    else:
        micro(args.history, args.n, args.output)


if __name__ == "__main__":
    main()
