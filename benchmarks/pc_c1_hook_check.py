"""S0.2 check on frozen decisions, without running a controller arm."""

from __future__ import annotations

import argparse
import subprocess
import sys
import types
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks import pc_c1_hooks as online
from benchmarks.pc_c1_problem import Cell
from benchmarks.pc_c1_run import (
    FROZEN,
    cells64,
    dump,
    first_difference,
    read_rows,
    run_baseline,
    sha,
)

PC_C0 = "19ef6ea20481ef4fd07fe46004393cd5358c49ca"


@lru_cache(maxsize=1)
def offline():
    module = types.ModuleType("pc_c1_pinned_c0")
    source = subprocess.check_output(["git", "show", f"{PC_C0}:benchmarks/pc_c0_replay.py"], text=True)
    sys.modules[module.__name__] = module
    exec(compile(source, f"{PC_C0}:benchmarks/pc_c0_replay.py", "exec"), module.__dict__)
    return module


def logged_inputs(rows):
    h = np.asarray([row["h"] for row in rows])
    error = np.asarray([float(row["error_ratio"]) for row in rows])
    accepted = np.asarray([row["accepted"] for row in rows], dtype=bool)
    valid = np.asarray([
        all(row[role]["converged"] and row[role]["finite"] for role in ("primary", "auxiliary"))
        for row in rows
    ], dtype=bool)
    indexes = np.arange(len(rows))
    previous = np.concatenate(([-1], np.maximum.accumulate(np.where(accepted, indexes, -1))[:-1]))
    previous_error = np.where(previous >= 0, error[previous], 1.0)
    dt = offline().proposal(h, error, previous_error, accepted, valid)
    return dt, h, accepted, valid


def offline_transitions(dt, h, accepted, solver, arm):
    """The anchor and hold updates in PC-C0 simulate(), applied to fixed outcomes."""
    count = len(dt)
    previous_rejected = np.concatenate(([False], ~accepted[:-1]))
    anchor = np.zeros(count)
    holds = np.zeros(count, dtype=np.int32)
    post_holds = holds.copy()
    if arm.memory is not None:
        _, budget, _ = arm.memory
        for i in range(count):
            if solver[i]:
                anchor[i], holds[i] = h[i], budget
            elif i:
                anchor[i], holds[i] = anchor[i - 1], post_holds[i - 1]
            post_holds[i] = max(holds[i] - accepted[i], 0)
    proposal = offline().apply_caps(
        None, arm, dt, h, None, accepted, previous_rejected, anchor, holds, None, None,
    )
    return proposal, anchor, post_holds, ~accepted


def online_transitions(dt, h, accepted, solver, arm):
    def advance(state, item):
        proposal, step, accept, failed = item
        result, new = online.update_hook(arm, state, proposal, step, accept, failed)
        return new, (result, *new)

    @jax.jit
    def run(dt, h, accepted, solver):
        return jax.lax.scan(advance, online.hook_state(dt.dtype), (dt, h, accepted, solver))[1]

    return tuple(np.asarray(x) for x in run(dt, h, accepted, solver))


def compare_hooks(rows):
    dt, h, accepted, valid = logged_inputs(rows)
    solver = ~accepted & ~valid
    nonterminal = np.asarray([row["status"] == 1 for row in rows])
    s_labels = np.asarray([row["cause"] == "S" for row in rows])
    source = offline()
    arms = [
        (source.LITERATURE_HOLD, online.Arm(hold=True)),
        (source.Arm("M(0.7,5,1.2)", "M", memory=source.DEFAULT_MEMORY),
         online.Arm(memory=source.DEFAULT_MEMORY)),
    ]
    reports = {}
    for reference_arm, active_arm in arms:
        reference = offline_transitions(dt, h, accepted, solver, reference_arm)
        result = online_transitions(dt, h, accepted, solver, active_arm)
        ok = [a == b for a, b in zip(reference, result, strict=True)]
        mismatched = np.flatnonzero(~np.logical_and.reduce(ok))
        reports[reference_arm.name] = {
            "proposal_matches": int(ok[0].sum()),
            "transition_matches": int(np.logical_and.reduce(ok[1:]).sum()),
            "first_difference": int(mismatched[0]) if len(mismatched) else None,
            "passed": not len(mismatched),
        }
    return {
        "attempts": len(rows),
        "nonterminal": int(nonterminal.sum()),
        "s_matches": int((nonterminal & (s_labels == solver)).sum()),
        "arms": reports,
    }


def check(history, output, scratch):
    short = Cell(8, "cn", 1e-4)
    baseline = run_baseline(short, scratch / "short-baseline", short=True, instruments=False)
    observed = run_baseline(short, scratch / "short-hooks-off", short=True)
    difference = first_difference(
        scratch / "short-baseline" / "attempts.jsonl.gz",
        scratch / "short-hooks-off" / "attempts.jsonl.gz",
    )
    fields = ("core_status", "accepted", "rejected", "final_time", "endpoint_sha256")
    baseline_end = {field: baseline[field] for field in fields}
    observed_end = {field: observed[field] for field in fields}
    short_ok = difference is None and baseline_end == observed_end
    report = {
        "pc_c0_commit": PC_C0,
        "proposal_input": "reconstructed from PC-C0 proposal() on logged decisions, including the last row",
        "short": {
            "cell": short.key, "horizon": 0.06, "difference": difference, "passed": short_ok,
            "baseline_end": baseline_end, "observed_end": observed_end,
        },
        "streams": {}, "c_fixed": {},
    }
    dump(output, report)
    if not short_ok:
        return False

    for cell in cells64():
        path = history / f"pc-m2-trajectory-{cell.legacy_id}" / "attempts.jsonl.gz"
        digest = sha(path)
        if digest != FROZEN[cell.method, cell.rtol]:
            raise ValueError(f"{cell.legacy_id}: frozen stream SHA-256 mismatch")
        result = compare_hooks(list(read_rows(path)))
        report["streams"][cell.legacy_id] = {"sha256": digest, **result}
        dump(output, report)
        if result["s_matches"] != result["nonterminal"] or not all(
            item["passed"] for item in result["arms"].values()
        ):
            return False

    for sigma in (90, 150, 250, 400):
        pid = short.pid(dt_max=online.fixed_cap(sigma))
        dt0 = float(jnp.clip(jnp.asarray(0.01), pid.dt_min, pid.dt_max))
        expected = offline().fixed_cap(sigma)
        expected_dt0 = max(pid.dt_min, min(0.01, expected))
        report["c_fixed"][sigma] = {
            "dt_max": pid.dt_max, "dt0": dt0,
            "passed": pid.dt_max.hex() == expected.hex() and dt0.hex() == expected_dt0.hex(),
        }
    report["passed"] = all(item["passed"] for item in report["c_fixed"].values())
    dump(output, report)
    return report["passed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("scratch", type=Path)
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_enable_x64", True)
    return 0 if check(args.history, args.output, args.scratch) else 1


if __name__ == "__main__":
    raise SystemExit(main())
