"""Run and score one PC-M5 cell using the Stage 0 trajectory observer."""

import argparse
import math
from collections import Counter, namedtuple
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import jax

from benchmarks import pc_c1_observer as observer
from benchmarks import pc_c1_run as stage0
from benchmarks.pc_c1_a3 import SharedPort
from benchmarks.pc_c1_problem import FIELDS, TIMES, Cell, Problem
from benchmarks.pc_c1_reference import kernels, split
from benchmarks.pc_c1_stage1_analysis import snapshot_state, snapshots
from benchmarks.pc_c1_stage1_artifact import seal_artifact, sha, verify_artifact
from benchmarks.pc_c1_stage1_estimator import build_driver as estimator_driver
from benchmarks.pc_c1_stage1_plan import read_json, write_json
from benchmarks.pc_c1_stage1_points import aligned, load_levels
from benchmarks.pc_c1_stage1_reference import STEPS, TARGETS, march
from benchmarks.pc_c1_stage1_run import TrajectoryPort, control_problem
from benchmarks.pc_m5_preconditioner import SOURCE_COMMIT, MeanField
from moljax.core import newton_krylov as nk
from moljax.core import stepping as st
from moljax.core.preconditioners import PrecondContext

ModalWork = namedtuple("ModalWork", (*observer.Work._fields, "guard_fallbacks"))
GrowingModalWork = namedtuple("GrowingModalWork", (*observer.GrowingWork._fields, "guard_fallbacks"))


def modal_steps(instruments, *, growth_solver=None):
    observed_be, observed_cn, observed_bdf2 = observer.observed_steps(
        instruments, growth_solver=growth_solver,
    )
    work_type = ModalWork if growth_solver is None else GrowingModalWork

    def be(model, y, t, h, attempt, params):
        preconditioner = attempt.at(h)
        value, stats, work = observed_be(model, y, t, h, preconditioner, params)
        return value, stats, work_type(*work, preconditioner.fallbacks)

    def cn(model, y, t, h, attempt, params):
        preconditioner = attempt.at(h / 2)
        value, stats, work = observed_cn(model, y, t, h, preconditioner, params)
        return value, stats, work_type(*work, preconditioner.fallbacks)

    def bdf2(model, y, previous, t, h, previous_h, attempt, params):
        preconditioner = attempt.at(h / nk.bdf2_alpha0(h, previous_h))
        value, stats, work = observed_bdf2(model, y, previous, t, h, previous_h, preconditioner, params)
        return value, stats, work_type(*work, preconditioner.fallbacks)

    return be, cn, bdf2


def driver_for(arm, *, growth_solver=None):
    if arm in ("F0", "F1"):
        return observer.build_driver
    old, observed = observer._DRIVER_EDITS[0]
    if observed.count("preconditioner, nk_params") != 6:
        raise ValueError("The Stage 0 implicit dispatch differs from the registered program")
    amended = (
        "                attempt_inverse = preconditioner.attempt(state.y)\n"
        + observed.replace("preconditioner, nk_params", "attempt_inverse, nk_params")
    )
    steps = modal_steps if growth_solver is None else partial(modal_steps, growth_solver=growth_solver)
    return observer.clone(
        observer.build_driver,
        [("be, cn, bdf2 = observed_steps(instruments)", "be, cn, bdf2 = modal_steps(instruments)")],
        _DRIVER_EDITS=[(old, amended), *observer._DRIVER_EDITS[1:]], modal_steps=steps,
    )


class StudyPort(TrajectoryPort):
    def __init__(self, spec, job, output, problem, realization=0, expected=None, *, targets=TIMES):
        if type(realization) is not int or realization not in range(5):
            raise ValueError(f"Unregistered PC-M5 realization: {realization}")
        nominal = job["dt0"]
        for _ in range(realization):
            nominal = math.nextafter(nominal, 0.0)
        self.estimator = spec["arm"] in {"X0", "X1"}
        super().__init__(
            "E" if self.estimator else "B", 0, job["horizon"], output, expected,
            nominal=nominal, targets=targets,
        )
        self.problem = problem
        self.newton_tol = spec["newton_tol"]
        self.inverse = (problem.preconditioner if spec["arm"] in ("F0", "F1")
                        else MeanField(problem, at_mean=spec["arm"] == "P1"))
        self.build_driver = (partial(estimator_driver, primary_inverse=self.inverse) if self.estimator
                             else driver_for(spec["arm"]))

    def build(self, model, method, max_steps, save_every, pid, preconditioner, params, watch, **kwargs):
        if self.estimator:
            return SharedPort.build(self, model, method, max_steps, save_every, pid, self.problem.preconditioner,
                                    params._replace(newton_tol=self.newton_tol), watch, **kwargs)
        return super().build(model, method, max_steps, save_every, pid, self.inverse,
                             params._replace(newton_tol=self.newton_tol), watch, **kwargs)


def failure_label(row, newton_tol):
    if row["cause"] != "S":
        return None

    def magnitude(solve):
        value = abs(float(solve["final_res_norm"]))
        return value if math.isfinite(value) else math.inf

    candidates = [solve for role in ("primary", "auxiliary") if (solve := row[role]) is not None
                  and (not solve["converged"] or not solve["finite"])]
    worst = max(candidates, key=magnitude)
    if magnitude(worst) <= 10 * newton_tol:
        return "Floor"
    return "Budget" if worst["krylov_budget_exhausted"] else "Other"


def callback_free_driver(problem, cell, port, steps, *, growth_solver=None):
    """Keep the instrumented arm's method and solve settings without its observer."""
    method = cell.method_enum
    pid = cell.pid()
    params = stage0.nk_params(cell)._replace(newton_tol=port.newton_tol)
    if port.estimator:
        return estimator_driver(
            problem.model, method, steps, steps, pid, problem.preconditioner, params, None,
            instruments=False, primary_inverse=port.inverse,
        )
    builder = st._build_adaptive_driver
    if isinstance(port.inverse, MeanField):
        be_step, cn_step, bdf2_step = st.be_step, st.cn_step, st.bdf2_step
        if growth_solver is not None:
            newton = observer.clone(nk.newton_krylov_solve, _gmres_solve=growth_solver)
            be_step, cn_step, bdf2_step = tuple(
                observer.clone(step, newton_krylov_solve=newton)
                for step in (be_step, cn_step, bdf2_step)
            )

        def be(model, y, t, h, attempt, params):
            return be_step(model, y, t, h, attempt.at(h), params)

        def cn(model, y, t, h, attempt, params):
            return cn_step(model, y, t, h, attempt.at(h / 2), params)

        def bdf2(model, y, previous, t, h, previous_h, attempt, params):
            c = h / st.bdf2_alpha0(h, previous_h)
            return bdf2_step(model, y, previous, t, h, previous_h, attempt.at(c), params)

        unmodified = observer._DRIVER_EDITS[0][0]
        if unmodified.count("preconditioner, nk_params") != 6:
            raise ValueError("The core implicit solve dispatch differs from the registered program")
        modified = (
            "                attempt_inverse = preconditioner.attempt(state.y)\n"
            + unmodified.replace("preconditioner, nk_params", "attempt_inverse, nk_params")
        )
        builder = observer.clone(builder, [(unmodified, modified)], be_step=be, cn_step=cn, bdf2_step=bdf2)
    return builder(
        problem.model, method, steps, steps, st.CFLParams(), pid, port.inverse, params,
        st._DEFAULT_MAX_REJECTIONS_PER_STEP,
    )


def apply_time(problem, inverse, step):
    context = PrecondContext(grid=problem.grid, dt=step, params=problem.model.params)
    if isinstance(inverse, MeanField):
        inverse = inverse.attempt(problem.y0).at(step)
    residual = problem.model.rhs(problem.y0, 0.0)
    apply = jax.jit(lambda rhs: inverse.apply(rhs, context))
    jax.block_until_ready(apply(residual))
    times = []
    for _ in range(50):
        started = perf_counter()
        jax.block_until_ready(apply(residual))
        times.append(perf_counter() - started)
    return dict(median_seconds=median(times), samples=len(times), implicit_step=step)


def verified_levels(reference, job):
    verify_artifact(reference)
    row = read_json(reference / "reference.json")
    source = row["job"]
    if (source["id"] != job["reference"] or source["seed"] != job["seed"] or source["size"] != job["size"]
            or source["horizon"] != 2 or row["status"] != "complete"
            or not row["rhs_identity"]["passed"] or "L8" not in row["levels"]):
        raise ValueError("Missing or incompatible L8 reference")
    return load_levels(reference)["L8"]


def reference_errors(output, problem, levels):
    available = snapshots(output)
    advance, partial = kernels(*split(problem))
    result = {}
    for target in TARGETS:
        item = available.get(target)
        if item is None:
            result[str(target)] = dict.fromkeys(FIELDS)
            continue
        actual = item["time"]
        reference = march(levels[target], target, (actual,), STEPS["L8"], advance, partial)[actual]
        result[str(target)] = aligned(reference, snapshot_state(item["path"]))
    return result


def within_accuracy(candidate, baseline):
    return all(
        candidate[str(t)][field] is not None and baseline[str(t)][field] is not None
        and candidate[str(t)][field] <= 1.1 * baseline[str(t)][field]
        for t in TARGETS for field in FIELDS
    )


def assess(job, records):
    by_arm = {(row["arm"], row["newton_tol"]): row for row in records}
    tol = 1e-8 if job["size"] == 64 else 1e-7
    if job["problem"] != "schnakenberg":
        baseline, mean = (by_arm[arm, tol] for arm in ("F0", "M0"))
        passed = baseline["complete"] and mean["complete"]
        return dict(controls=passed and mean["jvps"] <= 1.05 * baseline["jvps"]
                    and mean["seconds"] <= 1.15 * baseline["seconds"])
    baseline, mean = (by_arm[arm, tol] for arm in ("F1", "M1"))
    passed = baseline["complete"] and mean["complete"]
    row = {}
    if job["role"] == "confirmatory":
        row.update(work=passed and mean["jvps"] <= 0.5 * baseline["jvps"],
                   failures=mean["complete"] and mean["attempts"] > 0
                   and mean["solver_failures"].get("Budget", 0) <= 0.01 * mean["attempts"])
    if job["reference"] is not None:
        row["accuracy"] = passed and within_accuracy(mean["errors"], baseline["errors"])
    return row


def study_decision(plan, cells):
    expected = {job["id"] for job in plan["jobs"]}
    if expected != set(cells):
        raise ValueError(f"Cell reports differ from the plan: missing {sorted(expected - set(cells))}")
    verdicts = {}
    for label in ("failures", "work", "accuracy", "controls"):
        observed = {key: value[label] for key, value in cells.items() if label in value}
        if not observed:
            raise ValueError(f"No registered observations for {label}")
        verdicts[label] = dict(passed=all(observed.values()), cells=observed)
    if all(verdicts[label]["passed"] for label in ("failures", "work", "accuracy")):
        recommendation = ("state-aware mean-field option" if verdicts["controls"]["passed"]
                          else "per-model option")
    else:
        recommendation = "negative result"
    return dict(verdicts=verdicts, decision=recommendation)


def run_job(job, output, reference=None):
    if job["reference"] is not None and reference is None:
        raise ValueError("This cell waits for its Stage 1 reference artifact")
    levels = None if job["reference"] is None else verified_levels(reference, job)
    problem = (Problem(job["size"], job["seed"]) if job["problem"] == "schnakenberg"
               else control_problem(job["problem"], job["size"]))
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for spec in job["runs"]:
        name = spec["id"]
        cell = Cell(job["size"], job["method"], job["rtol"], job["seed"], spec["nk"])
        directory = output / name
        port = StudyPort(spec, job, directory, problem)
        with (patch.object(stage0, "Problem", lambda *_: problem),
              patch.object(stage0, "cpu_model", lambda: "withheld")):
            run = port.record(cell, directory)
        labels, fallbacks = Counter(), Counter()
        for row in stage0.read_rows(directory / "attempts.jsonl.gz"):
            label = failure_label(row, spec["newton_tol"])
            if label is not None:
                labels[label] += 1
            for role in ("primary", "auxiliary"):
                fallbacks[role] += row[role].get("guard_fallbacks", 0)
        errors = reference_errors(directory, problem, levels) if levels is not None else None
        timing = apply_time(problem, port.inverse, job["dt0"])
        records.append(spec | dict(
            complete=run["complete"], final_time=run["final_time"], seconds=run["seconds"],
            jvps=run["counts"].get("jvps", 0), attempts=run["counts"].get("attempts", 0),
            solver_failures=dict(labels), fallbacks=dict(fallbacks), apply=timing, errors=errors,
            program_sha256=port.hashes[0],
        ))
        jax.clear_caches()
    write_json(output / "cell.json", dict(job=job["id"], outcomes=assess(job, records), runs=records,
                                         preconditioner_source_commit=SOURCE_COMMIT,
                                         reference_manifest_sha256=sha(reference / "SHA256SUMS")
                                         if levels is not None else None))
    seal_artifact(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "summarize"))
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--job")
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    plan = read_json(args.plan)
    if args.action == "summarize":
        cells = {}
        for job in plan["jobs"]:
            directory = args.output / job["id"]
            verify_artifact(directory)
            report = read_json(directory / "cell.json")
            if report["job"] != job["id"]:
                raise ValueError("Cell identity differs from plan")
            cells[report["job"]] = report["outcomes"]
        write_json(args.output / "decision.json", study_decision(plan, cells))
        return
    if not plan["fits_ceiling"]:
        parser.error("The frozen plan exceeds the registered ceiling")
    if args.job is None:
        parser.error("--job is required for a trajectory job")
    job, = (job for job in plan["jobs"] if job["id"] == args.job)
    jax.config.update("jax_enable_x64", True)
    run_job(job, args.output, args.reference)


if __name__ == "__main__":
    main()
