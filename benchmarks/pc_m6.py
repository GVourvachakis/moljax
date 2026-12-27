"""Run the registered PC-M6 arms on the PC-M5 trajectory and timing paths."""

import argparse
from collections import Counter
from pathlib import Path

import jax

from benchmarks import pc_c1_run as stage0
from benchmarks.pc_c1_fidelity import lower_python_steps
from benchmarks.pc_c1_problem import Cell, Problem
from benchmarks.pc_c1_stage1_artifact import seal_artifact, sha, verify_artifact
from benchmarks.pc_c1_stage1_plan import read_json, write_json
from benchmarks.pc_c1_stage1_run import control_problem
from benchmarks.pc_m5 import StudyPort, callback_free_driver, driver_for, failure_label
from benchmarks.pc_m5_a1 import record_trajectory, time_controls
from benchmarks.pc_m6_gmres import SOURCE_COMMIT, grow_solve
from benchmarks.pc_m6_plan import PC_M5, REPEATS


class GrowthPort(StudyPort):
    """Use M0's settings and preconditioner with the growing solver in both solves."""

    def __init__(self, spec, job, output, problem, realization=0, expected=None):
        if spec["nk"] != "K0":
            raise ValueError("The growing solver must start with M0's basis size")
        super().__init__(spec | {"arm": "M0"}, job, output, problem, realization, expected)
        self.build_driver = driver_for("M0", growth_solver=grow_solve)


def port_for(spec):
    return GrowthPort if spec["arm"] == "MG" else StudyPort


def make_problem(job):
    if job["problem"] == "schnakenberg":
        return Problem(job["size"], job["seed"])
    return control_problem(job["problem"], job["size"])


def lowered_hash(job, spec, realization, problem, port_type):
    cell = Cell(job["size"], job["method"], job["rtol"], job["seed"], spec["nk"])
    port = port_type(spec, job, Path("."), problem, realization)
    limit = stage0.MAX_STEPS
    watch = stage0.observer.Observer(lambda row: None, seed=cell.seed)
    port.build(problem.model, cell.method_enum, limit, limit, cell.pid(),
               problem.preconditioner, stage0.nk_params(cell), watch,
               rho=lambda y: stage0.observer.reaction_radius(problem, y), instruments=True)
    _, hashes = lower_python_steps(
        port.driver, problem.y0, 0.0, job["horizon"], (port.dt0,),
    )
    return hashes[0]


def check_programs(plan, output):
    """Compare default programs with the archived PC-M5 hashes and pin this launch."""
    verify_artifact(PC_M5)
    path = PC_M5 / "pc_m5_a1.json"
    if sha(path) != plan["source_sha256"]:
        raise ValueError("The PC-M5 pricing source differs from the frozen plan")
    a1 = read_json(path)
    checked = 0
    for cell in a1["cells"].values():
        job = cell["job"]
        if job["size"] != 64 or (job["problem"] != "schnakenberg" and job["rtol"] != 1e-4):
            continue
        problem = make_problem(job)
        for spec in cell["runs"]:
            if spec["arm"] not in ("M0", "M1"):
                continue
            actual = lowered_hash(job, spec, 0, problem, StudyPort)
            if actual != spec["program_sha256"]:
                raise ValueError(f"{job['id']} {spec['arm']}: PC-M5 program changed")
            checked += 1
        jax.clear_caches()
    print(f"{checked} archived PC-M5 M0/M1 hashes match", flush=True)

    matrix = []
    for entry in plan["jobs"]:
        expected = {}
        for cell in entry["cells"]:
            problem = make_problem(cell)
            expected[cell["id"]] = {
                spec["arm"]: lowered_hash(cell, spec, entry["realization"], problem, port_for(spec))
                for spec in cell["runs"]
            }
            jax.clear_caches()
        matrix.append({"id": entry["id"], "expected": expected})
        print(f"{entry['id']}: recorded {sum(map(len, expected.values()))} hashes", flush=True)
    write_json(output, {"include": matrix})


def callback_free(problem, cell, port, steps):
    solver = grow_solve if isinstance(port, GrowthPort) else None
    return callback_free_driver(problem, cell, port, steps, growth_solver=solver)


def solve_counts(rows, newton_tol):
    labels = Counter()
    cycles = grown = iterations = 0
    for row in rows:
        label = failure_label(row, newton_tol)
        if label is not None:
            labels[label] += 1
        for solve in (row["primary"], row["auxiliary"]):
            if solve is not None:
                cycles += solve["gmres_cycles"]
                grown += solve.get("grown_cycles", 0)
                iterations += solve.get("grown_iterations", 0)
    return {
        "solver_failures": {name: labels[name] for name in ("Floor", "Budget", "Other")},
        "gmres_cycles": cycles, "grown_cycles": grown, "grown_iterations": iterations,
        "growth_share": grown / cycles if cycles else None,
    }


def run_cell(cell, realization, work, expected):
    main = cell["problem"] == "schnakenberg"
    problem = make_problem(cell)
    records, configurations = [], []
    for spec in cell["runs"]:
        print(f"{cell['id']} r{realization} {spec['arm']}", flush=True)
        directory = work / spec["id"]
        config, port, run = record_trajectory(
            cell, spec, directory, problem, realization, expected[spec["arm"]],
            port_type=port_for(spec),
        )
        counts = solve_counts(stage0.read_rows(directory / "attempts.jsonl.gz"), spec["newton_tol"])
        records.append({
            "arm": spec["arm"], "complete": run["complete"], "status": run["core_status"],
            "final_time": run["final_time"], "accepted": run["accepted"], "rejected": run["rejected"],
            "attempts": run["counts"].get("attempts", 0), "jvps": run["counts"].get("jvps", 0),
            "residual_evaluations": run["counts"].get("residual_evaluations", 0),
            "rejections_by_cause": {key: n for key, n in run["causes"].items() if key != "A"},
            "requested_dt0": run["requested_dt0"], "attempted_dt0": run["attempted_dt0"],
            "program_sha256": run["lowered_sha256"], "endpoint_sha256": run["endpoint_sha256"],
            "stream_sha256": run["stream_sha256"], **counts,
        })
        if not main:
            configurations.append((spec, config, port))
        else:
            jax.clear_caches()
    if not main:
        timing = time_controls(problem, configurations, cell, repeats=REPEATS, make_driver=callback_free)
        for spec, row in zip(cell["runs"], records, strict=True):
            result = timing[spec["id"]]
            result["matches_counted_counts"] = all(
                (trial["accepted"], trial["rejected"], trial["status"], trial["final_time"])
                == (row["accepted"], row["rejected"], row["status"], row["final_time"])
                for trial in result["trials"]
            )
            row["timing"] = result
    return {"cell": cell["id"], "problem": cell["problem"], "realization": realization, "runs": records}


def run_job(plan_path, job_id, work, output, study, expected):
    plan = read_json(plan_path)
    job, = (job for job in plan["jobs"] if job["id"] == job_id)
    if expected.keys() != {cell["id"] for cell in job["cells"]}:
        raise ValueError(f"{job_id}: missing checked program hashes")
    records = [
        run_cell(cell, job["realization"], work / cell["id"], expected[cell["id"]])
        for cell in job["cells"]
    ]
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "job.json", {
        "job": job, "records": records, "source_commit": SOURCE_COMMIT,
        "study_commit": study, "plan_sha256": sha(plan_path), "program_hashes": expected,
    })
    seal_artifact(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--job")
    parser.add_argument("--work", type=Path)
    parser.add_argument("--study")
    parser.add_argument("--expected", type=Path)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    plan = read_json(args.plan)
    if not plan["fits_ceiling"] or plan["runner_seconds"] > plan["ceiling_runner_seconds"]:
        parser.error("The frozen PC-M6 plan is over its runner-hour ceiling")
    if args.job is None:
        check_programs(plan, args.output)
    else:
        run_job(args.plan, args.job, args.work, args.output, args.study, read_json(args.expected))


if __name__ == "__main__":
    main()
