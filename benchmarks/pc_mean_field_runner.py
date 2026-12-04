"""Plan and checkpoint the A2 runner sweep without opening preliminary data."""

import argparse
import hashlib
import itertools
import json
import math
import os
import re
import signal
import subprocess
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import numpy as np

from benchmarks import pc_mean_field_analysis as analysis

STATES_RUN = 47361488409
STATE_MANIFESTS = "faa9044d96d7205014d7cd189e80c16af680d27ada968bf4c18b45634a1d0be0"
RHS = ("newton", "gaussian", "smooth")
ARMS = (analysis.FFT, analysis.MF)
CODE = (
    "benchmarks/pc_mean_field_study.py",
    "benchmarks/pc_mean_field_analysis.py",
    "benchmarks/pc_mean_field_runner.py",
    "benchmarks/pc_mean_field_reporting.py",
    "moljax/experimental/mean_field_preconditioner.py",
    "benchmarks/results/pc_mf_canary.json",
)
ROOT = Path(__file__).resolve().parents[1]


def canonical(obj):
    return json.dumps(
        analysis.json_safe(obj), sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def dump(path, obj):
    tmp = path.with_suffix(path.suffix + ".next")
    tmp.write_text(canonical(obj) + "\n")
    tmp.replace(path)


def load(path):
    return json.loads(path.read_text())


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def code_blobs():
    return {
        name: subprocess.check_output(["git", "hash-object", name], cwd=ROOT, text=True).strip()
        for name in CODE
    }


def write_sums(root, names):
    (root / "SHA256SUMS").write_text(
        "".join(f"{analysis.sha(root / name)}  {name}\n" for name in names)
    )


def verify_sums(root):
    files = set()
    for line in (root / "SHA256SUMS").read_text().splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  ([a-zA-Z0-9_.-]+)", line)
        if match is None:
            raise ValueError(f"Bad manifest in {root.name}")
        sha, name = match.groups()
        path = root / name
        if (
            name in (".", "..", "SHA256SUMS")
            or name in files
            or path.is_symlink()
            or analysis.sha(path) != sha
        ):
            raise ValueError(f"Invalid digest or name in {root.name}: {name}")
        files.add(name)
    if files != {p.name for p in root.iterdir()} - {"SHA256SUMS"}:
        raise ValueError(f"Manifest inventory differs in {root.name}")
    return len(files)


def verify_states(root):
    folders = sorted(p for p in root.iterdir() if p.name.startswith("pc-"))
    manifest = {p.name: analysis.sha(p / "SHA256SUMS") for p in folders}
    if len(folders) != 51 or sha_bytes(canonical(manifest).encode()) != STATE_MANIFESTS:
        raise ValueError("The states manifests differ from the verified run 47361488409")
    if sum(verify_sums(folder) for folder in folders) != 289:
        raise ValueError("Unexpected states file count")
    return analysis.archive_rows(root)


def as_case(row):
    return row["system"], row["N"], row["basis"]


def archive_inputs(archives, problem):
    """Use the verified homogeneous arrays as well as the trajectory arrays."""
    for ident, (meta, path) in sorted(archives.items()):
        if path is None:
            continue
        p = problem(as_case(meta))
        with np.load(path, allow_pickle=False) as arrays:
            homogeneous = meta["method"] == "homogeneous"
            for off, index in enumerate(arrays["indices"]):
                state = arrays["states"][off]
                for method in ("cn", "bdf2") if homogeneous else (meta["method"],):
                    row = {k: meta[k] for k in ("system", "N", "basis", "rtol")}
                    row |= {
                        "method": method,
                        "id": (
                            f"{meta['system']}_{meta['N']}_{meta['basis']}_{method}_steady"
                            if homogeneous
                            else f"{ident}_{index}"
                        ),
                        "index": int(index),
                        "offset": off,
                        "archive_id": ident,
                        "archive": {
                            "sha256": meta["sha256"],
                            "host": meta["host"],
                            "run_id": meta["run_id"],
                        },
                        "t": float(arrays["times"][off]),
                        "h": None if homogeneous else float(arrays["h"][off]),
                        "h_prev": None if homogeneous else float(arrays["h_prev"][off]),
                    }
                    yield p, row, state


def smoke_inputs(problem):
    for kind in ("periodic", "dct"):
        system = "hopf" if kind == "periodic" else "turing"
        p = problem((system, 8, kind))
        for homogeneous in (False, True):
            yield (
                p,
                {
                    "system": system,
                    "N": 8,
                    "basis": kind,
                    "method": "cn",
                    "rtol": None if homogeneous else 1e-4,
                    "id": f"smoke_{kind}_{int(homogeneous)}",
                    "index": int(not homogeneous),
                    "t": 0.0,
                    "h": None if homogeneous else 0.01,
                    "h_prev": None,
                },
                p.steady if homogeneous else p.stack(p.y0),
            )


def freeze_probes(states):
    rankings, steady = defaultdict(list), {}
    for state in states:
        case = as_case(state)
        if state["rtol"] is not None:
            rankings[case[0], case[2]].append(state)
        elif state["method"] == "cn":
            steady[case] = state
    choices = []
    for group, rows in sorted(rankings.items()):
        ordered = sorted(rows, key=lambda x: (-x["relative_fluctuation"], x["N"], x["id"]))
        top = ordered[0]
        second = ordered[1] if len(ordered) > 1 else None
        choices.append(
            {
                "group": group,
                "visited": top["id"],
                "runner_up": second["id"] if second else None,
                "score": top["relative_fluctuation"],
                "runner_up_score": second["relative_fluctuation"] if second else None,
                "score_gap": top["relative_fluctuation"] - second["relative_fluctuation"]
                if second
                else None,
                "homogeneous": steady[as_case(top)]["id"],
                "N": top["N"],
            }
        )
    return choices


def create_plan(archives_root, smoke):
    from functools import lru_cache

    from benchmarks import pc_mean_field_study as study

    archives = verify_states(archives_root)
    problem = lru_cache()(lambda case: study.Problem(*case))
    rows = smoke_inputs(problem) if smoke else archive_inputs(archives, problem)
    states, steps, items, gaussian = {}, {}, [], {}
    for p, row, state in rows:
        desc = analysis.descriptors(p.blocks(state))
        row.update(desc)
        states[row["id"]] = row
        method = "cn" if row["index"] == 1 else row["method"]
        ratio = row["h"] / row["h_prev"] if method == "bdf2" and row["h_prev"] else 1.0
        gamma = 0.5 if method == "cn" else 1 / study.bdf2_alpha0(ratio, 1.0)
        for label, h, h_rho in study.step_sizes(row, desc["rho_mean"]):
            key = row["id"] + "/" + label
            steps[key] = {
                "state": row["id"],
                "step": label,
                "tested_h": h,
                "h_rho": h_rho,
                "gamma": float(gamma),
                "ratio": ratio,
                "effective_method": method,
            }
            for arm, rhs in itertools.product(
                study.measurement_methods(row["N"], row["basis"]), RHS
            ):
                item = [key, "solve", arm, rhs]
                if rhs == "gaussian" and arm in ARMS:
                    gaussian[key, arm] = item
                items.append(item)
    frozen = freeze_probes(states.values())
    for selected in frozen:
        for ident, label, arm in itertools.product(
            (selected["visited"], selected["homogeneous"]),
            ("1.0", "3.0"),
            ARMS,
        ):
            items.append([ident + "/" + label, "probe", arm, ""])
    canaries = []
    if smoke:
        for row in states.values():
            label = "1.0" if row["rtol"] is None else "visited"
            canaries.extend(gaussian[row["id"] + "/" + label, arm] for arm in ARMS)
        triage, inventory = {}, []
    else:
        selectors = load(ROOT / CODE[-1])
        by_trajectory = defaultdict(list)
        for row in states.values():
            if row["rtol"] is not None:
                by_trajectory[row["archive_id"]].append(row)
        for rows in by_trajectory.values():
            rows.sort(key=lambda r: r["offset"])
        for case in selectors["cases"]:
            system, basis = case["system"], case["basis"]
            for row in case["homogeneous"]:
                ident = f"{system}_64_{basis}_{row['method']}_steady/{float(row['h_rho'])}"
                canaries.extend(gaussian[ident, arm] for arm in ARMS)
            for row in case["visited"]:
                tag = study.key(system, 64, basis, row["method"], row["rtol"])
                selected = by_trajectory[tag][row["snapshot_ordinal"]]
                canaries.extend(gaussian[selected["id"] + "/visited", arm] for arm in ARMS)
        counts = Counter(item[1] for item in items)
        if counts != {"solve": 40650, "probe": 40} or len(canaries) != 90:
            raise ValueError(f"Unexpected registered enumeration {dict(counts)}")
        triage = load(archives_root / "pc-triage" / "triage_summary.json")
        inventory = [
            {
                k: row.get(k)
                for k in (
                    "id",
                    "system",
                    "N",
                    "basis",
                    "method",
                    "rtol",
                    "outcome",
                    "reason",
                    "accepted",
                    "rejected",
                    "states",
                    "sha256",
                )
            }
            for row, _ in archives.values()
        ]
    return {
        "smoke": smoke,
        "states_run": STATES_RUN,
        "states_manifests_sha256": STATE_MANIFESTS,
        "code_blobs": code_blobs(),
        "states": states,
        "steps": steps,
        "items": items,
        "canaries": canaries,
        "frozen_probes": frozen,
        "triage": triage,
        "inventory": inventory,
    }


def item_id(item):
    return "/".join(item)


def shard(plan, pending, *, smoke=False):
    if not pending:
        return []
    groups = defaultdict(list)
    for i, item in enumerate(plan["items"]):
        if item_id(item) in pending:
            groups[item[0]].append(i)
    jobs = min(
        256,
        max(1, sum(plan["items"][i][1] == "solve" for ids in groups.values() for i in ids) // 850),
    )
    jobs = 2 if smoke and len(groups) > 1 else jobs
    shards = [[] for _ in range(jobs)]
    weights = [0] * jobs
    counts = [0] * jobs
    limit = math.ceil(sum(map(len, groups.values())) / jobs)

    def cost(ids):
        row = plan["states"][plan["steps"][plan["items"][ids[0]][0]]["state"]]
        return row["N"] ** 2 * len(ids)

    for ids in sorted(groups.values(), key=lambda ids: (-cost(ids), ids[0])):
        j = min(range(jobs), key=lambda k: (counts[k] + len(ids) > limit, weights[k], k))
        shards[j].extend(ids)
        weights[j] += cost(ids)
        counts[j] += len(ids)
    assert sum(map(len, shards)) == len(pending)
    return [sorted(ids) for ids in shards if ids]


def checkpoint_rows(root, digest):
    verify_sums(root)
    meta = load(root / "job.json")
    if meta["plan_sha256"] != digest or meta["checkpoint_sha256"] != analysis.sha(
        root / "checkpoint.jsonl"
    ):
        raise ValueError(f"Checkpoint identity mismatch in {root.name}")
    with (root / "checkpoint.jsonl").open() as stream:
        return meta, [json.loads(line) for line in stream]


def pool_jobs(plan, jobs):
    """Reference is the earliest run with a full canary, then its first such job."""
    expected = {item_id(item) for item in plan["canaries"]}
    ready = {}
    for label, (_, records) in jobs.items():
        canary = {r["id"]: r for r in records if r["canary"]}
        if len(canary) == len(expected) and set(canary) == expected:
            ready[label] = canary
    order = sorted(jobs)
    reference = min(ready, default=None)
    table, pooled = [], {}
    for label in order:
        meta, records = jobs[label]
        row = {
            "run_id": label[0],
            "matrix_index": label[1],
            "cpu_model": meta.get("cpu_model"),
            "status": meta["status"],
            "complete_canary": label in ready,
            "H1_identical": None,
            "within": None,
            "other": None,
            "classifications_agree": None,
            "pooled": False,
            "checkpoints": sum(not r["canary"] for r in records),
        }
        if label in ready:
            want, seen = ready[reference], ready[label]
            homogeneous = [
                k
                for k in want
                if plan["states"][plan["steps"][want[k]["item"][0]]["state"]]["rtol"] is None
            ]
            other = sorted(set(want) - set(homogeneous))
            same = all(want[k]["iterations"] == seen[k]["iterations"] for k in homogeneous)
            near = sum(
                abs(want[k]["iterations"] - seen[k]["iterations"])
                <= max(1, 0.02 * want[k]["iterations"])
                for k in other
            )
            classes = all(
                analysis.classification(want[k]) == analysis.classification(seen[k]) for k in want
            )
            passed = same and near >= 0.95 * len(other) and classes
            row.update(
                H1_identical=same,
                within=near,
                other=len(other),
                classifications_agree=classes,
                pooled=passed,
            )
            if passed:
                for r in records:
                    if not r["canary"]:
                        if r["id"] in pooled:
                            raise ValueError(f"Pooled work repeated: {r['id']}")
                        pooled[r["id"]] = r
        table.append(row)
    return reference, table, pooled


def load_runs(plan, digest, history, run_ids):
    jobs = {}
    for run_id in run_ids:
        root = history / str(run_id)
        archived = root / "pc-plan"
        verify_sums(archived)
        if analysis.sha(archived / "enumeration.json") != digest:
            raise ValueError(f"Run {run_id} has a different enumeration")
        shards = load(archived / "shards.json")
        for idx, assigned in enumerate(shards):
            job = root / f"pc-job-{idx}"
            if not job.exists():
                jobs[(run_id, idx)] = ({"status": "missing artifact"}, [])
                continue
            meta, records = checkpoint_rows(job, digest)
            if (meta["run_id"], meta["matrix_index"]) != (run_id, idx) or meta[
                "code_blobs"
            ] != plan["code_blobs"]:
                raise ValueError(f"Wrong code, run or matrix job at {run_id}/{idx}")
            allowed = {item_id(plan["items"][i]) for i in assigned}
            seen = set()
            for row in records:
                key = (row["canary"], row["id"])
                if key in seen or (not row["canary"] and row["id"] not in allowed):
                    raise ValueError(f"Duplicated or unassigned checkpoint at {run_id}/{idx}")
                if row["code_blobs"] != plan["code_blobs"] or (
                    row["run_id"],
                    row["matrix_index"],
                ) != (run_id, idx):
                    raise ValueError(f"Inconsistent per-record provenance at {run_id}/{idx}")
                seen.add(key)
            jobs[(run_id, idx)] = (meta, records)
    return jobs


def publish_canary(folder, checkpoint, provenance, digest):
    """Snapshot the finished canary prefix without waiting for shard completion."""
    folder.mkdir()
    data = checkpoint.read_bytes()
    if sha_bytes(data) != digest:
        raise ValueError("Canary prefix differs from the running checksum")
    (folder / "checkpoint.jsonl").write_bytes(data)
    dump(
        folder / "job.json",
        provenance
        | {
            "status": "canary complete",
            "checkpoint_sha256": digest,
        },
    )
    write_sums(folder, ("checkpoint.jsonl", "job.json"))
    folder.with_suffix(".ready").touch()


class SoftStop(Exception):
    pass


def work(archives_root, plan_root, out, index, seconds, canary_out):
    started = time.monotonic()
    from functools import lru_cache

    import jax.numpy as jnp

    from benchmarks import pc_mean_field_study as study

    if os.environ.get("GITHUB_ACTIONS") != "true":
        raise RuntimeError("Registered work and its workflow smoke run only on the hosted runner")
    verify_sums(plan_root)
    file = plan_root / "enumeration.json"
    plan = load(file)
    needs = load(plan_root / "shards.json")[index]
    force_stop = load(plan_root / "planning.json")["force_stop"]
    archives = verify_states(archives_root)
    blobs = code_blobs()
    env = study.environment()
    if blobs != plan["code_blobs"] or any(env[k] != v for k, v in analysis.LAPTOP_VERSIONS.items()):
        raise ValueError("Job does not have the pinned code and environment")
    out.mkdir(parents=True, exist_ok=True)
    prov = env | {
        "run_id": int(os.environ["GITHUB_RUN_ID"]),
        "matrix_index": index,
        "code_blobs": blobs,
        "plan_sha256": analysis.sha(file),
    }
    problem = lru_cache()(lambda case: study.Problem(*case))
    status = "complete"
    running = hashlib.sha256()
    checkpoint = out / "checkpoint.jsonl"
    finished = 0

    @lru_cache(maxsize=1)
    def prepare(key):
        step = plan["steps"][key]
        row = plan["states"][step["state"]].copy()
        p = problem(as_case(row))
        if plan["smoke"]:
            row["state"] = p.steady if row["rtol"] is None else p.stack(p.y0)
            row["prev"] = row["state"]
        else:
            _, path = archives[row["archive_id"]]
            with np.load(path, allow_pickle=False) as arrays:
                row["state"] = jnp.asarray(arrays["states"][row["offset"]])
                row["prev"] = (
                    row["state"]
                    if row["rtol"] is None
                    else jnp.asarray(arrays["previous"][row["offset"]])
                )
        blocks = p.blocks(row["state"])
        gh = step["gamma"] * step["tested_h"]
        data, rhs, info = study.prepare_cell(
            p, row, blocks, gh, step["tested_h"], step["ratio"], step["effective_method"]
        )
        return p, blocks, gh, data, rhs, info

    def stop(_signum, _frame):
        raise SoftStop

    signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, max(seconds - (time.monotonic() - started), 0.001))
    try:
        with checkpoint.open("xb") as stream:
            wanted = [(True, item) for item in plan["canaries"]] + [
                (False, plan["items"][i]) for i in needs
            ]
            for ordinal, (is_canary, item) in enumerate(wanted, 1):
                key, kind, arm, rhs_name = item
                p, blocks, gh, data, rhs, info = prepare(key)
                if kind == "solve":
                    results = study.solve_cell(p, blocks, gh, data, arm, rhs[rhs_name])
                    results.setdefault("status", None)
                else:
                    results = {"fov": study.fov(p, blocks, gh, data, arm)}
                record = (
                    prov | info | results | {"id": item_id(item), "item": item, "canary": is_canary}
                )
                wire = (canonical(record) + "\n").encode()
                # Finish the checkpoint append before accepting the asynchronous budget stop.
                old = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGALRM})
                try:
                    stream.write(wire)
                    stream.flush()
                    running.update(wire)
                    finished += not is_canary
                finally:
                    signal.pthread_sigmask(signal.SIG_SETMASK, old)
                if ordinal == len(plan["canaries"]):
                    publish_canary(canary_out, checkpoint, prov, running.hexdigest())
                if force_stop and index == 0 and finished == 1:
                    # The same handler as the hosted soft budget, deterministically
                    # after a complete canary and one durable item.
                    signal.setitimer(signal.ITIMER_REAL, 0.000001)
    except SoftStop:
        status = "stopped at soft budget"
    except BaseException:
        status = "worker failed"
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        if not checkpoint.is_file():
            checkpoint.touch()
        dump(out / "job.json", prov | {"status": status, "checkpoint_sha256": running.hexdigest()})
        write_sums(out, ("checkpoint.jsonl", "job.json"))
    print(f"Matrix {index}: {status}, {finished}/{len(needs)} items", flush=True)


def recover_checkpoint(plan_root, out, index, code):
    """Preserve flushed records even if the outer watchdog interrupted Python."""
    if (out / "SHA256SUMS").is_file():
        verify_sums(out)
        return
    verify_sums(plan_root)
    out.mkdir(parents=True, exist_ok=True)
    file = out / "checkpoint.jsonl"
    complete = b""
    if file.exists():
        data = file.read_bytes()
        tail = data.rfind(b"\n") + 1
        complete = data[:tail]
        for line in complete.splitlines():
            json.loads(line)
    file.write_bytes(complete)
    cpu = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    dump(
        out / "job.json",
        {
            "status": "outer watchdog stop" if code in (124, 137) else "worker failed",
            "cpu_model": cpu,
            "run_id": int(os.environ["GITHUB_RUN_ID"]),
            "matrix_index": index,
            "code_blobs": code_blobs(),
            "plan_sha256": analysis.sha(plan_root / "enumeration.json"),
            "checkpoint_sha256": sha_bytes(complete),
        },
    )
    write_sums(out, ("checkpoint.jsonl", "job.json"))


def load_request(path):
    request = load(path)
    stage = request["stage"]
    runs = request.get("run_ids", [])
    if set(request) - {"stage", "seed", "run_ids"}:
        raise ValueError("Unexpected measurement request fields")
    if (
        stage not in ("measure", "measure-smoke", "summarize")
        or request["seed"] != 42
        or runs != sorted(set(runs))
        or any(not isinstance(i, int) or i <= 0 for i in runs)
        or len(runs) > (3 if stage == "summarize" else 1 if stage == "measure-smoke" else 2)
        or (stage == "summarize" and not runs)
    ):
        raise ValueError("Invalid A2 request")
    return request


def existing_plan(history, run_ids):
    folder = history / str(run_ids[0]) / "pc-plan"
    verify_sums(folder)
    path = folder / "enumeration.json"
    frozen = load(path)
    if frozen["code_blobs"] != code_blobs():
        raise ValueError("Code changed since enumeration")
    return frozen, analysis.sha(path)


def plan_job(request, archive, history, out):
    if request["stage"] == "summarize":
        raise ValueError("A summary request never schedules measurement jobs")
    smoke = request["stage"] == "measure-smoke"
    runs = request.get("run_ids", [])
    out.mkdir(parents=True, exist_ok=True)
    file = out / "enumeration.json"
    if runs:
        verify_states(archive)
        plan, digest = existing_plan(history, runs)
        if plan["smoke"] != smoke:
            raise ValueError("Smoke and registered results cannot be combined")
        jobs = load_runs(plan, digest, history, runs)
        _, _, pooled = pool_jobs(plan, jobs)
    else:
        plan, pooled = create_plan(archive, smoke), {}
    dump(file, plan)
    if runs and analysis.sha(file) != digest:
        raise ValueError("The frozen enumeration did not reproduce byte for byte")
    dump(out / "frozen_probes.json", plan["frozen_probes"])
    pending = {item_id(x) for x in plan["items"]} - set(pooled)
    shards = shard(plan, pending, smoke=smoke)
    dump(out / "shards.json", shards)
    n_canary = len(plan["canaries"])
    stats = []
    for i, ids in enumerate(shards):
        total = sum(plan["items"][j][1] == "solve" for j in ids)
        stats.append(
            {
                "index": i,
                "solves": total,
                "probes": len(ids) - total,
                "canary": n_canary,
                "canary_share": n_canary / (n_canary + total),
            }
        )
    dump(
        out / "planning.json",
        {
            "jobs": stats,
            "pending": len(pending),
            "already_pooled": len(pooled),
            "force_stop": smoke and not runs,
        },
    )
    write_sums(out, ("enumeration.json", "frozen_probes.json", "shards.json", "planning.json"))
    return shards


def apply_session(plan, session, output, previous=None):
    import random

    import jax

    from benchmarks import pc_mean_field_study as study
    from moljax.experimental import mean_field_preconditioner as mf

    started = datetime.now(timezone.utc)
    if session == 2:
        if previous is None:
            raise ValueError("Session 2 needs the session 1 record")
        earlier = load(previous)
        if (
            earlier["session"] != 1
            or (started - datetime.fromisoformat(earlier["started_utc"])).total_seconds() < 1800
        ):
            raise ValueError("H6 sessions must start at least 30 minutes apart")
    env = study.environment()
    if not analysis.is_laptop_environment(env):
        raise ValueError("H6 requires the pinned laptop")
    seed = 41 + session
    rng = random.Random(seed)
    cases = sorted({as_case(row) for row in plan["states"].values()})
    rng.shuffle(cases)
    all_records, order = [], []
    for system, n, basis in cases:
        p = study.Problem(system, n, basis)
        blocks = p.blocks(p.steady)
        gh = 0.01
        data = mf.prepare(blocks, p.symbol, p.diffusion, gh, kind=basis)
        vector = study.directions(p)["gaussian"].reshape(p.shape)
        actions = {
            arm: jax.jit(partial(mf.apply, method=arm, kind=basis))
            for arm in study.measurement_methods(n, basis)
        }
        actions["matvec"] = p.assemble

        def apply(arm):
            return (
                actions[arm](vector, blocks, gh) if arm == "matvec" else actions[arm](vector, data)
            )

        samples = defaultdict(list)
        for arm in actions:
            jax.block_until_ready(apply(arm))
        for _ in range(analysis.APPLY_SAMPLES):
            round_order = list(actions)
            rng.shuffle(round_order)
            order.append([system, n, basis, round_order])
            for arm in round_order:
                t0 = time.perf_counter()
                jax.block_until_ready(apply(arm))
                samples[arm].append(time.perf_counter() - t0)
        stats = {}
        for arm, ts in samples.items():
            first, third = np.quantile(ts, (0.25, 0.75))
            stats[arm] = {
                "samples": len(ts),
                "median": float(np.median(ts)),
                "iqr": float(third - first),
            }
        for arm in actions.keys() - {"matvec"}:
            all_records.append(
                {
                    "system": system,
                    "N": n,
                    "basis": basis,
                    "method": arm,
                    "apply": stats[arm],
                    "matvec": stats["matvec"],
                }
            )
        actions.clear()
        jax.clear_caches()
    dump(
        output,
        {
            "stage": "laptop_apply_cost",
            "session": session,
            "seed": seed,
            "started_utc": started.isoformat(),
            "order": order,
            "provenance": env,
            "plan_sha256": sha_bytes((canonical(plan) + "\n").encode()),
            "records": sorted(
                all_records, key=lambda x: (x["system"], x["N"], x["basis"], x["method"])
            ),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    verify = sub.add_parser("verify-states")
    verify.add_argument("archive", type=Path)
    prepare = sub.add_parser("plan")
    prepare.add_argument("request", type=Path)
    prepare.add_argument("archive", type=Path)
    prepare.add_argument("history", type=Path)
    prepare.add_argument("out", type=Path)
    worker = sub.add_parser("work")
    worker.add_argument("archive", type=Path)
    worker.add_argument("plan", type=Path)
    worker.add_argument("out", type=Path)
    worker.add_argument("index", type=int)
    worker.add_argument("seconds", type=float)
    worker.add_argument("canary_out", type=Path)
    recovery = sub.add_parser("recover-checkpoint")
    recovery.add_argument("plan", type=Path)
    recovery.add_argument("out", type=Path)
    recovery.add_argument("index", type=int)
    recovery.add_argument("code", type=int)
    summ = sub.add_parser("summary")
    summ.add_argument("history", type=Path)
    summ.add_argument("out", type=Path)
    summ.add_argument("runs", type=int, nargs="+")
    summ.add_argument("--h6", type=Path, nargs=2)
    summ.add_argument("--smoke-check", action="store_true")
    stopwatch = sub.add_parser("laptop-cost")
    stopwatch.add_argument("enumeration", type=Path)
    stopwatch.add_argument("out", type=Path)
    stopwatch.add_argument("session", type=int, choices=(1, 2))
    stopwatch.add_argument("--previous", type=Path)
    args = parser.parse_args()
    if args.command == "verify-states":
        archives = verify_states(args.archive)
        print(f"Verified 51 state and triage artifacts, 289 files, {len(archives)} configurations")
    elif args.command == "plan":
        assert os.environ.get("GITHUB_ACTIONS") == "true"
        shards = plan_job(load_request(args.request), args.archive, args.history, args.out)
        print(canonical({"index": list(range(len(shards)))}))
    elif args.command == "work":
        work(args.archive, args.plan, args.out, args.index, args.seconds, args.canary_out)
    elif args.command == "recover-checkpoint":
        recover_checkpoint(args.plan, args.out, args.index, args.code)
    elif args.command == "summary":
        from benchmarks.pc_mean_field_reporting import summarize

        summarize(args.history, args.runs, args.out, args.h6, args.smoke_check)
    else:
        verify_sums(args.enumeration.parent)
        apply_session(load(args.enumeration), args.session, args.out, args.previous)


if __name__ == "__main__":
    main()
