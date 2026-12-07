"""Schedule the authorised one-attempt probe rerun without changing study code."""

import json
import re
import signal
import sys
from pathlib import Path
from time import perf_counter

from benchmarks import pc_m2_plan as plan
from benchmarks import pc_m2_summary as summary

SOURCE = 47703751061
SELECTED = {
    "schnakenberg_64_periodic_bdf2_0.0001_D1": [7132, 11896],
    "schnakenberg_64_periodic_bdf2_1e-06_D1": [18917, 3736],
    "schnakenberg_64_periodic_cn_0.0001_D1": [880, 10945],
}
REQUEST = {"stage": "targeted-probes", "source": SOURCE, "attempts": SELECTED}


def matrix(request):
    if request != REQUEST:
        raise ValueError("unexpected targeted probe selection")
    return [
        {"kind": "probe-shard", "id": tag, "run": SOURCE, "attempt": attempt}
        for tag, attempts in SELECTED.items()
        for attempt in attempts
    ]


def probe(tag, attempt, source, output, estimator_path):
    from benchmarks import pc_m2_worker as worker

    summary.verify(source)
    meta = summary.load(source / "trajectory.json")
    if (
        attempt not in SELECTED[tag]
        or meta["selected_probes"] != SELECTED[tag]
        or meta["id"] != tag
        or not meta["complete"]
        or meta["short"]
        or meta["source"] != plan.code()
        or int(meta["environment"]["run_id"]) != SOURCE
    ):
        raise ValueError("targeted probe source does not match the registered selection")
    (sample,) = worker.unpack(source, [attempt])
    problem, _, _ = worker.setup(plan.configs()[tag])
    estimator = worker.checks.load_pr18(estimator_path)
    started = perf_counter()
    result = worker.checks.probes(problem, meta["system"], sample, estimator)
    shard = result | {"id": attempt, "reservoir": "R_A", "seconds": perf_counter() - started}
    worker.archive.dump(
        output / "shard.json",
        {
            "config": tag,
            "probe": shard,
            "source": meta["source"],
            "input": summary.sha(source / "SHA256SUMS"),
            "environment": worker.mf.environment(),
        },
    )


def assemble(history):
    for run in sorted(history.iterdir()):
        for tag, attempts in SELECTED.items():
            group = run / f"pc-m2-probe-{tag}"
            if group.exists():
                continue
            rows = []
            for attempt in attempts:
                folder = run / f"pc-m2-probe-shard-{tag}-{attempt}"
                if not folder.is_dir():
                    continue
                summary.verify(folder)
                if (folder / "exit").read_text().strip() != "0":
                    continue
                doc = summary.load(folder / "shard.json")
                endpoint = history / str(SOURCE) / f"pc-m2-trajectory-{tag}"
                if (
                    doc["config"] != tag
                    or doc["probe"]["id"] != attempt
                    or doc["source"] != plan.code()
                    or doc["input"] != summary.sha(endpoint / "SHA256SUMS")
                    or str(doc["environment"]["run_id"]) != run.name
                ):
                    raise ValueError("targeted probe artifact does not match its assignment")
                rows.append(doc)
            if len(rows) != len(attempts):
                continue
            group.mkdir()
            first = rows[0]
            meta = {k: first[k] for k in ("input", "source", "environment")}
            meta.update({"id": tag, "kind": "probe", "short": False, "expected": attempts})
            (group / "follow.json").write_text(json.dumps(meta, sort_keys=True) + "\n")
            (group / "probe.jsonl").write_text(
                "".join(json.dumps(r["probe"], sort_keys=True) + "\n" for r in rows)
            )
            (group / "SHA256SUMS").write_text(
                "".join(f"{summary.sha(p)}  {p.name}\n" for p in sorted(group.iterdir()))
            )


if __name__ == "__main__":
    action, *args = sys.argv[1:]
    if action == "matrix" and len(args) == 1:
        print(json.dumps({"include": matrix(summary.load(Path(args[0])))}))
    elif action == "probe" and len(args) == 5:
        tag, attempt, *paths = args
        if not re.fullmatch(r"[1-9][0-9]*", attempt):
            raise ValueError("invalid attempt ID")
        signal.alarm(330 * 60)
        probe(tag, int(attempt), *map(Path, paths))
    elif action == "assemble" and len(args) == 1:
        assemble(Path(args[0]))
    else:
        raise ValueError("invalid targeted probe command")
