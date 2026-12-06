"""PC-M2 configuration identities, request validation and static runner matrix."""

import hashlib
import itertools
import json
import re
import sys
from pathlib import Path

PROTOCOL = "benchmarks/results/PC_M2_PROTOCOL.md"
REQUEST = "benchmarks/results/pc_m2_run_request.json"
CASES = tuple(
    (system, n, "periodic")
    for system in ("hopf", "turing", "schnakenberg", "gray_scott")
    for n in (64, 128)
) + (("turing", 64, "dct"),)
MAX_STEPS = 2_000_000
SEED = 42


def case_key(row):
    return f"{row['system']}_{row['N']}_{row['basis']}"


def configs():
    result = {}
    for case, (method, rtol, dt) in itertools.product(
        CASES, itertools.product(("cn", "bdf2"), (1e-4, 1e-6), (1, 4))
    ):
        system, n, basis = case
        row = dict(system=system, N=n, basis=basis, method=method, rtol=rtol, D=dt)
        tag = f"{case_key(row)}_{method}_{rtol:g}_D{dt}"
        result[tag] = row | {"id": tag, "primary": tag}
        if method == "cn" and rtol == 1e-4 and dt == 1 and (n == 64 or system == "schnakenberg"):
            result[tag + "_rep"] = row | {"id": tag + "_rep", "primary": tag}
    return result


def code():
    root = Path(__file__).resolve().parents[1]
    files = sorted((root / "benchmarks").glob("pc_m2_*.py"))
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [*files, root / PROTOCOL]
    }


def validate(request):
    stage = request["stage"]
    if stage == "smoke":
        if request != {"stage": "smoke", "N": 8, "seed": SEED}:
            raise ValueError("unexpected smoke request")
        return [{"kind": "smoke", "id": "n8", "run": 0}]
    all_rows = configs()
    expected = {
        "measure": {"stage", "ids", "excluded"},
        "replay-probe": {"stage", "sources", "ids"},
        "summarize": {"stage", "runs", "excluded"},
    }
    if stage not in expected or set(request) != expected[stage]:
        raise ValueError("unexpected request keys")
    ids = request.get("ids", [])
    if not isinstance(ids, list) or len(set(ids)) != len(ids):
        raise ValueError("duplicate or invalid job IDs")
    excluded = request.get("excluded", {})
    if not set(excluded) <= all_rows.keys() or not all(
        isinstance(h, (int, float)) and 5 < h < float("inf") for h in excluded.values()
    ):
        raise ValueError("invalid exclusions")
    if stage == "measure":
        if not ids or not set(ids) <= all_rows.keys() - excluded.keys():
            raise ValueError("invalid measurement plan")
        return [{"kind": "trajectory", "id": tag, "run": 0} for tag in ids]
    if stage == "replay-probe":
        sources = request["sources"]
        if not sources or not all(
            tag in all_rows and all_rows[tag]["primary"] == tag and type(run) is int and run > 0
            for tag, run in sources.items()
        ):
            raise ValueError("invalid trajectory source")
        output = []
        for tag in ids:
            match = re.fullmatch(r"(replay|probe):(.+)", tag)
            if not match or match[2] not in sources:
                raise ValueError("invalid replay or probe ID")
            kind, key = match.groups()
            row = all_rows[key]
            if kind == "probe" and (row["N"] != 64 or row["D"] != 1):
                raise ValueError("probe outside registered cohort")
            output.append({"kind": kind, "id": key, "run": sources[key]})
        if not output:
            raise ValueError("empty replay or probe request")
        return output
    runs = request["runs"]
    if not isinstance(runs, list) or not runs or not all(type(r) is int and r > 0 for r in runs):
        raise ValueError("invalid summary source runs")
    return [{"kind": "summary", "id": "hosted", "run": 0}]


if __name__ == "__main__":
    print(json.dumps({"include": validate(json.loads(Path(sys.argv[1]).read_text()))}))
