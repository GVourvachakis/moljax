"""Hosted Stage 0 reference adequacy ladder, yardstick and analysis."""

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

from benchmarks import pc_c1_a5_analysis as report
from benchmarks.pc_c1_a3 import SharedPort
from benchmarks.pc_c1_alignment import compare
from benchmarks.pc_c1_problem import FIELDS, TIMES, Cell, Problem
from benchmarks.pc_c1_reference import grid_index, initial, kernels, rhs_identity, split, stable
from benchmarks.pc_c1_run import cpu_model, dump, sha

STAGE = Path("benchmarks/results/pc_c1/stage0")
PAIRS = ((64, 42), (64, 43), (64, 44), (128, 42))
LEVELS = {2: 1.25e-4, 3: 6.25e-5, 4: 3.125e-5}
HORIZON = 6.0
TOLERANCES = report.TOLERANCE_LABELS
FLAGS = ("avx2", "avx512f", "avx512dq", "avx512vl", "fma")
PORTS = ("port-0", "port-1", "port-2")
METHODS = ("cn", "bdf2")


def load(path):
    return json.loads(path.read_text())


def host_record(output):
    flags = next(
        line.partition(":")[2].split() for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.partition(":")[0].strip() == "flags"
    )
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "cpu_model": cpu_model(), "flags": {flag: flag in flags for flag in FLAGS},
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "workflow_run": os.environ.get("GITHUB_RUN_ID"),
        "python": sys.version.split()[0],
        "packages": {name: version(name) for name in ("jax", "jaxlib", "numpy", "scipy")},
    }
    dump(output / "job.json", metadata)


@dataclass(frozen=True)
class SnapshotSet:
    directory: Path
    source: str
    cell: str
    endpoint: str
    cpu: str
    targets: dict

    @classmethod
    def read(cls, inputs, source, cell):
        directory = inputs / source
        metadata = load(directory / "trajectory.json")
        if not metadata["complete"] or metadata["cell"]["key"] != cell.key:
            raise ValueError(f"{source} is not a completed run of {cell.key}")
        saved = {float(t): row for t, row in load(directory / "snapshots.json").items()}
        targets = {t: saved[t] for t in report.REFERENCE_TIMES}
        for entry in targets.values():
            if not (directory / f"snapshot-{entry['index']}.npz").is_file():
                raise FileNotFoundError(f"{source} is missing snapshot index {entry['index']}")
        return cls(directory, source, cell.key, metadata["endpoint_sha256"], metadata["cpu_model"], targets)

    def coordinates(self):
        return {"source": self.source, "cell": self.cell, "endpoint_sha256": self.endpoint}

    def state(self, target):
        return read_state(self.directory / f"snapshot-{self.targets[target]['index']}.npz")


def selection(inputs, size, seed):
    wave2, yardstick = [], []
    for method in METHODS:
        for rtol, label in TOLERANCES.items():
            for nk in ("K0", "K1") if seed == 42 else ("K0",):
                cell = Cell(size, method, rtol, seed, nk)
                source = f"waves/pc-c1-b-{size}-{seed}-{method}-{label}-{nk}"
                baseline = SnapshotSet.read(inputs, source, cell)
                wave2.append(baseline)
                if (size, seed) != (64, 42):
                    continue

                earlier = f"fidelity/pc-c1-a4-cell-{method}-{label}"
                names = PORTS if nk == "K0" else ("K1-port",)
                candidates = [baseline]
                candidates.extend(SnapshotSet.read(inputs, f"{earlier}/{name}", cell) for name in names)
                if nk == "K1":
                    new = f"yard/pc-c1-a5-yard-{method}-{label}"
                    candidates.extend(SnapshotSet.read(inputs, f"{new}/{name}", cell) for name in PORTS)
                unique = {}
                for candidate in candidates:
                    unique.setdefault(candidate.endpoint, candidate)
                yardstick.extend(unique.values())
    return wave2, yardstick


def run_yardstick(method, tolerance, output):
    host_record(output)
    dt1 = float(np.nextafter(0.01, np.inf))
    steps = (0.01, dt1, float(np.nextafter(dt1, np.inf)))
    cell = Cell(64, method, tolerance, nk="K1")
    shared = SharedPort(steps)
    rows = {name: shared.record(cell, output / name) for name in PORTS}
    dump(output / "yardstick.json", {
        "cell": cell.key, "records": rows, "lowered_sha256": shared.hashes,
        "compiled_calls": shared.calls, "initial_steps": steps,
    })
    return True


def read_state(path, prefix=""):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[f"{prefix}{name}"] for name in FIELDS}


def sample_times(wave2, yardstick):
    times = set()
    for realization in [*wave2, *yardstick]:
        for target, row in realization.targets.items():
            t = row["time"]
            if t > HORIZON:
                raise ValueError(f"{realization.source} at target {target:g} has actual t={t:.17g} beyond 6")
            times.add(t)
    return sorted(times)


def integrate_ladder(problem, dt, operators, reaction, times):
    advance, partial = kernels(operators, reaction)
    checks = {round(i * 0.5 / dt) for i in range(round(2 * HORIZON) + 1)}
    main = {round(t / dt): i for i, t in enumerate(report.REFERENCE_TIMES)}
    partials = {}
    for i, t in enumerate(times):
        partials.setdefault(grid_index(t, dt), []).append((i, t))

    snapshots = {}
    current = 0
    y = initial(problem)
    for index in sorted(checks | main.keys() | partials.keys()):
        if index != current:
            y = jax.block_until_ready(advance(y, current, index - current, dt))
        t = index * dt
        if index in checks and not stable(y):
            return snapshots, t
        if index in main:
            snapshots.update({f"target_{main[index]}_{f}": np.asarray(y[f]) for f in FIELDS})
        for i, time in partials.get(index, ()):
            h = time - t
            evaluated = y if h == 0 else partial(y, t, h)
            snapshots.update({f"sample_{i}_{f}": np.asarray(evaluated[f]) for f in FIELDS})
        current = index
    return snapshots, None


def run_ladder(size, seed, level, inputs, output):
    host_record(output)
    start = perf_counter()
    problem = Problem(size, seed)
    operators, reaction = split(problem)
    identity = rhs_identity(problem, seed, operators, reaction)
    dt = LEVELS[level]
    metadata = {
        "size": size, "seed": seed, "level": level, "dt": dt, "rhs_identity": identity,
        "status": "rhs_identity_failed", "horizon": HORIZON,
    }
    dump(output / "ladder.json", metadata)
    if not identity["passed"]:
        return False

    wave2, yardstick = selection(inputs, size, seed) if level == 4 else ([], [])
    times = sample_times(wave2, yardstick)
    states, unstable = integrate_ladder(problem, dt, operators, reaction, times)
    metadata.update(seconds=perf_counter() - start, instability_time=unstable)
    if unstable is not None:
        metadata["status"] = "unstable"
        dump(output / "ladder.json", metadata)
        return False

    np.savez(output / "states.npz", **states)
    metadata.update(
        status="complete", targets=report.REFERENCE_TIMES, sample_times=times,
        yardstick=[item.coordinates() for item in yardstick],
    )
    dump(output / "ladder.json", metadata)
    return True


def snapshot_errors(size, seed, rows, archive, samples, cache):
    results = []
    for realization in rows:
        for target, row in realization.targets.items():
            key = realization.source, target
            t = row["time"]
            if key not in cache:
                reference = read_state(archive, f"sample_{samples[t]}_")
                cache[key] = realization.coordinates() | {
                    "size": size, "seed": seed, "target": target, "time": t, "cpu_model": realization.cpu,
                } | compare(reference, realization.state(target))
            results.append(cache[key])
    return results


def analyze(inputs, output):
    host_record(output)
    ladder, settled, base, yard, references = [], [], [], [], []
    for size, seed in PAIRS:
        coarse = inputs / f"waves/pc-c1-ref-{size}-{seed}-coarse/states.npz"
        fine = inputs / f"waves/pc-c1-ref-{size}-{seed}-fine/states.npz"
        folders = [inputs / f"ladder/pc-c1-a5-ref-{size}-{seed}-L{level}" for level in LEVELS]
        records = [load(folder / "ladder.json") for folder in folders]
        references.extend(records)
        if any(record["status"] != "complete" for record in records):
            raise ValueError(f"the reference ladder did not finish for {(size, seed)}")
        states = [folder / "states.npz" for folder in folders]
        for j, t in enumerate(report.REFERENCE_TIMES):
            i = TIMES.index(t)
            levels = [read_state(path, f"{i}_") for path in (coarse, fine)]
            levels.extend(read_state(path, f"target_{j}_") for path in states)
            row = {"size": size, "seed": seed, "target": t} | report.ladder_at(levels)
            ladder.append(row)
            if t == 5:
                settled.append({"size": size, "seed": seed, "target": t} | row["indicators"][0])
        i = TIMES.index(10.0)
        settled.append({"size": size, "seed": seed, "target": 10.0} | compare(
            read_state(fine, f"{i}_"), read_state(coarse, f"{i}_"),
        ))
        wave2, yardstick = selection(inputs, size, seed)
        if [item.coordinates() for item in yardstick] != records[-1]["yardstick"]:
            raise ValueError(f"the yardstick selection disagrees with L4 for {(size, seed)}")
        times = {t: i for i, t in enumerate(records[-1]["sample_times"])}
        cache = {}
        base.extend(snapshot_errors(size, seed, wave2, states[-1], times, cache))
        yard.extend(snapshot_errors(size, seed, yardstick, states[-1], times, cache))

    rt = report.translation_decision(settled)
    hosts = {
        path.parent.name: load(path)
        for group in ("yard", "ladder") for path in sorted((inputs / group).glob("*/job.json"))
    }
    hosts["analysis"] = load(output / "job.json")
    fidelity = load(STAGE / "fidelity_spread_a4.json")
    data = {
        "amendment_sha256": sha(STAGE / "AMENDMENT_A5.md"),
        "hosted_ladder_records": references, "hosts": hosts,
        "ladder": ladder, "R-T": rt, "R-ref": report.resolution_decision(ladder, base, rt["metric"]),
        "wave2_errors": base, "yardstick_errors": yard, "yardstick_ranges": report.yardstick_ranges(yard),
        "pre_hook": report.pre_hook_report(STAGE, fidelity),
    }
    dump(output / "reference_adequacy.json", data)
    (output / "STAGE0_A5_SECTION.md").write_text(report.render_report(data))
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="step", required=True)
    yard = commands.add_parser("yardstick")
    yard.add_argument("method", choices=METHODS)
    yard.add_argument("rtol", type=float, choices=TOLERANCES)
    ladder = commands.add_parser("ladder")
    ladder.add_argument("size", type=int)
    ladder.add_argument("seed", type=int)
    ladder.add_argument("level", type=int, choices=LEVELS)
    analysis = commands.add_parser("analysis")
    for command in (ladder, analysis):
        command.add_argument("inputs", type=Path)
    for command in (yard, ladder, analysis):
        command.add_argument("output", type=Path)

    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    if args.step == "yardstick":
        passed = run_yardstick(args.method, args.rtol, args.output)
    elif args.step == "ladder":
        if (args.size, args.seed) not in PAIRS:
            parser.error("unregistered grid and seed")
        passed = run_ladder(args.size, args.seed, args.level, args.inputs, args.output)
    else:
        passed = analyze(args.inputs, args.output)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
