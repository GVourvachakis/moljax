"""Summarize the registered comparisons from the CPU study logs."""

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

MF, FFT = "mean_field", "fft_diffusion"
LAPTOP = "laptop CPU (AMD Ryzen 7 5800H)"
LAPTOP_VERSIONS = {
    "python": "3.12.3",
    "jax": "0.11.2",
    "jaxlib": "0.11.2",
    "numpy": "2.5.4",
    "scipy": "1.18.1",
}
APPLY_SAMPLES = 50
CAP, TOL = 400, 1e-8
FORCED = (0.1, 0.3, 1.0, 3.0, 10.0)
GEOMETRY = {
    "hopf": (5.0, 0.01, 0.02),
    "turing": (5.0, 0.01, 0.1),
    "schnakenberg": (1.0, 1.0, 40.0),
    "gray_scott": (2.5, 2e-5, 1e-5),
}


def classification(record):
    residual = record.get("physical_relative_residual")
    converged = record["converged"]
    if record.get("status") or residual is None or not math.isfinite(residual):
        return "defective"
    if (record.get("breakdown", False) and not converged) or (converged != (residual <= TOL)):
        return "defective"
    if converged:
        return "valid"
    return "censored" if record["iterations"] == CAP else "defective"


def counted(record, defective):
    return defective if classification(record) == "defective" else record["iterations"]


def count_median(records, defective):
    ordered = sorted(
        ((counted(s, defective), classification(s)) for s in records),
        key=lambda pair: (pair[0], pair[1] == "censored"),
    )
    if not ordered:
        return {"median": None, "censored": False, "n_censored": 0, "n_defective": 0}
    left = (len(ordered) - 1) // 2
    right = len(ordered) // 2
    value = (ordered[left][0] + ordered[right][0]) / 2
    return {
        "median": value,
        "stored_median": median([s["iterations"] for s in records]),
        "censored": value == CAP or "censored" in (ordered[left][1], ordered[right][1]),
        "n_censored": sum(kind == "censored" for _, kind in ordered),
        "n_defective": sum(kind == "defective" for _, kind in ordered),
    }


def h8a(record, delta, *, rhs_zero=False, fallbacks=0):
    if fallbacks or delta is None or not 0 <= float(delta) < 1:
        return "ineligible"
    delta = float(delta)
    flag = classification(record)
    if flag == "defective":
        return "defective"
    k = 0 if rhs_zero else 1 if delta == 0 else math.ceil(math.log(TOL) / math.log(delta))
    if flag == "censored":
        return "violation" if k + 1 <= CAP else "unassessable"
    return "passed" if record["iterations"] <= k + 1 else "violation"


def reaction_blocks(system, state):
    """Analytic NumPy Jacobians of the shipped pointwise reactions."""
    u, v = np.moveaxis(state, -1, 0)
    if system == "gray_scott":
        diagonal = v * v
        off = 2 * u * v
        entries = (-diagonal - 0.035, -off, diagonal, off - (0.035 + 0.065))
    else:
        coupling = 2 * u * v
        q = u * u
        if system == "schnakenberg":
            entries = tuple(1000 * a for a in (coupling - 1, q, -coupling, -q))
        else:
            b = {"hopf": 3.4, "turing": 1.8}[system]
            entries = (coupling - (b + 1), q, b - coupling, -q)
    return np.stack(entries, axis=-1).reshape(*state.shape[:-1], 2, 2)


def descriptors(blocks):
    flat = np.asarray(blocks).reshape(-1, 2, 2)
    mean = flat.mean(axis=0)
    fluct = flat - mean

    def symmetry(m):
        return (m + np.swapaxes(m, -1, -2)) / 2

    frob = np.linalg.norm(flat)
    return {
        "rho_mean": float(abs(np.linalg.eigvals(mean)).max()),
        "rho_fluct_max": float(abs(np.linalg.eigvals(fluct)).max()),
        "symmetric_mean_max": float(np.linalg.eigvalsh(symmetry(mean)).max()),
        "symmetric_local_max": float(np.linalg.eigvalsh(symmetry(flat)).max()),
        "relative_fluctuation": float(np.linalg.norm(fluct) / frob) if frob else 0.0,
    }


def norm2(a):
    return np.linalg.svd(a, compute_uv=False)[..., 0]


def spatial_terms(blocks, dx, diffusion, basis):
    n = blocks.shape[0]
    freq = (
        np.fft.fftfreq(n, d=dx) * 2 * np.pi
        if basis == "periodic"
        else np.pi * np.arange(n) / (n * dx)
    )
    lam = -4 * np.sin(freq * dx / 2) ** 2 / dx**2
    diff = (lam[:, None] + lam[None, :])[..., None, None] * np.diag(diffusion)
    mean = blocks.mean(axis=(0, 1))
    midrange = (blocks.min(axis=(0, 1)) + blocks.max(axis=(0, 1))) / 2
    centered = blocks - mean
    emax = float(norm2(centered).max())
    eig = np.linalg.eigvals(diff + mean)
    stable = np.all(eig.real <= (1e-12 * np.maximum(1, norm2(diff + mean)))[..., None])
    sigma = np.linalg.svd(diff + mean, compute_uv=False)[..., -1].min()
    with np.errstate(divide="ignore", invalid="ignore"):
        inverse_norm = float(np.divide(1.0, sigma))
    mode_mean = mean
    dct_distance = None
    if basis == "dct":
        j, k = np.arange(n)[:, None], np.arange(n)[None, :]
        q2 = (2 - (k == 0)) / n * np.cos(np.pi * (j + 0.5) * k / n) ** 2
        mode_mean = np.einsum("xyij,xk,yq->kqij", blocks, q2, q2, optimize=True)
        dct_distance = float(norm2(mode_mean - mean).max())
    return {
        "diffusion": diff,
        "mode_mean": mode_mean,
        "midrange": midrange,
        "e_max": emax,
        "e_rms": float(np.sqrt(np.mean(np.sum(centered**2, axis=(-2, -1))))),
        "e_tilde_max": float(norm2(blocks - midrange).max()),
        "local_norm_max": float(norm2(blocks).max()),
        "r_infinity": emax * inverse_norm if math.isfinite(inverse_norm) else math.inf,
        "mean_field_stable": bool(stable),
        "dct_mean_distance": dct_distance,
    }


def covariates(spatial, gh, basis):
    diff = spatial["diffusion"]
    bare = np.eye(2) - gh * diff

    def spectra(mean):
        singular = np.linalg.svd(bare - gh * mean, compute_uv=False)
        return float(singular[..., -1].min()), int(
            np.count_nonzero(singular[..., -1] < 1e-10 * np.maximum(1, singular[..., 0]))
        )

    smin, guard = spectra(spatial["mode_mean"])
    result = {
        k: spatial[k]
        for k in (
            "e_max",
            "e_rms",
            "e_tilde_max",
            "r_infinity",
            "mean_field_stable",
            "dct_mean_distance",
        )
    }
    result.update(
        sigma_min=smin,
        fallback_modes=guard,
        midrange_fallback_modes=None,
        delta_mf=None,
        delta_fft=None,
    )
    if basis == "periodic":
        result.update(
            midrange_fallback_modes=spectra(spatial["midrange"])[1],
            delta_mf=gh * spatial["e_max"] / smin if smin else math.inf,
            delta_fft=gh
            * spatial["local_norm_max"]
            / float(np.diagonal(bare, axis1=-2, axis2=-1).min()),
        )
    return result


def compare_canary(reference, actual):
    """Compare counts, not hardware timings. Fail closed on missing canaries."""
    if not reference or set(reference) != set(actual):
        return False
    near = other = 0
    for label, expected in reference.items():
        seen = actual[label]
        x, y = expected["iterations"], seen["iterations"]
        if classification(expected) != classification(seen):
            return False
        if expected["homogeneous"]:
            if x != y:
                return False
        else:
            other += 1
            near += abs(x - y) <= max(1, 0.02 * x)
    return near >= 0.95 * other


def host_gate(jobs):
    """Use matrix order, not completion order, to fix the reference."""
    if not jobs:
        return None
    order = sorted(jobs)
    reference = order[0]
    return {
        "reference": reference,
        "pool": [job for job in order if compare_canary(jobs[reference], jobs[job])],
        "separate": [job for job in order if not compare_canary(jobs[reference], jobs[job])],
    }


def read_log(path):
    if not path.exists():
        return []
    return [json.loads(row) for row in path.read_text().splitlines()]


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def median(values):
    return float(np.median(values)) if len(values) else None


def distribution(values):
    if not values:
        return {"n": 0}
    values = np.asarray(values)
    return {
        "n": len(values),
        "min": float(values.min()),
        "median": median(values),
        "max": float(values.max()),
        "at_least_one": int(np.count_nonzero(values >= 1)),
    }


def is_laptop_environment(env):
    return (
        env.get("host") == LAPTOP
        and "AMD Ryzen 7 5800H" in env.get("cpu_model", "")
        and env.get("backend") == "cpu"
        and env.get("x64") is True
        and all(env.get(k) == v for k, v in LAPTOP_VERSIONS.items())
    )


def timing_key(row, arm):
    return row["system"], row["N"], row["basis"], arm


def laptop_timing_index(payload):
    if payload is None:
        return {}
    if payload.get("stage") != "laptop_apply_cost" or not is_laptop_environment(
        payload.get("provenance", {})
    ):
        raise ValueError("H6 requires the separate laptop apply-cost stage")
    timings = {}
    for entry in payload["records"]:
        key = timing_key(entry, entry["method"])
        if key in timings:
            raise ValueError("Duplicate laptop timing configuration")
        for field in ("apply", "matvec"):
            stats = entry[field]
            if (
                stats["samples"] != APPLY_SAMPLES
                or not math.isfinite(stats["median"])
                or stats["median"] <= 0
                or not math.isfinite(stats["iqr"])
                or stats["iqr"] < 0
            ):
                raise ValueError("Invalid 50-sample laptop timing record")
        timings[key] = entry
    return timings


def pairs(rows, left, right, *, laptop_timings=None):
    for row in rows:
        a, b = row["solves"][left], row["solves"][right]
        for rhs in sorted(a.keys() & b.keys()):
            cls_x, cls_y = classification(a[rhs]), classification(b[rhs])
            if cls_x != "valid" or cls_y == "defective":
                yield math.inf
                continue
            x, y = a[rhs]["iterations"], b[rhs]["iterations"]
            if laptop_timings is not None:
                lx, ly = (laptop_timings[timing_key(row, label)] for label in (left, right))
                x *= lx["apply"]["median"] + lx["matvec"]["median"]
                y *= ly["apply"]["median"] + ly["matvec"]["median"]
            # Zero FFT work gives no defined advantage ratio, even at 0/0.
            # Retain this pair as non-supporting instead of dropping it.
            yield x / y if y else math.inf


def comparison(rows, left=MF, right=FFT):
    ratios = list(pairs(rows, left, right))
    return {
        "pairs": len(ratios),
        "median_ratio": median(ratios),
        "no_more": sum(r <= 1 for r in ratios),
        "n_censored": sum(
            classification(s) == "censored"
            for row in rows
            for arm in (left, right)
            for s in row["solves"][arm].values()
        ),
        "n_defective": sum(
            classification(s) == "defective"
            for row in rows
            for arm in (left, right)
            for s in row["solves"][arm].values()
        ),
        "failed_left": sum(
            not s["physical_converged"] for r in rows for s in r["solves"][left].values()
        ),
        "failed_right": sum(
            not s["physical_converged"] for r in rows for s in r["solves"][right].values()
        ),
    }


def assess(rows, inventory, complete, *, laptop_costs=None):
    timings = laptop_timing_index(laptop_costs)
    homogeneous, visited = [], []
    for row in rows:
        (homogeneous if row["rtol"] is None else visited).append(row)
    defects = [r["relative_frobenius_defect"] for r in homogeneous]
    homo = [s for r in homogeneous for s in r["solves"][MF].values()]
    exact = {
        "cells": len(defects),
        "solves": len(homo),
        "max_defect": max(defects, default=None),
        "max_iterations": max((counted(s, math.inf) for s in homo), default=None),
        "failed": sum(not s["physical_converged"] for s in homo),
        "supported": (
            max(defects) <= 1e-12
            and max(counted(s, math.inf) for s in homo) <= 2
            and all(classification(s) == "valid" for s in homo)
        )
        if complete and homo
        else None,
    }

    cell_groups = defaultdict(list)
    high = defaultdict(list)
    mesh = defaultdict(list)
    for row in visited:
        system = row["system"] + ("/dct" if row["basis"] == "dct" else "")
        if row["h_rho"] >= 1:
            cell_groups[f"{system}/{row['N']}/{row['step']}"].append(row)
        if row["h_rho"] >= 3:
            high[system].append(row)
        if row["step"] != "visited":
            mesh[(system, row["step"], row["N"])].extend(row["solves"][MF].values())

    cells, systems = {}, defaultdict(list)
    for label, grouped in sorted(cell_groups.items()):
        cmp = comparison(grouped)
        ratio = cmp["median_ratio"]
        supported = ratio is not None and ratio <= 0.6
        costs = (
            list(pairs(grouped, MF, FFT, laptop_timings=timings))
            if all(timing_key(v, arm) in timings for v in grouped for arm in (MF, FFT))
            else []
        )
        cells[label] = {
            **cmp,
            "median_threshold_met": supported,
            "median_estimated_time_ratio": median(costs),
        }
        systems[label.rsplit("/", 2)[0]].append(cells[label])

    benefit = {}
    for system, entries in systems.items():
        total, wins = [sum(e[k] for e in entries) for k in ("pairs", "no_more")]
        benefit[system] = {
            "no_more": wins,
            "pairs": total,
            "cells": len(entries),
            "median_threshold_cells": sum(e["median_threshold_met"] for e in entries),
            "supported": all(e["median_threshold_met"] for e in entries) and wins >= 0.9 * total
            if complete and total
            else None,
        }

    mesh_rows = {}
    for (system, step, n), counts in sorted(mesh.items()):
        if n == 64:
            continue
        baseline = count_median(mesh.get((system, step, 64), []), math.inf)
        fine = count_median(counts, math.inf)
        base, current = baseline["median"], fine["median"]
        ratio = current / base if base and math.isfinite(base) and math.isfinite(current) else None
        unusable = any(v["censored"] or v["n_defective"] for v in (baseline, fine))
        mesh_rows[f"{system}/{step}/64-{n}"] = {
            "median_64": base,
            "median_finer": current,
            "relative_change": ratio - 1 if ratio is not None else None,
            "within_25_percent": False
            if unusable
            else abs(ratio - 1) <= 0.25
            if ratio is not None
            else None,
            "baseline_counts": baseline,
            "finer_counts": fine,
        }

    negative = {}
    for system, group in high.items():
        negative[system] = {}
        for order in ("point_after_fft", "fft_after_point"):
            counts = {
                method: count_median(
                    [s for r in group for s in r["solves"][method].values()],
                    0 if method == order else math.inf,
                )
                for method in (order, FFT)
            }
            negative[system][order] = {
                "median_iterations": counts,
                "more_than_fft": not counts[FFT]["censored"]
                and counts[order]["median"] is not None
                and counts[FFT]["median"] is not None
                and counts[order]["median"] > counts[FFT]["median"],
            }

    relevance = defaultdict(list)
    for row in inventory:
        relevance[f"{row['system']}/{row['basis']}/{row['rtol']:g}"].append(row["h_rho"])
    configurations = {timing_key(row, MF) for row in rows}
    timed = [
        timings[key]["apply"]["median"] / timings[(*key[:3], FFT)]["apply"]["median"]
        for key in sorted(configurations)
        if key in timings and (*key[:3], FFT) in timings
    ]
    apply_ratios = timed if len(timed) == len(configurations) else []
    better_time = {
        label: c["median_estimated_time_ratio"]
        for label, c in cells.items()
        if benefit[label.rsplit("/", 2)[0]]["supported"]
    }
    cost = {
        "cells": len(apply_ratios),
        "median_apply_ratio": median(apply_ratios),
        "median_estimated_time_ratios_on_H2_systems": better_time,
        "supported": median(apply_ratios) <= 1.5
        and all(v is not None and v <= 1 for v in better_time.values())
        if apply_ratios and complete
        else None,
    }
    g = {}
    for row in rows:
        if "fov" in row:
            cmp = comparison([row])
            g[row["id"] + "/" + row["step"]] = {
                "comparison": cmp,
                "median_at_least_halved": cmp["median_ratio"] is not None
                and cmp["median_ratio"] <= 0.5,
                **row["fov"],
            }
    mesh_pass = (
        all(r["within_25_percent"] for r in mesh_rows.values()) if complete and mesh_rows else None
    )
    h2 = [system for system, entry in benefit.items() if "/" not in system and entry["supported"]]
    return {
        "H1": exact,
        "H2": {"by_cell": cells, "by_system": benefit},
        "H3": {"comparisons": mesh_rows, "supported": mesh_pass},
        "H4": {
            "by_system": negative,
            "supported": all(r["more_than_fft"] for s in negative.values() for r in s.values())
            if complete and negative
            else None,
        },
        "H5": {k: distribution(v) for k, v in sorted(relevance.items())},
        "H6": cost,
        "H7": g,
        "H8a": assess_h8a(rows),
        "H8b": assess_h8b(visited),
        "decision": {
            "systems_supporting_H2": h2,
            "design_note_gate": bool(
                exact["supported"] and mesh_pass and cost["supported"] and len(h2) >= 2
            )
            if complete
            else None,
        },
    }


def assess_h8a(rows):
    return {
        row["id"] + "/" + row["step"] + "/" + label: h8a(
            record,
            row.get("covariates", {}).get("delta_mf"),
            rhs_zero=record.get("rhs_zero", False),
            fallbacks=row.get("fallback_modes", {}).get(MF, 0),
        )
        for row in rows
        if row["basis"] == "periodic"
        for label, record in row["solves"][MF].items()
    }


def saturation(mf3, mf10, fft3, fft10):
    counts = {
        "mf_3": count_median(mf3, 0),
        "mf_10": count_median(mf10, math.inf),
        "fft_3": count_median(fft3, math.inf),
        "fft_10": count_median(fft10, 0),
    }
    a, b, c, d = (item["median"] for item in counts.values())
    if any(v is None for v in (a, b, c, d)):
        supported = None
    elif any(counts[x]["censored"] for x in ("mf_3", "mf_10", "fft_3")):
        supported = False
    else:
        supported = b <= 1.25 * a and d >= 1.25 * c
    return {"counts": counts, "supported": supported}


def assess_h8b(rows):
    groups = defaultdict(list)
    for row in rows:
        cov = row.get("covariates", {})
        if (
            row["basis"] == "periodic"
            and cov.get("mean_field_stable")
            and float(cov["r_infinity"]) < 1
        ):
            groups[f"{row['system']}/{row['N']}"].append(row)
    result = {}
    for key, group in groups.items():
        n = len({v["id"] for v in group})
        pairs = [
            [s for v in group if v["step"] == step for s in v["solves"][arm].values()]
            for arm in (MF, FFT)
            for step in ("3.0", "10.0")
        ]
        result[key] = {"states": n} | (saturation(*pairs) if n >= 5 else {"supported": None})
    return result


def record_tables(rows):
    for i, row in enumerate(rows):
        for method, solves in row["solves"].items():
            for rhs, stats in solves.items():
                yield {
                    "record": i,
                    "id": row["id"],
                    "system": row["system"],
                    "N": row["N"],
                    "basis": row["basis"],
                    "driver": row["method"],
                    "rtol": row["rtol"],
                    "step": row["step"],
                    "h_rho": row["h_rho"],
                    "rhs": rhs,
                    "preconditioner": method,
                    **stats,
                }


def figures(rows, hypotheses, out):
    if not rows:
        return []
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["svg.hashsalt"] = "pc-mean-field"
    files = []
    for system in sorted({r["system"] for r in rows}):
        groups = defaultdict(list)
        for row in rows:
            if row["rtol"] is not None and row["system"] == system and row["step"] != "visited":
                for method, solves in row["solves"].items():
                    groups[(method, row["h_rho"])].extend(s["iterations"] for s in solves.values())
        fig, ax = plt.subplots(layout="constrained")
        for method in sorted({k[0] for k in groups}):
            x = sorted(h for key, h in groups if key == method)
            ax.semilogx(x, [median(groups[(method, h)]) for h in x], ".-", label=method)
        ax.set(
            xlabel="h · ρ(mean reaction Jacobian)", ylabel="Median GMRES iterations", title=system
        )
        ax.legend()
        path = out / f"iterations_{system}.svg"
        fig.savefig(path, metadata={"Date": None})
        files.append(path)
        plt.close(fig)
    if hypotheses["H7"]:
        fig, axs = plt.subplots(
            len(hypotheses["H7"]),
            1,
            squeeze=False,
            figsize=(6, 3 * len(hypotheses["H7"])),
            layout="constrained",
        )
        for ax, (label, row) in zip(axs[:, 0], hypotheses["H7"].items(), strict=True):
            for method in (FFT, MF):
                boundary = np.asarray(row[method]["boundary"])
                boundary = np.vstack((boundary, boundary[0]))
                ax.plot(*boundary.T, label=method)
            ax.plot(0, 0, "kx")
            ax.set_title(label)
            ax.set_aspect("equal", adjustable="datalim")
            ax.legend()
        path = out / "fields_of_values.svg"
        fig.savefig(path, metadata={"Date": None})
        files.append(path)
        plt.close(fig)
    return files


def render(result):
    h = result["hypotheses"]
    text = [
        "# Mean-field preconditioner on visited states",
        "",
        "CPU only, laptop CPU (AMD Ryzen 7 5800H), float64. GMRES iteration counts are primary.",
        "",
        f"Measurement status: **{result['plan']['status']}**.",
        "",
        "Source: `pc_mean_field_study.json`, `/plan/status` and `/plan/environment`.",
        "",
        "The cost model averages the durations of a low- and high-step pilot "
        "for each priced grid and multiplies by its registered step-cell count. "
        "Unpriced grids and FoV work contribute nothing to this subtotal.",
        "",
        "Initial projected subtotal in hours (original scope, after dropping "
        "Gray–Scott N=128, after additionally dropping the tight tolerance, as applicable): "
        + ", ".join(
            f"{sec / 3600:.3g}" for sec in result["plan"]["initial_gate"]["predicted_seconds"]
        )
        + ".",
        "",
        "Source: `pc_mean_field_study.json`, `/plan/initial_gate`, `/plan/pricing` "
        "and `/plan/drops`.",
        "",
        "## Run accounting",
        "",
        "| System | N | Basis | Driver | rtol | States | Min visited hρ | Max visited hρ | Status |",
        "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]

    def value(x):
        return "—" if x is None else f"{x:.5g}"

    for run in result["state_inventory"]:
        text.append(
            f"| {run['system']} | {run['N']} | {run['basis']} | {run['method']} | {run['rtol']:g} "
            f"| {run['states']} | {value(run.get('min'))} | {value(run.get('max'))} | {run['status']} |"
        )
    text.extend(
        [
            "",
            "Source: `pc_mean_field_study.json`, `/state_inventory`.",
            "",
            "## Pre-registered hypotheses",
            "",
            "| Hypothesis | Result | JSON path |",
            "| --- | --- | --- |",
        ]
    )
    for key in ("H1", "H2", "H3", "H4", "H5", "H6", "H7"):
        verdict = h[key].get("supported")
        label = (
            "supported"
            if verdict is True
            else "not supported"
            if verdict is False
            else "not assessable"
        )
        if key == "H2" and h[key]["by_system"]:
            label = ", ".join(
                f"{system} ({d['median_threshold_cells']}/{d['cells']} medians, "
                f"{d['no_more']}/{d['pairs']} no more iterations)"
                for system, d in h[key]["by_system"].items()
            )
        if key == "H5":
            label = "descriptive, see state inventory"
        if key == "H7":
            label = f"{len(h[key])} sampled comparisons" if h[key] else "not measured"
        text.append(f"| {key} | {label} | `/hypotheses/{key}` |")
    text.extend(
        [
            "",
            "Source: `pc_mean_field_study.json`, `/hypotheses`.",
            "",
            f"H1 measured {h['H1']['solves']} solves across {h['H1']['cells']} homogeneous "
            f"step cells. Largest relative defect {value(h['H1']['max_defect'])}, largest "
            f"iteration count {value(h['H1']['max_iterations'])}.",
            "",
            "Source: `pc_mean_field_study.json`, `/hypotheses/H1`.",
            "",
        ]
    )
    if h["H2"]["by_cell"]:
        text.extend(
            [
                "### Paired GMRES counts on visited states",
                "",
                "| Cell (system/grid/hρ) | Median MF/FFT | MF no more | Paired | MF failures | FFT failures |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for label, row in h["H2"]["by_cell"].items():
            text.append(
                f"| {label} | {value(row['median_ratio'])} | {row['no_more']} "
                f"| {row['pairs']} | {row['failed_left']} | {row['failed_right']} |"
            )
        text.extend(["", "Source: `pc_mean_field_study.json`, `/hypotheses/H2/by_cell`.", ""])
    if result["apply_costs"]:
        text.extend(
            [
                "### Apply costs",
                "",
                "| System and grid | Apply | Cells | Median seconds | Median IQR (seconds) |",
                "| --- | --- | ---: | ---: | ---: |",
            ]
        )
        for key, row in result["apply_costs"].items():
            case, method = key.rsplit("/", 1)
            text.append(
                f"| {case} | {method} | {row['n']} | {value(row['median_seconds'])} "
                f"| {value(row['median_iqr_seconds'])} |"
            )
        text.extend(["", "Source: `pc_mean_field_study.json`, `/apply_costs`.", ""])
    if h["H7"]:
        text.extend(
            [
                "### Sampled field-of-values geometry",
                "",
                "| State and hρ | MF/FFT iterations | FFT origin separation | MF origin separation | Both resolved? |",
                "| --- | ---: | ---: | ---: | --- |",
            ]
        )
        for name, row in h["H7"].items():
            resolved = all(
                row[method]["supports_converged"] and row[method]["supports_corroborated"]
                for method in (FFT, MF)
            )
            text.append(
                f"| {name} | {value(row['comparison']['median_ratio'])} "
                f"| {value(row[FFT]['sampled_origin_separation'])} "
                f"| {value(row[MF]['sampled_origin_separation'])} | {resolved} |"
            )
        text.extend(["", "Source: `pc_mean_field_study.json`, `/hypotheses/H7`.", ""])
    text.extend(
        [
            "A capped solve is retained with its measured residual and convergence flag. "
            "A zero-iteration FFT denominator does not define a ratio. The FoV separation is "
            "sampled, with support convergence and corroboration reported rather than inferred.",
            "",
            "The visited step is the step that led to the saved state. BDF2 replays use "
            "the preceding state and preserve the original step ratio at forced step sizes. "
            "Its startup step uses CN. Homogeneous BDF2 uses equal steps.",
            "",
            "The mean-field mode blocks are solved in batch during setup. Apply timings "
            "exclude that setup and use the stored block inverses.",
            "",
            "A study that cannot fit the cost cap does not support a scientific verdict.",
            "",
        ]
    )
    return "\n".join(text)


def summarize(work, results):
    from benchmarks.pc_mean_field_study import group_states

    plan = json.loads((work / "plan.json").read_text())
    rows = read_log(work / "measurements.jsonl")
    inventory = []
    for p, samples in group_states(work):
        for row in samples:
            if row["rtol"] is not None:
                d = descriptors(p.blocks(row["state"]))
                inventory.append(
                    {k: row[k] for k in ("id", "system", "N", "basis", "method", "rtol")}
                    | {"h_rho": row["h"] * d["rho_mean"], **d}
                )
    provenance = []
    for run in plan["state_groups"]:
        matching = [r["h_rho"] for r in inventory if r["id"].rsplit("_", 1)[0] == run["id"]]
        provenance.append(run | distribution(matching))
    canary_path = work / "canary_counts.json"
    gate = (
        host_gate({int(k): v for k, v in json.loads(canary_path.read_text()).items()})
        if canary_path.exists()
        else None
    )
    accepted_jobs = set(gate["pool"]) if gate else set()
    pooled = []
    separated = defaultdict(list)
    for row in rows:
        meta = row.get("provenance", {})
        job = meta.get("matrix_index")
        if job in accepted_jobs:
            pooled.append(row)
        else:
            separated[(str(job), meta.get("cpu_model", "unrecorded"))].append(row)
    complete = plan["status"] == "complete" and len(pooled) == len(rows) and bool(gate)
    timing_path = work / "laptop_apply_cost.json"
    timing_data = json.loads(timing_path.read_text()) if timing_path.exists() else None
    hypotheses = assess(pooled, inventory, complete, laptop_costs=timing_data)
    unflagged = assess(
        [r for r in pooled if not r.get("fallback_modes", {}).get(MF)],
        inventory,
        complete,
        laptop_costs=timing_data,
    )
    hypotheses["H1"]["without_fallback"] = unflagged["H1"]
    hypotheses["H2"]["without_fallback"] = unflagged["H2"]
    hypotheses["G_host"] = gate
    hypotheses["not_pooled"] = [
        {
            "matrix_index": job,
            "cpu_model": model,
            "records": len(group),
            "analysis": assess(group, inventory, False),
        }
        for (job, model), group in sorted(separated.items())
    ]
    apply_costs = {
        "/".join(str(v) for v in key): {
            "n": timing["apply"]["samples"],
            "median_seconds": timing["apply"]["median"],
            "median_iqr_seconds": timing["apply"]["iqr"],
        }
        for key, timing in laptop_timing_index(timing_data).items()
    }
    result = {
        "plan": plan,
        "state_inventory": provenance,
        "visited_states": inventory,
        "records": rows,
        "apply_costs": apply_costs,
        "hypotheses": hypotheses,
    }
    json_path = results / "pc_mean_field_study.json"
    summary = results / "PC_MF_SUMMARY.md"
    out = results / "pc_mean_field"
    out.mkdir(exist_ok=True)
    json_path.write_text(json.dumps(json_safe(result), indent=2, allow_nan=False) + "\n")
    summary.write_text(render(result))

    def write_csv(name, entries):
        path = out / name
        entries = list(entries)
        keys = list(dict.fromkeys(k for row in entries for k in row)) or ["id"]
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=keys)
            writer.writeheader()
            writer.writerows(entries)
        return path

    tables = [
        write_csv("solves.csv", record_tables(rows)),
        write_csv("states.csv", inventory),
        write_csv(
            "apply_costs.csv",
            ({"case_and_apply": label, **entry} for label, entry in apply_costs.items()),
        ),
    ]
    paths = [json_path, summary, *tables, *figures(rows, hypotheses, out)]
    (out / "SHA256SUMS").write_text("".join(f"{sha(p)}  {p.relative_to(results)}\n" for p in paths))
    print(plan["status"], len(inventory), "visited states,", len(rows), "step records", flush=True)


def json_safe(value):
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return "Infinity" if value > 0 else "-Infinity" if value < 0 else None
    return value


def archive_rows(root):
    """Read verified records only. Do not follow analysis or pilot JSON files."""
    rows = {}
    paths = sorted([*root.glob("*.json"), *root.glob("pc-state-*/*.json")])
    for path in paths:
        if not re.fullmatch(
            r"(hopf|turing|schnakenberg|gray_scott)_\d+_(periodic|dct)_"
            r"(cn|bdf2|homogeneous)_(0\.0001|1e-06|0|None)\.json",
            path.name,
        ):
            continue
        row = json.loads(path.read_text())
        if not isinstance(row, dict) or not {"id", "system", "states"} <= row.keys():
            continue
        tag = row["id"]
        if tag in rows:
            raise ValueError(f"duplicate archive record {tag}")
        archive = None
        if row["states"]:
            archive = path.parent / row["file"]
            if archive.parent != path.parent or sha(archive) != row["sha256"]:
                raise ValueError(f"archive identity or hash mismatch for {tag}")
        rows[tag] = (row, archive)
    return rows


def write_rows(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(k for row in rows for k in row)) or ["id"]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def triage(root, out):
    out.mkdir(parents=True, exist_ok=True)
    state_rows, cells = [], []
    for meta, path in archive_rows(root).values():
        if path is None:
            continue
        basis, n, system = (meta[k] for k in ("basis", "N", "system"))
        length, du, dv = GEOMETRY[system]
        with np.load(path, allow_pickle=False) as archive:
            arrays = {k: archive[k] for k in ("indices", "states", "times", "h", "h_prev")}
        for i, index in enumerate(arrays["indices"]):
            s = arrays["states"][i]
            h = float(arrays["h"][i])
            h_prev = float(arrays["h_prev"][i])
            blocks = reaction_blocks(system, s)
            desc = descriptors(blocks)
            spatial = spatial_terms(blocks, length / n, (du, dv), basis)
            rho = desc["rho_mean"]
            homogeneous = meta["method"] == "homogeneous"
            common = {k: meta[k] for k in ("id", "N", "system", "basis", "method", "rtol")}
            common |= {
                "archive_sha256": meta["sha256"],
                "snapshot_index": int(index),
                "t": float(arrays["times"][i]),
            }
            eligible = (
                not homogeneous
                and basis == "periodic"
                and spatial["mean_field_stable"]
                and spatial["r_infinity"] < 1
            )
            if not homogeneous:
                state_rows.append(
                    common
                    | desc
                    | {"visited_h_rho": h * rho, "accepted_h": h, "H8b_eligible": eligible}
                )
            methods = ("cn", "bdf2") if homogeneous else (meta["method"],)
            for method in methods:
                ratio = h / h_prev if h_prev else 1.0
                gamma = (
                    (1 + ratio) / (1 + 2 * ratio)
                    if method == "bdf2" and (index > 1 or homogeneous)
                    else 0.5
                )
                steps = [] if homogeneous else [("visited", h, h * rho)]
                if rho > 0:
                    steps += [(str(q), q / rho, q) for q in FORCED]
                for label, budget_h, scale in steps:
                    cells.append(
                        common
                        | desc
                        | {
                            "method": method,
                            "step": label,
                            "h": budget_h,
                            "h_rho": scale,
                            "gamma": gamma,
                            "H8b_eligible": eligible,
                        }
                        | covariates(spatial, gamma * budget_h, basis)
                    )
    by_group = defaultdict(list)
    eligible = Counter()
    for r in state_rows:
        key = tuple(r[k] for k in ("system", "basis", "N", "method", "rtol"))
        by_group[key].append(r["visited_h_rho"])
        if r["basis"] == "periodic":
            eligible[(r["system"], r["N"])] += int(r["H8b_eligible"])
    h5 = []
    for group, values in sorted(by_group.items()):
        h5.append(
            dict(zip(("system", "basis", "N", "method", "rtol"), group, strict=True))
            | {
                "states": len(values),
                "min": min(values),
                "median": median(values),
                "max": max(values),
            }
            | {f"ge_{k}": sum(q >= k for q in values) for k in (1, 3, 10)}
        )
    ranges = {}
    for k in (
        "e_max",
        "e_rms",
        "e_tilde_max",
        "delta_mf",
        "delta_fft",
        "r_infinity",
        "sigma_min",
        "dct_mean_distance",
    ):
        values = [r[k] for r in cells if r[k] is not None]
        finite = [x for x in values if math.isfinite(x)]
        ranges[k] = {
            "min_finite": min(finite, default=None),
            "max_finite": max(finite, default=None),
            "infinite": len(values) - len(finite),
        }
    data = {
        "visited_states": len(state_rows),
        "covariate_rows": len(cells),
        "H5": h5,
        "rho_zero_states": sum(r["rho_mean"] == 0 for r in state_rows),
        "ranges": ranges,
        "H8b_eligible": [
            {"system": s, "N": n, "states": v} for (s, n), v in sorted(eligible.items())
        ],
        "fallback_counts": {
            k: {
                "modes": sum(r[k] or 0 for r in cells),
                "flagged_cells": sum(bool(r[k]) for r in cells),
            }
            for k in ("fallback_modes", "midrange_fallback_modes")
        },
    }
    write_rows(out / "h5.csv", h5)
    write_rows(out / "state_covariates.csv", json_safe(cells))
    (out / "triage_summary.json").write_text(
        json.dumps(json_safe(data), allow_nan=False, indent=2) + "\n"
    )
    (out / "SHA256SUMS").write_text(
        "".join(
            f"{sha(out / name)}  {name}\n"
            for name in ("h5.csv", "state_covariates.csv", "triage_summary.json")
        )
    )


def compare_archives(laptop, runner, out):
    out.mkdir(parents=True, exist_ok=True)
    newer = archive_rows(runner)
    comparisons, snapshots = [], []
    for tag, (meta, lhs) in sorted(archive_rows(laptop).items()):
        if lhs is None:
            continue
        remote, rhs = newer.get(tag, ({}, None))
        row = {
            "id": tag,
            "laptop_accepted": meta["accepted"],
            "laptop_rejected": meta["rejected"],
            "runner_accepted": remote.get("accepted"),
            "runner_rejected": remote.get("rejected"),
            "runner_status": remote.get("outcome", "missing"),
            "index_matches": 0,
        }
        if rhs is not None:
            with np.load(lhs, allow_pickle=False) as a, np.load(rhs, allow_pickle=False) as b:
                ia, ib = a["indices"], b["indices"]
                shared, pa, pb = np.intersect1d(ia, ib, return_indices=True)
                row |= {
                    "laptop_final_t": float(a["times"][-1]),
                    "runner_final_t": float(b["times"][-1]),
                    "index_matches": len(shared),
                }
                sides = []
                for archive, indices in ((a, ia), (b, ib)):
                    sides.append([])
                    for index, state, h in zip(
                        indices, archive["states"], archive["h"], strict=True
                    ):
                        blocks = reaction_blocks(meta["system"], state)
                        sides[-1].append(
                            (
                                state,
                                {
                                    "accepted_index": int(index),
                                    "h": float(h),
                                    "rho_mean": descriptors(blocks)["rho_mean"],
                                    "e_max": float(norm2(blocks - blocks.mean(axis=(0, 1))).max()),
                                },
                            )
                        )
                groups = {"matched_accepted_indices": zip(pa, pb, strict=True)}
                if len(ia) == len(ib):
                    groups["snapshot_ordinals"] = ((i, i) for i in range(len(ia)))
                for alignment, positions in groups.items():
                    group = []
                    for i, j in positions:
                        left, l_fields = sides[0][i]
                        right, r_fields = sides[1][j]
                        group.append(
                            {"id": tag, "alignment": alignment}
                            | {f"laptop_{k}": v for k, v in l_fields.items()}
                            | {f"runner_{k}": v for k, v in r_fields.items()}
                            | {
                                "rel_state": float(
                                    np.max(abs(left - right))
                                    / max(np.finfo(float).tiny, np.max(abs(left)))
                                )
                            }
                        )
                    if group:
                        row[f"max_rel_state_at_{alignment}"] = max(v["rel_state"] for v in group)
                        for metric in ("h", "rho_mean", "e_max"):
                            row[f"max_abs_{metric}_at_{alignment}"] = max(
                                abs(v[f"laptop_{metric}"] - v[f"runner_{metric}"]) for v in group
                            )
                    snapshots.extend(group)
        comparisons.append(row)
    write_rows(out / "cross_host.csv", comparisons)
    write_rows(out / "snapshot_comparison.csv", snapshots)


def main():
    parser = argparse.ArgumentParser(description="NumPy-only PC-M1 archive triage and comparison")
    parser.add_argument("stage", choices=("triage", "compare"))
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--runner", type=Path)
    args = parser.parse_args()
    if args.stage == "triage":
        triage(args.input, args.output)
    else:
        if args.runner is None:
            parser.error("--runner is required for compare")
        compare_archives(args.input, args.runner, args.output)


if __name__ == "__main__":
    main()
