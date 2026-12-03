"""Summarize the registered comparisons from the CPU study logs."""

import csv
import json
from collections import defaultdict

import numpy as np

from benchmarks.pc_mean_field_study import (
    descriptors,
    dump,
    group_states,
    read_log,
    sha,
)

MF, FFT = "mean_field", "fft_diffusion"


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


def pairs(rows, left, right, cost=False):
    for row in rows:
        a, b = row["solves"][left], row["solves"][right]
        for rhs in a:
            x, y = a[rhs]["iterations"], b[rhs]["iterations"]
            if not y or "status" in a[rhs] or "status" in b[rhs]:
                continue
            if cost:
                mv = row["matvec_seconds"]["median"]
                x *= row["apply_seconds"][left]["median"] + mv
                y *= row["apply_seconds"][right]["median"] + mv
            yield x / y


def comparison(rows, left=MF, right=FFT):
    ratios = list(pairs(rows, left, right))
    return {
        "pairs": len(ratios),
        "median_ratio": median(ratios),
        "no_more": sum(r <= 1 for r in ratios),
        "failed_left": sum(
            not s["physical_converged"] for r in rows for s in r["solves"][left].values()
        ),
        "failed_right": sum(
            not s["physical_converged"] for r in rows for s in r["solves"][right].values()
        ),
    }


def assess(rows, inventory, complete):
    homogeneous, visited = [], []
    for row in rows:
        (homogeneous if row["rtol"] is None else visited).append(row)
    defects = [r["relative_frobenius_defect"] for r in homogeneous]
    homo = [s for r in homogeneous for s in r["solves"][MF].values()]
    exact = {
        "cells": len(defects),
        "solves": len(homo),
        "max_defect": max(defects, default=None),
        "max_iterations": max((s["iterations"] for s in homo), default=None),
        "failed": sum(not s["physical_converged"] for s in homo),
        "supported": (
            max(defects) <= 1e-12
            and max(s["iterations"] for s in homo) <= 2
            and all(s["physical_converged"] for s in homo)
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
            mesh[(system, row["step"], row["N"])].extend(
                s["iterations"] for s in row["solves"][MF].values()
            )

    cells, systems = {}, defaultdict(list)
    for label, grouped in sorted(cell_groups.items()):
        cmp = comparison(grouped)
        ratio = cmp["median_ratio"]
        supported = ratio is not None and ratio <= 0.6
        costs = list(pairs(grouped, MF, FFT, cost=True))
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
        base = median(mesh.get((system, step, 64), []))
        current = median(counts)
        ratio = current / base if base else None
        mesh_rows[f"{system}/{step}/64-{n}"] = {
            "median_64": base,
            "median_finer": current,
            "relative_change": ratio - 1 if ratio else None,
            "within_25_percent": abs(ratio - 1) <= 0.25 if ratio else None,
        }

    negative = {}
    for system, group in high.items():
        negative[system] = {}
        for order in ("point_after_fft", "fft_after_point"):
            counts = {
                method: median(
                    [s["iterations"] for r in group for s in r["solves"][method].values()]
                )
                for method in (order, FFT)
            }
            negative[system][order] = {
                "median_iterations": counts,
                "more_than_fft": counts[order] > counts[FFT],
            }

    relevance = defaultdict(list)
    for row in inventory:
        relevance[f"{row['system']}/{row['basis']}/{row['rtol']:g}"].append(row["h_rho"])
    apply_ratios = [
        r["apply_seconds"][MF]["median"] / r["apply_seconds"][FFT]["median"] for r in rows
    ]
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
        "decision": {
            "systems_supporting_H2": h2,
            "design_note_gate": bool(
                exact["supported"] and mesh_pass and cost["supported"] and len(h2) >= 2
            )
            if complete
            else None,
        },
    }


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
                    "apply_median_seconds": row["apply_seconds"][method]["median"],
                    "apply_IQR_seconds": row["apply_seconds"][method]["iqr"],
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
    hypotheses = assess(rows, inventory, plan["status"] == "complete")
    timings = defaultdict(list)
    for row in rows:
        for method, t in row["apply_seconds"].items():
            timings[f"{row['system']}/{row['N']}/{row['basis']}/{method}"].append(t)
    apply_costs = {
        label: {
            "n": len(values),
            "median_seconds": median([t["median"] for t in values]),
            "median_iqr_seconds": median([t["iqr"] for t in values]),
        }
        for label, values in sorted(timings.items())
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
    dump(json_path, result)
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
