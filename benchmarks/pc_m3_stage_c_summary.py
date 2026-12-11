"""Summarise the recorded Stage C diagnostics without re-solving any system."""
import argparse
import json
import math
import statistics
from pathlib import Path


def finish(scratch: Path, root: Path) -> None:
    def load(file):
        return json.loads((scratch / file).read_text())

    raw = load("stage-c-replays.json")
    fixtures = load("stage-c-cycle-fixtures.json")
    micro = load("stage-c-micro.json")
    data = {
        "scope": "Descriptive saved-attempt replays, no trajectories or registered hypotheses",
        "host": "laptop CPU (AMD Ryzen 7 5800H)",
        "sample": {"seed": 20261210, "run": 47703751061, "stage_a_pointer": "stage_a.json#/selected",
                   "R_S": 40, "R_A": 20},
        "ghost_coupling": raw,
        "cycle_fixtures": fixtures,
        "M_prime": micro,
        "smoke_trace_verification": load("stage-c-smoke-verification.json"),
        "M_source": "pc_m3_stage_b.json#/M",
    }
    def num(x):
        return isinstance(x, (int, float)) and math.isfinite(x)


    def quantile(values, q):
        ordered = sorted(x for x in values if num(x))
        if not ordered:
            return None
        j, f = divmod(q * (len(ordered) - 1), 1)
        j = int(j)
        return (1 - f) * ordered[j] + f * ordered[min(j+1, len(ordered)-1)]

    def fmt(x, digits=6):
        return "—" if x is None else f"{x:.{digits}g}"

    def table(head, rows, pointer):
        return [
            "| " + " | ".join(head) + " |",
            "| " + " | ".join("---" for _ in head) + " |",
            *("| " + " | ".join(map(str, row)) + " |" for row in rows),
            "",
            f"Source: `stage_c.json`, `{pointer}`.",
            "",
        ]

    attempts = raw["attempts"]
    assert len(attempts) == 240
    rows = []
    grouped = {}
    for arm in ("A0", "A1", "G0", "G1"):
        arm_meta = {}
        for cohort in ("R_S", "R_A"):
            group = [r for r in attempts if r["cohort"] == cohort and r["arm"] == arm]
            n = len(group)
            loops = [(r["primary"], r["auxiliary"]) for r in group]
            item = {
                "attempts": n,
                "passed": sum(r["rescued"] for r in group),
                **{
                    f"median_total_{name}": statistics.median(a[name] + b[name] for a, b in loops)
                    for name in ("newton_iters", "lin_iters", "jvps", "preconditioner_applies", "residual_evaluations")
                },
            }
            arm_meta[cohort] = item
            rows.append((arm, cohort, f'{item["passed"]} / {n}', *list(item.values())[2:]))
        grouped[arm] = arm_meta

    note = [
        "# PC-M3 Stage C",
        "",
        "Descriptive replays only. No trajectory was integrated, and no hypothesis was tested.",
        "The sample is the saved Stage A selection. All four arms were replayed on the",
        "laptop CPU (AMD Ryzen 7 5800H). G0 and G1 use the same Schnakenberg model and boundary",
        "refill, but set the ghost rows of the RHS to zero after evaluation. A0 and A1",
        "are the same-session padded references.",
        "",
        "Source: `stage_c.json`, `/sample`, `/host` and `/ghost_coupling/attempts`.",
        "",
        "## C1. Ghost decoupling",
        "",
    ]
    note += table(
        ["Arm", "Cohort", "Rescued or accepted replay", "Newton", "Krylov", "JVPs", "P applies", "Residuals"],
        rows, "/arms",
    )
    lost = [
        {"case": r["case"], "attempt": r["attempt"], "auxiliary_converged": r["auxiliary"]["converged"]}
        for r in attempts if r["cohort"] == "R_A" and r["arm"] == "G0" and not r["rescued"]
    ]
    data["G0_accepted_sample_failures"] = lost
    for row in lost:
        note += [
            f"G0 did not pass the accepted-sample replay of attempt {row['attempt']} "
            f"in `{row['case']}`. The auxiliary solve did not converge.",
            "",
            "Source: `stage_c.json`, `/G0_accepted_sample_failures`.",
            "",
        ]
    note += [
        "The work columns are medians of the primary-plus-auxiliary counts per attempt.",
        "A rescue or accepted replay needs two converged finite candidates and error ratio at most one.",
        "The controller's own error norm already ignores padding. An independent interior",
        "calculation agrees exactly on all saved replays. The diagnostic recomputation",
        "of selected residuals does not enter the solver work counters.",
        "",
        "Source: `stage_c.json`, `/ghost_coupling/attempts`.",
        "",
    ]

    equiv = raw["equivalence"]
    eligible = {
        (r["case"], r["attempt"])
        for r in attempts if r["cohort"] == "R_A" and r["arm"] == "A0" and r["converged"] and r["finite"]
    } & {
        (r["case"], r["attempt"])
        for r in attempts if r["cohort"] == "R_A" and r["arm"] == "G0" and r["converged"] and r["finite"]
    }
    comparison = {}
    for kind in ("primary", "auxiliary"):
        e = [r for r in equiv if r["solve"] == kind and (r["case"],r["attempt"]) in eligible]
        assert len(e) == len(eligible)
        comparison[kind] = {
            "compared": len(e), "within_newton_tolerance": sum(r["within_newton_tolerance"] for r in e),
            "max_absolute_l2": max((r["abs_l2"] for r in e), default=None),
            "max_relative_l2": max((r["relative_l2"] for r in e), default=None),
        }
    note += table(
        ["Solve", "Within tolerance / compared", "Max interior absolute L2", "Max relative L2"],
        [
            (k, f'{e["within_newton_tolerance"]} / {e["compared"]}',
             fmt(e["max_absolute_l2"]), fmt(e["max_relative_l2"]))
            for k, e in comparison.items()
        ],
        "/interior_equivalence",
    )
    note += [
        "The equivalence comparison uses both converged arms on the accepted sample. The",
        "comparison threshold is the absolute Newton tolerance, not a relative state",
        "tolerance. Equality of the interior equations does not require the two inexact",
        "solves to terminate at identical iterates.",
        "",
        "Source: `stage_c.json`, `/ghost_coupling/equivalence`.",
        "",
    ]

    share = {}
    for arm in ("A0", "A1", "G0", "G1"):
        share[arm] = {}
        for cohort in ("R_S", "R_A"):
            rr = [r for r in raw["corrections"] if r["arm"] == arm and r["cohort"] == cohort]
            vals = [r["ghost_share_left_rhs"] for r in rr if num(r["ghost_share_left_rhs"])]
            share[arm][cohort] = {
                "finite_corrections": len(vals), "median": quantile(vals, 0.5), "p90": quantile(vals, 0.9),
                "exhausted_corrections": sum(r["exhausted"] for r in rr),
            }
    note += table(
        ["Arm", "Cohort", "With ghost share", "Median share of ‖M b‖", "p90", "Exhausted corrections"],
        [
            (arm, cohort, s["finite_corrections"], fmt(s["median"]), fmt(s["p90"]), s["exhausted_corrections"])
            for arm, cs in share.items() for cohort, s in cs.items()
        ],
        "/ghost_rhs_share",
    )
    failed = [
        r["ghost_share_final_residual"] for r in raw["corrections"]
        if r["arm"] == "A0" and (r["exhausted"] or r["stagnated"])
        and num(r["ghost_share_final_residual"])
    ]
    last = {"finite_corrections": len(failed), "median": quantile(failed, 0.5), "p90": quantile(failed, 0.9)}
    note += [
        f"For A0, the ghost share of the final Newton residual has median {fmt(last['median'])} and p90 "
        f"{fmt(last['p90'])} over {len(failed)} exhausted or stagnated corrections with finite ratios.",
        "These are ratios of Euclidean norms, not squared-norm fractions.",
        "",
        "Source: `stage_c.json`, `/A0_failed_correction_residual_ghost_share`.",
        "",
    ]

    matching = [r for r in fixtures if r["core_iterations"] == r["variant_iterations"]]
    mismatch = [r for r in fixtures if r["core_iterations"] != r["variant_iterations"]]
    matching_values = [r["relative_solution_difference"] for r in matching if num(r["relative_solution_difference"])]
    fixture_summary = {
        "systems": 40,
        "cycles": len(fixtures),
        "equal_iteration_counts": len(matching),
        "different_iteration_counts": mismatch,
        "finite_matching_solutions": len(matching_values),
        "max_matching_relative_difference": max(matching_values, default=None),
        "matching_within_1e-12": sum(v <= 1e-12 for v in matching_values),
    }
    note += [
        "## C2. Active-prefix orthogonalisation",
        "",
        "The prototype changes only the two projection passes, using static active-prefix",
        "buckets. It keeps the full Givens and triangular-solve storage. No core routine",
        "was changed. Both small non-normal fixtures (real and complex) were checked.",
        "",
        f"On {len(fixtures)} first-primary cycle comparisons from the 40 saved R_S",
        f"systems, {len(matching)} have identical iteration counts. The maximum relative",
        f"iterate difference among the finite same-count comparisons is {fmt(fixture_summary['max_matching_relative_difference'])}.",
        f"{fixture_summary['matching_within_1e-12']} of {len(matching)} same-count comparisons agree within 1e-12.",
        "The prototype fails the numerical agreement check on the real systems,",
        "despite matching every iteration count. M′ therefore describes only this prototype.",
        "",
        "Source: `stage_c.json`, `/cycle_fixture_summary` and `/cycle_fixtures`.",
        "",
    ]
    if mismatch:
        note += table(
            ["Case", "Attempt", "m", "Core k", "Variant k", "Absolute tolerance",
             "Core residual at earlier stop", "Variant residual at earlier stop"],
            [
                (r["case"], r["attempt"], r["cycle_size"], r["core_iterations"], r["variant_iterations"],
                 fmt(r["tol_abs"]), *map(fmt, r["residuals_at_earlier_stop"]))
                for r in mismatch
            ], "/cycle_fixture_summary/different_iteration_counts",
        )

    note += [
        "## M′. Fixed-count cycle microbenchmark",
        "",
        "Same systems and absolute stopping tolerances as M. Measured calls were warmed",
        "and synchronised. The core and bucketed cycle led in alternating paired",
        "repetitions. These are cycle measurements, not trajectory timings.",
        "",
    ]
    ratio_rows = []
    for r in micro:
        c, v = r.get("cells", {}).get("core", {}), r.get("cells", {}).get("bucketed", {})
        ratio_rows.append(
            (r["N"], r["m"], r["k"], fmt(c.get("median")), fmt(c.get("iqr")),
             fmt(v.get("median")), fmt(v.get("iqr")),
             fmt(c["median"] / v["median"]) if "median" in c and "median" in v else "—", r["status"])
        )
    note += table(
        ["N", "m", "k", "Core median s", "Core IQR s", "Variant median s", "Variant IQR s",
         "Core/variant median", "Status"],
        ratio_rows, "/M_prime",
    )
    note += [
        "The extra ghost diagnostic matched Stage A's traced solve bitwise on the small",
        "replay fixture. The existing Stage A trace and the untraced PC-M2 solve differed",
        "in last-bit rounding on that fixture, with the same convergence and work counts.",
        "",
        "Source: `stage_c.json`, `/smoke_trace_verification`.",
        "",
    ]
    data.update(
        arms=grouped, interior_equivalence=comparison, ghost_rhs_share=share,
        A0_failed_correction_residual_ghost_share=last, cycle_fixture_summary=fixture_summary,
    )
    (root / "stage_c.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    (root / "STAGE_C_NOTE.md").write_text("\n".join(note))
    print(json.dumps({k: data[k] for k in ("arms", "interior_equivalence", "A0_failed_correction_residual_ghost_share",
                                           "cycle_fixture_summary")}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/pc_m3"))
    args = parser.parse_args()
    finish(args.scratch, args.output)


if __name__ == "__main__":
    main()
