# PC-M3 Stage D: cost-proportional GMRES cycle, restart, and ghost decoupling on trajectories

## Question
With a GMRES cycle whose cost follows the active basis, does running without restart inside the budget (restart = budget = 50) stop slowing the systems that do not need it, while keeping the Schnakenberg gain? And does decoupling the ghost rows add a measurable gain at trajectory level?

## Code
Files under moljax/core are unchanged.
- **The variant.** Its Gram–Schmidt projections and final combination process only the active prefix of the basis, in buckets of 8 rows capped at m + 1. Its basis is allocated once per GMRES solve and shared by that solve's restart cycles. It replaces core's `_gmres_cycle` and `_gmres_solve` inside the benchmark process only.
- **Agreement rule** (Stage C‴), for the variant against core on the same system:
  - identical iteration counts;
  - per-iteration residual histories within max(1e-10, 10 × max(s_b^h, s_P^h));
  - iterates within 10 × max(s_b^x, s_P^x);
  - the variant's final true left-preconditioned relative residual meets the tolerance whenever core's does.
  - Here s_b is core's sensitivity to a 1e-15 relative perturbation of b, and s_P is core's difference on a permuted copy of the system.
- **Active-variant check.** A fixture solve must differ bitwise from core's while satisfying the agreement rule. The run records which solver was used.
- **Ghost decoupling** is the Stage C model wrapper, which zeroes the ghost rows of the RHS after core's `rhs`.
- **Everything else** (integrator, controller, preconditioner, tolerances) is as in PC-M2 and Stage B.

## Arms
- D0: defaults (restart 20, max_krylov_iters 50), core solver.
- D0v: defaults, variant solver.
- D1: restart 50, max_krylov_iters 50, core solver.
- D1v: restart 50, max_krylov_iters 50, variant solver.
- D1vg: D1v with ghost decoupling.

## Configurations and measurements
- **Laptop wall time** (quiet machine; unobserved loop; warm-up by compiling on a short horizon; no compilation in the timed runs):
  - controls (gray_scott, hopf and turing; periodic N = 64, CN, rtol 1e-4, D1): D0, D0v, D1 and D1v, 5 repetitions each, interleaved;
  - schnakenberg_64_periodic_cn_0.0001_D1: D1, D1v and D1vg, 3 repetitions each, interleaved;
  - schnakenberg_64_periodic_bdf2_0.0001_D1: D1, D1v and D1vg, 1 repetition each.
  - D0 Schnakenberg times are taken from Stage B (same laptop, same code path) and labelled as such.
  - Budget: at most 3 hours. If the first runs project beyond that, reduce the BDF2 Schnakenberg session first, then the CN repetitions to 2, and record it.
- **Hosted counts.** For each of the 8 Schnakenberg D1 configurations of Stage B, one job runs D1v and D1vg in sequence on the same runner, so the pair is paired by host. For each arm record:
  - accepted/rejected by cause, JVPs, preconditioner applies, residual evaluations, Krylov iterations, exhausted corrections and Newton iterations;
  - the final state;
  - the runner CPU model;
  - runner seconds (descriptive).
- **Endpoint check.** For each paired configuration, the relative interior difference between the D1v and D1vg endpoints.

## Hypotheses
- **HD1 (controls).** For every control, the median wall-time ratio D1v/D0 ≤ 1.10.
- **HD2 (Schnakenberg).** In both timed Schnakenberg configurations, D1v's maximum is below Stage B's B0 minimum, and D1v's median ≤ D1's median.
- **HD3 (variant at default).** For every control, the median ratio D0v/D0 ≤ 1.05.
- **HD4 (ghost decoupling).** In at least 6 of the 8 paired configurations, D1vg's total JVPs ≤ 0.90 × D1v's, and every paired relative interior endpoint difference is ≤ 1e-6.

## Decision
| Outcome | Next step |
|---|---|
| HD1, HD2 and HD3 pass | Design note to Pavlov: propose the cost-proportional cycle in core and restart = budget as the default, with the data. |
| HD2 and HD3 pass, HD1 fails | Design note: the cost-proportional cycle in core, plus a documented per-model restart setting for stiff-reaction systems. |
| HD3 fails | No core cycle proposal; the per-model restart setting only. |
| HD4 passes | Add ghost decoupling to the note as a separate, optional proposal, with the equivalence evidence. |
| HD4 fails | Report it as an observation only. |

A failed or not-assessable hypothesis is reported as such. No threshold changes after data are seen.
