# PC-M3 Stage E: grow the Krylov basis instead of restarting

## Question
In Stage D, running without restart inside the budget (restart = budget = 50) with core's cycle kept the Schnakenberg gain, but slowed the control systems by 43–58% with bitwise-identical endpoints. Core's cycle orthogonalizes against its whole allocated basis on every iteration. If GMRES keeps core's restart-20 cycle and grows the basis to the full budget only when a cycle ends unconverged, do the controls keep their default cost and Schnakenberg its no-restart gain?

## Solver E
Files under moljax/core are unchanged. Solver E replaces core's `_gmres_solve` inside the benchmark process only, with the same arguments and return values.
- **First segment.** Each cycle starts with core's Arnoldi iteration on a basis of `restart_used + 1` rows: modified Gram–Schmidt with one reorthogonalization pass, Givens rotations and masked full-basis projections. Its loop body is core's `_gmres_cycle` body, unchanged.
- **Finish.** If the segment stops with the residual estimate at or below the tolerance, the cycle finishes exactly as core's does.
- **Growth.** If the segment uses all `restart_used` iterations without reaching the tolerance and budget remains, the basis, Hessenberg matrix, residual vector and rotation product are copied into arrays with `max_krylov_iters + 1` rows (zero padding; identity padding for the rotation product). The same iteration continues without a restart until the estimate reaches the tolerance or the budget is used. The cycle finishes on the grown arrays. One conditional per cycle selects the branch.
- **Outer loop.** As in core, the true left-preconditioned residual decides convergence after each cycle. Another cycle starts only while budget remains. A solve's Krylov iterations never exceed `max_krylov_iters`.
- With `max_krylov_iters ≤ restart`, solver E is core's solve.
- **Agreement (gate before registration).** On the Stage C saved systems and the three fixtures: where core's restart-20 cycle reaches the tolerance within its first segment, E's result and count are bitwise equal to core's. Otherwise E satisfies the Stage D agreement rule against core's restart-50 cycle, with that cycle's own s_b and s_P.

## Arms
All arms are built through the same benchmark substitution path, so they differ only in the solver function and NKParams.
- D0: restart 20, max_krylov_iters 50, core solver.
- D1: restart 50, max_krylov_iters 50, core solver.
- E: restart 20, max_krylov_iters 50, solver E.
- D0d (reference, descriptive only): D0 built directly from core, as in Stage D.

## Configurations and measurements
- **Laptop wall time** (quiet machine; unobserved loop; compilation by a short-horizon warm-up; no compilation in the timed runs):
  - controls (gray_scott, hopf and turing; periodic N = 64, CN, rtol 1e-4, D1): D0, D1, E and D0d, 5 repetitions each, interleaved;
  - schnakenberg_64_periodic_cn_0.0001_D1: D1 and E, 3 repetitions each, interleaved;
  - schnakenberg_64_periodic_bdf2_0.0001_D1: D1 and E, 1 repetition each.
  - Every record keeps the accepted and rejected counts and the endpoint digest.
  - Budget: at most 2 hours. If the first runs project beyond that, reduce the BDF2 session first, then the CN repetitions to 2, and record it.
- **Hosted counts.**
  - For each of the 8 Schnakenberg D1 configurations of Stage B, one job runs D1 and E in sequence on the same runner.
  - One job runs E on the three controls.
  - For each arm, record:
    - accepted/rejected by cause, JVPs, preconditioner applies, residual evaluations, Krylov iterations, exhausted corrections, Newton iterations and grown cycles (E only);
    - the final state;
    - the runner CPU model;
    - runner seconds (descriptive).
- **Endpoint check.** For each paired configuration, the relative interior difference between the D1 and E endpoints.

## Hypotheses
- **HE1 (controls).** For every control, the median wall-time ratio E/D0 ≤ 1.05.
- **HE2 (Schnakenberg).** In both timed Schnakenberg configurations, E's median ≤ 1.05 × D1's median, and E's maximum is below Stage B's B0 minimum.
- **HE3 (no-restart behaviour).** In at least 7 of the 8 paired configurations, E's total JVPs ≤ 1.10 × D1's, and every paired relative interior endpoint difference is ≤ 1e-6.

## Decision
| Outcome | Next step |
|---|---|
| HE1, HE2 and HE3 pass | Design note to Pavlov: grow the basis instead of restarting when a cycle ends unconverged (as an option or as the default, his choice), with the Stage D and E data. The per-model setting is then unnecessary. |
| HE1 passes, HE2 or HE3 fails | Design note: the per-model restart setting (the Stage D decision), with solver E reported as an observation. |
| HE1 fails | The per-model restart setting only; solver E reported as an observation. |

A failed or not-assessable hypothesis is reported as such. No threshold changes after data are seen.
