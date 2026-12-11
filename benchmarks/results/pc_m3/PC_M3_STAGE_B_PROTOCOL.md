# PC-M3 Stage B: restart and Krylov budget on Schnakenberg trajectories

## Question
Does running GMRES without a restart inside its budget remove Schnakenberg's solver-failure rejections at trajectory level? If so, does that reduce total work and wall time to the final time at matched accuracy, without slowing systems that do not need it?

## Code
moljax core is unchanged. The arms differ only in NKParams. The preconditioner, integrator, controller and all other settings are those of the PC-M2 configurations. Counts come from the PC-M2 observer, whose bitwise agreement with core is re-checked at N = 8 for each arm. Wall time comes from the unobserved core loop.

## Arms
- B0: defaults (restart 20, max_krylov_iters 50, executed as at most 3 cycles of 20).
- B1: restart 50, max_krylov_iters 50 (one cycle; no restart inside the budget).
- B2: restart 50, max_krylov_iters 150 (at most 3 cycles of 50).
- BX (descriptive only): exact sparse-LU Newton corrections (the PC-M2 oracle), on schnakenberg_64_periodic_cn_0.0001_D1 only. The run is capped at 330 minutes and reported as censored if it reaches the cap.

## Configurations
- Primary: the 8 Schnakenberg periodic D1 configurations of PC-M2 (N ∈ {64, 128} × {CN, BDF2} × rtol ∈ {1e-4, 1e-6}), each under B0, B1 and B2.
- Controls: gray_scott, hopf and turing, periodic N = 64, CN, rtol 1e-4, D1 (their PC-M2 configurations), each under B0 and B1.

## Measurements
- **Counts** (hosted, one trajectory per job), per arm and configuration:
  - accepted and rejected attempts by cause (S, E, O, O-terminal);
  - JVPs, preconditioner applies, residual evaluations, Krylov iterations, exhausted corrections, Newton iterations;
  - the accepted-h median and 90th percentile;
  - the final state;
  - runner wall time (descriptive only).
- **Reproducibility.** Every B0 count is compared with the PC-M2 count of the same configuration.
- **Wall time** (laptop, quiet machine, unobserved loop):
  - **Schnakenberg sessions:**
    - schnakenberg_64_periodic_cn_0.0001_D1 and schnakenberg_64_periodic_bdf2_0.0001_D1;
    - B0, B1 and B2, 3 repetitions each, in interleaved order (B0, B1, B2, B0, …).
  - **Control sessions:** the three controls, B0 and B1, 5 repetitions each.
  - **Warm-up:** compile on a short horizon with identical shapes and static arguments. Verify that the timed runs trigger no compilation.
  - **Reporting:** minimum, median and maximum (median and IQR for the controls).
  - **Budget:** at most 4 hours of laptop wall time. If the first B0 run projects beyond that, reduce the BDF2 Schnakenberg session to 1 repetition per arm and record it.
- **Microbenchmark M** (laptop, descriptive):
  - the time of one `_gmres_cycle` against m ∈ {10, 20, 30, 50, 80} at a fixed iteration count k ∈ {5, 20} (k ≤ m);
  - each k is enforced by a tolerance taken from one residual history;
  - on the FFT-preconditioned Schnakenberg Newton operator from one saved PC-M2 R_A attempt, at N = 64 and at N = 128;
  - warm-up, block_until_ready, 50 repetitions, median and IQR.
- **Accuracy:** e(arm, config) = ‖u_arm(T) − u_ref(T)‖₂ / ‖u_ref(T)‖₂ for the four rtol 1e-4 configurations. Two references, both at the same N and method with rtol 1e-6: B0 and B2.

## Hypotheses
- **HB1 (work).** B1's total JVPs to the final time are at most 0.75 × B0's in at least 6 of the 8 primary configurations. The same test for B2 is HB1′.
- **HB2 (failures).** B1's S-rejections are at most 0.1 × B0's in at least 6 of the 8. HB2′ for B2.
- **HB3 (time).** In each of the two timed Schnakenberg configurations, B1's maximum is below B0's minimum. HB3′ for B2.
- **HB4 (accuracy).** e(B1) ≤ 2 · e(B0) in at least 3 of the 4 rtol 1e-4 configurations, against each reference separately; HB4 passes only if it passes against both.
  - A configuration with e(B0) ≥ 0.5 against a reference is "not informative" for that reference.
  - If fewer than 3 configurations are informative against a reference, HB4 is not assessable against it.
  - HB4′ for B2.
- **HB5 (controls).** For every control, B1's accepted and rejected counts equal B0's exactly. The median wall-time ratio B1/B0 is reported, and "no regression" means ≤ 1.10 for every control.

## Decision
| Outcome | Next step |
|---|---|
| HB1, HB3 and HB4 pass, and HB5 shows no regression | Design note to Pavlov: no restart inside the budget as the default, or as a documented setting, with the data. |
| HB1, HB3 and HB4 pass, but HB5 shows a regression | Design note: a per-model setting for stiff-reaction systems, plus a cheaper orthogonalization (cost following the active basis), with M as evidence. |
| HB1 passes, HB3 fails | Orthogonalization cost dominates; M decides whether a cheaper orthogonalization comes first (a core change, so a design note). |
| HB1 fails | Failures move to larger steps; the next study is a reaction-aware preconditioner (PC-M3b; core API change, so a design note first). |
| Either way | BX bounds the room left for any linear-solver improvement beyond B1 and B2. |

A failed or not-assessable hypothesis is reported as such. No threshold changes after data are seen.
