# PC-M3: Schnakenberg Newton–Krylov settings — closing summary

## Question and answer
PC-M2 found that the periodic Schnakenberg configurations reject about as many step attempts as they accept, and that almost all rejections are solver failures (S), not error-test rejections (E). The other systems tested in PC-M2 have few rejections. PC-M3 asked why, and what the cheapest remedy is that does not slow the other systems.

- **Cause.** The failures are restarted-GMRES stagnation. On every probed failing state, the field of values of the FFT-preconditioned Newton operator encloses the origin, so a restarted GMRES cycle has no guaranteed progress (Eisenstat, Elman and Schultz 1983). The default budget's three 20-iteration cycles commonly stall. The 20 sampled first Newton systems converged in 43–70 unrestarted iterations.
- **Remedy.** Running without restart inside the existing budget (`NKParams(restart=50)` with the default `max_krylov_iters=50`) has three effects across the 8 Schnakenberg configurations:
  - it removes 80–93% of the S-rejections;
  - it cuts JVPs to 0.12–0.29 of the default;
  - on the laptop it cuts wall time to 0.40 (CN) and 0.22 (BDF2) of the default, with non-inferior interior endpoint accuracy under HB4.
- **Cost elsewhere.** As a global default, the same setting slows Gray–Scott, Hopf and Turing by 28–58% with identical step counts, because core's `_gmres_cycle` orthogonalizes against its whole allocated basis on every iteration.
- **Registered decision** (Stage D, unchanged by Stage E): a documented per-model setting, `restart = max_krylov_iters`, for stiff-reaction configurations of the Schnakenberg type.
- **Reported as observations only:**
  - a cost-proportional orthogonalization (Stage D);
  - growing the basis instead of restarting (Stage E);
  - decoupling the ghost rows (Stages C and D).

Everything here was measured on CPU: hosted runners and the laptop CPU (AMD Ryzen 7 5800H). No GPU run was made.

Source: [PC-M2 summary](../pc_m2/PC_M2_SUMMARY.md) on experiment/solver-level-relevance (H2) and [pc_m2.json](../pc_m2/pc_m2.json), `/H2/pooled_D1_schnakenberg_counts` and `/trajectories`; [stage_a.json](stage_a.json), `/newton` and `/exploratory`; [pc_m3_stage_b.json](pc_m3_stage_b.json), `/counts`, `/timing/schnakenberg_64_periodic_cn_0.0001_D1/arms`, `/timing/schnakenberg_64_periodic_bdf2_0.0001_D1/arms`, `/hypotheses/HB5/controls` and `/corrections_2026_12_11/accuracy_interior`; [pc_m3_stage_d.json](pc_m3_stage_d.json), `/descriptive/ratios`, `/descriptive/endpoint_identity` and `/decision`; [pc_m3_stage_e.json](pc_m3_stage_e.json), `/decision`.

## Stage A: diagnosis (descriptive)
Replays of 40 sampled S-rejected attempts (R_S) and 20 accepted attempts (R_A) from PC-M2, at N = 64.

| Arm | Setting | Rescued R_S | Passed R_A |
| --- | --- | ---: | ---: |
| A0 | default (restart 20, budget 50, at most 3 cycles) | 0 / 40 | 20 / 20 |
| A1 | restart 50, budget 50 (one cycle) | 40 / 40 | 20 / 20 |
| A2 | restart 50, budget 150 (at most 3 cycles) | 40 / 40 | 20 / 20 |
| A3 | looser GMRES tolerance 1e-3 | 0 / 40 | 20 / 20 |
| A4 | Newton iteration cap 20 | 2 / 40 | 20 / 20 |
| A5 | scaled Newton tolerance `newton_tol = 0.1 · atol · √n`, where `n` counts all padded unknowns | 8 / 40 | 20 / 20 |
| A6 | exact sparse-LU Newton corrections | 40 / 40 | 20 / 20 |

- Of the A0 corrections, 309 of 331 exhausted the GMRES budget.
- Their median final left-preconditioned relative residual was 0.5616, against the target 1e-6. Among A0 corrections with more than one cycle, the median ratio of last to first cycle residual was 0.7712.
- On all 20 probed R_S states, the field of values enclosed the origin, and both PC-M2 predictors abstained.
- The unrestarted GMRES iteration counts were 43–70.

Source: [stage_a.json](stage_a.json), `/attempts`, `/attempts/0/settings/krylov_tol`, `/attempts/2/settings`, `/attempts/3/settings/krylov_tol`, `/attempts/5/settings/newton_tol`, `/attempts/110/settings/newton_tol`, `/newton` and `/exploratory`; [pc_m3_stage_a.py](../../pc_m3_stage_a.py) (`arms`); [STAGE_A_NOTE.md](STAGE_A_NOTE.md).

## Stage B: trajectories (registered)
- **Arms.** B0 is the default. B1 is restart 50, budget 50. B2 is restart 50, budget 150.
- **Measurements.**
  - Counts come from hosted runs of the 8 Schnakenberg configurations (N ∈ {64, 128} × {CN, BDF2} × rtol ∈ {1e-4, 1e-6}) and the three controls.
  - Wall time comes from interleaved laptop sessions.

| Configuration | B0 accepted / rejected | B1 accepted / rejected | B1/B0 S-rejections | B1/B0 JVPs |
| --- | --- | --- | ---: | ---: |
| 64 CN 1e-4 | 6293 / 6171 | 1576 / 1074 | 0.174 | 0.292 |
| 64 CN 1e-6 | 10776 / 5345 | 6826 / 1073 | 0.200 | 0.288 |
| 64 BDF2 1e-4 | 7579 / 7554 | 1552 / 1024 | 0.135 | 0.175 |
| 64 BDF2 1e-6 | 13206 / 7960 | 6772 / 995 | 0.124 | 0.180 |
| 128 CN 1e-4 | 7129 / 7106 | 1028 / 488 | 0.068 | 0.122 |
| 128 CN 1e-6 | 11242 / 6237 | 6406 / 1010 | 0.161 | 0.277 |
| 128 BDF2 1e-4 | 4931 / 4729 | 986 / 436 | 0.091 | 0.133 |
| 128 BDF2 1e-6 | 10664 / 5603 | 5905 / 433 | 0.076 | 0.142 |

Source: [pc_m3_stage_b.json](pc_m3_stage_b.json), `/counts`.

**Hypotheses.**
- HB1 passes: B1's JVPs are ≤ 0.75 × B0's in 8 of 8 configurations.
- HB2 fails: B1's S-rejections are ≤ 0.1 × B0's in only 3 of 8.
- HB3 passes. Laptop median times (B1/B0):
  - 64 CN 1e-4: 371.0 against 935.7 s (0.40);
  - 64 BDF2 1e-4: 229.9 against 1027.4 s (0.22).
- HB4 passes: interior endpoint accuracy is non-inferior against both references. B1's same-rtol endpoints differ from B0's by at most 4.3e-11 (relative).
- HB5 fails: the controls' counts are identical, but their B1/B0 time ratios are 1.41, 1.28 and 1.51.
- B2 passes HB1′–HB4′ but was slower than B1 on the laptop CN session (600.1 s).

**Oracle.** The exact-LU trajectory BX (64 CN 1e-4, hosted) finished with 676 accepted and 5 rejected attempts (0 S), against B1's 1576 and 1074.

**Microbenchmark M.** At a fixed iteration count, the cycle time grows with the restart length m. At N = 128 and k = 20 it is 1.74× at m = 50 and 5.21× at m = 80, relative to m = 20.

Source: [pc_m3_stage_b.json](pc_m3_stage_b.json), `/hypotheses`, `/timing/schnakenberg_64_periodic_cn_0.0001_D1/arms`, `/timing/schnakenberg_64_periodic_bdf2_0.0001_D1/arms`, `/BX`, `/M/128/records/5`, `/M/128/records/7`, `/M/128/records/8`, `/corrections_2026_12_11/accuracy_interior` and `/corrections_2026_12_11/same_rtol_endpoint_agreement/schnakenberg_64_periodic_bdf2_0.0001_D1/B1_relative_to_B0`; [PC_M3_STAGE_B_SUMMARY.md](PC_M3_STAGE_B_SUMMARY.md).

## Stage C: ghost rows and orthogonalization cost (descriptive)
- **Ghost cells are Newton unknowns.** moljax evaluates the reaction pointwise over the padded array, so each ghost cell integrates the reaction of its wrapped source. Stored ghost values reach about 4.6e5 (the 520 ghost unknowns at N = 64).
  - Zeroing the ghost rows of the right-hand side after `rhs` leaves the interior equations unchanged. The interior solutions agree within the absolute Newton tolerance in 19 of 19 comparisons.
  - With restart 50, this decoupling still rescues 40 of 40 R_S attempts, with median JVPs per attempt of 158 against 196.
  - With the default restart, it rescues only 11 of 40 and fails 1 of 20 accepted replays.
- **Orthogonalization cost.** A variant whose Gram–Schmidt and final combination process only the active basis rows, in buckets of 8 rows, agreed with core under a rule calibrated against core's own rounding sensitivity. That rule covers a right-hand-side perturbation and a permuted copy of the system, and the variant passed it on 80 of 80 saved cycles and 3 of 3 fixtures.

Source: [stage_c.json](stage_c.json), `/arms/G0`, `/arms/G1/R_S`, `/arms/A1/R_S/median_total_jvps` and `/interior_equivalence`; [stage_c_final.json](stage_c_final.json), `/agreement/real_cycles` and `/agreement/fixtures`; [pc_m3_stage_b.json](pc_m3_stage_b.json), `/corrections_2026_12_11/padding_max_abs` and `/corrections_2026_12_11/ghost_unknowns_at_N64`; [STAGE_C_NOTE.md](STAGE_C_NOTE.md).

## Stage D: cost-proportional cycle and ghost decoupling (registered)

| Hypothesis | Result | Values |
| --- | --- | --- |
| HD1: controls, variant at restart 50 against default, ≤ 1.10 | fail | 1.283, 1.210, 1.221 |
| HD2: Schnakenberg, variant at restart 50, below B0's minimum and ≤ core at restart 50 | pass | CN: maximum 358.5 s below B0's minimum 837.5; median 322.5 ≤ 372.6. BDF2: 191.1 below 1027.4 and ≤ 229.0 |
| HD3: controls, variant at default against core default, ≤ 1.05 | fail | 1.209, 1.260, 1.381 |
| HD4: ghost decoupling ≤ 0.90 × JVPs in ≥ 6 of 8, endpoints ≤ 1e-6 | fail | JVP ratios 0.50–0.69 at N = 64 (4 of 4) and 0.96–1.07 at N = 128 (0 of 4); endpoints ≤ 5.2e-9 |

- **Matched trajectory outcomes.** The variant produced bitwise-identical endpoints and identical step counts to core on all three controls, at both restart settings.
- **Restart penalty removed.** With the variant, restart 50 cost about the same as restart 20 (D1v/D0v 1.061, 0.961, 0.884).
- **Fixed overhead added.** At restart 20 the variant added about 70–94 µs per Krylov iteration. The cause is not identified. Stage E's D0d arm shows that the benchmark substitution path did not account for overhead of that size (D0d/D0 1.012, 0.973, 1.001).
- **Ghost decoupling depends on resolution.** At N = 64 it removed 48–61% of the S-rejections. At N = 128 the change was −17% to +1%.

Source: [pc_m3_stage_d.json](pc_m3_stage_d.json), `/hypotheses`, `/hosted_pairs`, `/timing/schnakenberg_64_periodic_cn_0.0001_D1/arms`, `/timing/schnakenberg_64_periodic_bdf2_0.0001_D1/arms`, `/descriptive/endpoint_identity`, `/descriptive/ratios`, `/descriptive/per_iteration_microseconds` and `/descriptive/ghost_by_resolution`; [pc_m3_stage_e.json](pc_m3_stage_e.json), `/descriptive/laptop_D0d_over_D0`.

## Stage E: grow the basis instead of restarting (registered)
Solver E keeps core's restart-20 cycle. When a cycle ends unconverged, it copies the basis, Hessenberg matrix, rotation product and residual vector into arrays sized for the full budget, and continues the same Arnoldi iteration. In exact arithmetic this equals one cycle of restart 50.

| Hypothesis | Result | Values |
| --- | --- | --- |
| HE1: controls E/D0 ≤ 1.05 | pass | 1.026, 0.994, 1.033 |
| HE2: Schnakenberg E ≤ 1.05 × D1, and below B0's minimum | fail | CN 1.213; BDF2 0.947; both maxima below B0's minimum |
| HE3: E/D1 JVPs ≤ 1.10 in ≥ 7 of 8, endpoints ≤ 1e-6 | pass | 7 of 8 identical counts; one at 1.184; endpoints ≤ 9.3e-12 |

**Descriptive.**
- **Arithmetic.** E reproduced core restart 50 bitwise in 7 of 8 hosted pairs, on the laptop BDF2 run and on two hosted controls, Gray–Scott and Turing. The hosted Hopf digest differs from its Stage B reference, measured on a different CPU model. Gray–Scott and Hopf never grew a cycle; Turing grew 85 cycles. The hosted E counts give one cycle per solve on average.
- **Why HE2 failed.** On the laptop CN run, E's trajectory diverged from D1's at rounding level, into 1715 accepted and 1227 rejected attempts against D1's 1462 and 945 (22% more attempts). Per attempt, E took 156.3 ms and D1 157.5 ms. With the same trajectory (BDF2), E took 84.5 ms per attempt and D1 89.3 ms.
- **Hosted runner time** (descriptive; not interleaved, and it includes compilation and the observer): E/D1 is 0.68–0.99 per attempt in all 8 pairs.
- **Against the default** (laptop, Stage B's B0 session): E takes 0.49 (CN) and 0.21 (BDF2) of B0's median time. That session's B1 times (371.0 and 229.9 s) match Stage E's D1 times (379.1 and 227.9 s).

Source: [pc_m3_stage_e.json](pc_m3_stage_e.json), `/hypotheses`, `/hosted_pairs`, `/descriptive/hosted`, `/descriptive/laptop/schnakenberg_64_periodic_bdf2_0.0001_D1/E_eq_D1`, `/descriptive/hosted_extra_jvps_per_newton_iteration`, `/descriptive/schnakenberg_laptop_realizations`, `/descriptive/hosted_time_ratios` and `/descriptive/against_default`.

## Lessons for later protocols
1. **Solve-level timing must sample the states the trajectory visits.** Stage C's whole-solve timing used the five lowest saved IDs per control, whose solves need 3–4 iterations. The trajectory means are 4.71, 4.14 and 10.36, and the timing predicted the variant 4–6% faster where trajectories found it 21–38% slower. Source: [pc_m3_stage_d.json](pc_m3_stage_d.json), `/descriptive/S_sample`.
2. **Schnakenberg trajectories amplify last-bit differences.** The same arithmetic up to rounding gave the following attempt counts:
   - 64 CN 1e-4: 2407 on the laptop for four arms, 2650 in four hosted runs on two CPU models, and 2942 for E on the laptop;
   - 128 CN 1e-4: 1514–1516 in three hosted runs, and 1877 for E.

   In these runs, rounding-equivalent trajectories differed by up to about 24% in attempt count, which limits what a single-realization wall-time comparison can establish. Compare per unit of work, or across realizations. Source: [pc_m3_stage_e.json](pc_m3_stage_e.json), `/descriptive/rounding_equivalent_realizations/schnakenberg_64_periodic_cn_0.0001_D1` and `/descriptive/rounding_equivalent_realizations/schnakenberg_128_periodic_cn_0.0001_D1`.
3. **Thresholds of the form "≤ 1.05 × a reference arm"** need realization-robust metrics on this problem. HE2 combined a 5% threshold with one deterministic realization per arm. Source: [pc_m3_stage_e.json](pc_m3_stage_e.json), `/hypotheses/HE2/median_ratio_limit` and `/descriptive/schnakenberg_laptop_realizations`.

## Open items
- **Linear-solver headroom after the restart fix.** On 64 CN 1e-4, exact solves need 681 attempts where B1 needs 2650. Whether a reaction-aware preconditioner would recover part of that gap is the decision the PC-P procedure is meant to inform. Source: [pc_m3_stage_b.json](pc_m3_stage_b.json), `/BX/accepted`, `/BX/rejected`, `/counts/schnakenberg_64_periodic_cn_0.0001_D1~1B1/accepted` and `/counts/schnakenberg_64_periodic_cn_0.0001_D1~1B1/rejected`.
- **GPU.** Neither the per-model setting nor E has been measured on GPU. Core's cycle was designed for GPU cost.
- **Unexplained effects:** the variant's per-iteration overhead, and the resolution dependence of ghost decoupling.

## Scope and reproducibility
- **Systems.** Periodic Schnakenberg at N = 64 and 128, with γ = 1000 and Dv = 40 (`create_schnakenberg_periodic_fft`), plus the three N = 64 controls. Source: [pc_mean_field_study.py](../../pc_mean_field_study.py) (`Problem`); [pc_m3_stage_b.json](pc_m3_stage_b.json), `/counts`.
- **Code.** moljax core unchanged throughout. Every arm replaces only NKParams, the GMRES solve or the model wrapper inside the benchmark process.
- **Revisions and registration.** Each registered stage's measurement revision and protocol SHA-256 are recorded in its JSON. Registered protocols: [PC_M3_STAGE_B_PROTOCOL.md](PC_M3_STAGE_B_PROTOCOL.md), [PC_M3_STAGE_D_PROTOCOL.md](PC_M3_STAGE_D_PROTOCOL.md) and [PC_M3_STAGE_E_PROTOCOL.md](PC_M3_STAGE_E_PROTOCOL.md), each committed before measurement.

Source: [pc_m3_stage_b.json](pc_m3_stage_b.json), `/revision` and `/protocol_sha256`; [pc_m3_stage_d.json](pc_m3_stage_d.json), `/revision` and `/protocol_sha256`; [pc_m3_stage_e.json](pc_m3_stage_e.json), `/revision` and `/protocol_sha256`.
