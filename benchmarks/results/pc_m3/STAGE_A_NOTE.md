# PC-M3 Stage A

Descriptive replays of saved attempts on the laptop CPU (AMD Ryzen 7 5800H). Counts are not cost estimates. The default has nominal budget 50 but permits three 20-step cycles. A1 permits only a single 50-step cycle.

| Arm | Rescued R_S | Passed R_A replay | Median Newton total | Median Krylov total |
| --- | ---: | ---: | ---: | ---: |
| A0 | 0 / 40 | 20 / 20 | 5 | 300 |
| A1 | 40 / 40 | 20 / 20 | 3 | 147.5 |
| A2 | 40 / 40 | 20 / 20 | 2 | 147 |
| A3 | 0 / 40 | 20 / 20 | 6 | 300 |
| A4 | 2 / 40 | 20 / 20 | 5 | 300 |
| A5 | 8 / 40 | 20 / 20 | 4 | 240 |
| A6 | 40 / 40 | 20 / 20 | 2 | 0 |

Source: `stage_a.json`, `/attempts`.

## Restart and floor diagnostics

| Arm | Exhausted corrections | Median first-to-last cycle residual ratio |
| --- | ---: | ---: |
| A0 | 309 / 331 | 0.7712 |
| A1 | 141 / 197 | — |
| A2 | 33 / 148 | 0.01568 |
| A3 | 274 / 381 | 0.8562 |

Source: `stage_a.json`, `/newton`.

Among 309 exhausted default corrections with a finite cycle residual, the median final left-relative residual was 0.5616 against the default target 1e-06.

Source: `stage_a.json`, `/newton` and `/attempts/*/settings/krylov_tol`.

On 309 exhausted A0 corrections with an A6 floor, the mapped floor/target ratio had median 972.9, maximum 1.022e+06, and was at least one on 268 corrections.
The nonlinear residual at the LU solution was mapped by the same left preconditioner. It is a scale comparison, not a proof of the attainable linear GMRES floor.

Source: `stage_a.json`, `/attempts/*/residual_floor` and `/newton/*/{absolute_left_target,floor_over_left_target}`.

## Exploratory probes

No rank-correlation verdict.

| Trajectory | Attempt | δ̂ k | FoV k | FoV abstains | Origin enclosed | Target | Target status |
| --- | ---: | ---: | ---: | --- | --- | ---: | --- |
| schnakenberg_64_periodic_cn_0.0001_D1 | 9287 | — | — | True | True | 46 | valid |
| schnakenberg_64_periodic_cn_0.0001_D1 | 3859 | — | — | True | True | 43 | valid |
| schnakenberg_64_periodic_cn_0.0001_D1 | 3759 | — | — | True | True | 46 | valid |
| schnakenberg_64_periodic_cn_0.0001_D1 | 11152 | — | — | True | True | 47 | valid |
| schnakenberg_64_periodic_cn_0.0001_D1 | 6110 | — | — | True | True | 48 | valid |
| schnakenberg_64_periodic_cn_1e-06_D1 | 8774 | — | — | True | True | 49 | valid |
| schnakenberg_64_periodic_cn_1e-06_D1 | 15632 | — | — | True | True | 53 | valid |
| schnakenberg_64_periodic_cn_1e-06_D1 | 7661 | — | — | True | True | 55 | valid |
| schnakenberg_64_periodic_cn_1e-06_D1 | 14686 | — | — | True | True | 53 | valid |
| schnakenberg_64_periodic_cn_1e-06_D1 | 7954 | — | — | True | True | 57 | valid |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | 4642 | — | — | True | True | 54 | valid |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | 6872 | — | — | True | True | 62 | valid |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | 14991 | — | — | True | True | 53 | valid |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | 9116 | — | — | True | True | 50 | valid |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | 2008 | — | — | True | True | 50 | valid |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | 9701 | — | — | True | True | 53 | valid |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | 7611 | — | — | True | True | 70 | valid |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | 13674 | — | — | True | True | 57 | valid |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | 16300 | — | — | True | True | 49 | valid |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | 7262 | — | — | True | True | 62 | valid |

Source: `stage_a.json`, `/exploratory`.

## Scope and elapsed time

The sample was drawn with seed 20261210 from PC-M2 run 47703751061. Replay and completed probe stages used 128.4 and 852.7 wall seconds. Total wall time through the last probe was 1120 s, including scope admission and the smoke tests. The pre-run estimate was 55 minutes. Times are descriptive, not speed comparisons between arms. 0 exploratory systems are missing.

Source: `stage_a.json`, `/seed`, `/source_run`, `/selected`, `/budget_estimate_minutes`, `/replay_elapsed_seconds`, `/probe_elapsed_seconds`, `/wall_elapsed_seconds` and `/missing_exploratory`.
