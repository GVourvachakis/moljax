# PC-C1 Stage 0

## S0.1b attribution

64² Schnakenberg CN, rtol 1e-4, seed 42, K0. Each variant recorded attempts 0–10 on an AMD EPYC 7763. The [run](https://github.com/GVourvachakis/moljax/actions/runs/50681651891) used Python 3.12.3, JAX and jaxlib 0.11.2, NumPy 2.5.4 and SciPy 1.18.1. The [attribution record](attribution.json) contains the full core file and per-attempt solution hashes.

| Variant | Core revision | Reverted or applied hunk | First projection difference from V0 |
| --- | --- | --- | --- |
| V0, original PC-M2 observer | `5a6d87b` | None | Reference |
| V1, port observer | `5a6d87b` | None | Attempt 2, `error_ratio`: 70.35439848715525 vs 70.35439848715527 |
| V2, port observer | `fcdc38c` | None | Same as V1 |
| V2, path diagnostics | `fcdc38c` | None | Same as V1 |

V1 and V2 agreed on all recorded projection fields through attempt 10. The primary, auxiliary and error-estimate hashes agreed across all four variants at all 11 attempts. The V2 diagnostics agreed with the V2 prefix. They found zero zero-error entries, zero zero-scale entries and zero zero pivots over 90 cycles. The first attempted step was 0.01, all traced casts took float64 to float64, and both `DT_TOO_SMALL` predicates were false for the five rejected attempts.

**A1 decision: port defect.** V1 differs from V0. Candidate reversions, the forward check, S0.1c, S0.6 and waves 2–3 did not run.

## A2 D1 and D2

64² Schnakenberg CN, rtol 1e-4, seed 42, K0. [Hosted run](https://github.com/GVourvachakis/moljax/actions/runs/50685568650) on an AMD EPYC 9V74, with Python 3.12.3, JAX and jaxlib 0.11.2, NumPy 2.5.4 and SciPy 1.18.1. The [driver fidelity record](driver_fidelity.json) gives the full digests and comparisons.

| D1 context | `scaled_error_norm` (17 significant digits) |
| --- | ---: |
| Eager | 70.354398487155265 |
| JIT | 70.354398487155265 |
| JIT, one-iteration `while_loop` | 70.354398487155251 |
| JIT, one-iteration `while_loop` carrying an unrelated output | 70.354398487155251 |

The captured error and primary-state hashes matched A1. The first two contexts reproduce V0's scalar, and the two loop contexts reproduce V1's scalar. The difference is one binary64 ulp.

| D2 run | Status | Accepted | Rejected | Final time | Endpoint SHA-256 prefix | Wall seconds |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| (a) Core, `5a6d87b` | SUCCESS | 6,293 | 6,171 | 100 | `583fa5f10d3d` | 829.61 |
| (b) Port, `5a6d87b` | SUCCESS | 6,050 | 5,908 | 100 | `982fa2e150bc` | 789.95 |
| (c) Core, `fcdc38c` | SUCCESS | 6,050 | 5,908 | 100 | `982fa2e150bc` | 730.49 |
| (d) Port, `fcdc38c` | SUCCESS | 6,050 | 5,908 | 100 | `982fa2e150bc` | 793.48 |

All five registered fields match for V0 and (a), for (c) and (d), and for (b) and (d). The port streams from (b) and (d) also match byte for byte. The first differing field in (a) against (b) is `accepted` (6,293 against 6,050). Rejected counts and the endpoint digests also differ.

**A2 decision: R2.** S0.1c′, S0.6, the report-only comparison and waves 2–3 did not run.

## A3 S0.1c′ fidelity and realization spread

[Hosted run](https://github.com/GVourvachakis/moljax/actions/runs/50700047879)

| Cell | CPU | G1 | G2 | G3 | G4 |
| --- | --- | --- | --- | --- | --- |
| 64-42-bdf2-0.0001-K0 | AMD EPYC 9V45 96-Core Processor | FAIL, STOP, k*=0 (auxiliary.final_res_norm, auxiliary_stats_sha256, error_ratio, primary.final_res_norm, primary_stats_sha256, raw_error_ratio) | — | — | pass |
| 64-42-bdf2-1e-06-K0 | AMD EPYC 9V74 80-Core Processor | — | — | — | — |
| 64-42-cn-0.0001-K0 | AMD EPYC 9V74 80-Core Processor | — | — | — | — |
| 64-42-cn-1e-06-K0 | AMD EPYC 9V45 96-Core Processor | — | — | — | pass |

### 64-42-bdf2-0.0001-K0

| Realization | Status | Accepted | Rejected | Final time | Endpoint SHA-256 | Seconds |
| --- | --- | --- | --- | --- | --- | --- |
| PC-M2 | 0 | 7579 | 7554 | 100.0 | 7650e16345d3 | 582.40717 |
| core | 0 | 8039 | 8049 | 100.0 | a7ee6e5963f5 | 600.8403 |
| port-0 | 0 | 8039 | 8049 | 100.0 | a7ee6e5963f5 | 638.88888 |
| port-1 | 0 | 7786 | 7777 | 100.0 | 99da54c6cce4 | 611.81108 |
| port-2 | 0 | 7712 | 7697 | 100.0 | 9b7a072b94b5 | 592.51001 |

Run 1 and run 2 at dt₀ = 0.01 agree in all five fields: True.

Lowering SHA-256 values: `59bf3182ca3051dbe79c574c698781e7aa0d93acd75706fd8f9ffb5980f52f45`, `59bf3182ca3051dbe79c574c698781e7aa0d93acd75706fd8f9ffb5980f52f45`, `59bf3182ca3051dbe79c574c698781e7aa0d93acd75706fd8f9ffb5980f52f45`.

#### G1 first differing rows

Left at attempt 0

```json
{
  "accepted": false,
  "auxiliary": {
    "backtrack_calls": 0,
    "converged": false,
    "exhausted_corrections": 10,
    "final_res_norm": 0.019598964583666396,
    "finite": true,
    "first_krylov_iterations": 60,
    "gmres_cycles": 30,
    "jvps": 640,
    "krylov_budget_exhausted": true,
    "lin_iters": 600,
    "line_search_trials": 10,
    "newton_iters": 10,
    "preconditioner_applies": 650,
    "residual_evaluations": 21,
    "rhs_setup": 1,
    "stagnated": false
  },
  "auxiliary_stats_sha256": "a2446a04dae499dde83dc849979031e6e62382d1124c0e8933a25b4c959e5fb1",
  "cause": "S",
  "error_ratio": 157.4086339639162,
  "h": 0.01,
  "h_prev": 0.01,
  "h_rho": null,
  "id": 0,
  "primary": {
    "backtrack_calls": 0,
    "converged": false,
    "exhausted_corrections": 10,
    "final_res_norm": 0.0008130249506442788,
    "finite": true,
    "first_krylov_iterations": 60,
    "gmres_cycles": 30,
    "jvps": 640,
    "krylov_budget_exhausted": true,
    "lin_iters": 600,
    "line_search_trials": 10,
    "newton_iters": 10,
    "preconditioner_applies": 650,
    "residual_evaluations": 21,
    "rhs_setup": 2,
    "stagnated": false
  },
  "primary_stats_sha256": "95ee0cec35209f2278785499c38cd934607cb63a19a90a6c913d51360f04e214",
  "raw_error_ratio": 157.4086339639162,
  "stage": "bdf2_startup",
  "status": 1,
  "t": 0.0,
  "terminal_status": null
}
```

Right at attempt 0

```json
{
  "accepted": false,
  "auxiliary": {
    "backtrack_calls": 0,
    "converged": false,
    "exhausted_corrections": 10,
    "final_res_norm": 0.019596827788183314,
    "finite": true,
    "first_krylov_iterations": 60,
    "gmres_cycles": 30,
    "jvps": 640,
    "krylov_budget_exhausted": true,
    "lin_iters": 600,
    "line_search_trials": 10,
    "newton_iters": 10,
    "preconditioner_applies": 650,
    "residual_evaluations": 21,
    "rhs_setup": 1,
    "stagnated": false
  },
  "auxiliary_stats_sha256": "8ad0f931c93fd23466b6cd3032ce788785319e83c04af2b0ff3b39ea8ff08a1c",
  "cause": "S",
  "error_ratio": 157.40862922706015,
  "h": 0.01,
  "h_prev": 0.01,
  "h_rho": null,
  "id": 0,
  "primary": {
    "backtrack_calls": 0,
    "converged": false,
    "exhausted_corrections": 10,
    "final_res_norm": 0.0008130356568704461,
    "finite": true,
    "first_krylov_iterations": 60,
    "gmres_cycles": 30,
    "jvps": 640,
    "krylov_budget_exhausted": true,
    "lin_iters": 600,
    "line_search_trials": 10,
    "newton_iters": 10,
    "preconditioner_applies": 650,
    "residual_evaluations": 21,
    "rhs_setup": 2,
    "stagnated": false
  },
  "primary_stats_sha256": "cce0f508477cf1aa7db151394903f3abda6cfdbc2d25f7f2a42476b6397cc9f2",
  "raw_error_ratio": 157.40862922706015,
  "stage": "bdf2_startup",
  "status": 1,
  "t": 0.0,
  "terminal_status": null
}
```

Completed endpoints and work before the gate stop or matrix cancellation.

| Endpoint SHA-256 | Observed realizations |
| --- | --- |
| 7650e16345d3 | PC-M2 |
| a7ee6e5963f5 | core, port-0 |
| 99da54c6cce4 | port-1 |
| 9b7a072b94b5 | port-2 |

| Port realization | Attempts | Accepted | S | E | JVPs |
| --- | --- | --- | --- | --- | --- |
| port-0 | 16088 | 8039 | 8045 | 4 | 4172682 |
| port-1 | 15563 | 7786 | 7773 | 4 | 4089559 |
| port-2 | 15409 | 7712 | 7693 | 4 | 3867037 |

### 64-42-bdf2-1e-06-K0

| Realization | Status | Accepted | Rejected | Final time | Endpoint SHA-256 | Seconds |
| --- | --- | --- | --- | --- | --- | --- |
| core | 0 | 12982 | 7717 | 100.0 | 93dc14b7ff83 | 783.19912 |
| port-0 | 0 | 12982 | 7717 | 100.0 | 93dc14b7ff83 | 860.16867 |
| port-1 | 0 | 13333 | 8095 | 100.0 | d11318db72a6 | 858.28038 |

Run 1 and run 2 at dt₀ = 0.01 agree in all five fields: True.

Completed endpoints and work before the gate stop or matrix cancellation.

| Endpoint SHA-256 | Observed realizations |
| --- | --- |
| 93dc14b7ff83 | core, port-0 |
| d11318db72a6 | port-1 |

| Port realization | Attempts | Accepted | S | E | JVPs |
| --- | --- | --- | --- | --- | --- |
| port-0 | 20699 | 12982 | 7712 | 5 | 4069344 |
| port-1 | 21428 | 13333 | 8090 | 5 | 4068464 |

### 64-42-cn-0.0001-K0

| Realization | Status | Accepted | Rejected | Final time | Endpoint SHA-256 | Seconds |
| --- | --- | --- | --- | --- | --- | --- |
| core | 0 | 6050 | 5908 | 100.0 | 982fa2e150bc | 745.37747 |
| port-0 | 0 | 6050 | 5908 | 100.0 | 982fa2e150bc | 799.86272 |
| port-1 | 0 | 6179 | 6049 | 100.0 | dab280e9efd1 | 879.31914 |

Run 1 and run 2 at dt₀ = 0.01 agree in all five fields: True.

Completed endpoints and work before the gate stop or matrix cancellation.

| Endpoint SHA-256 | Observed realizations |
| --- | --- |
| 982fa2e150bc | core, port-0 |
| dab280e9efd1 | port-1 |

| Port realization | Attempts | Accepted | S | E | JVPs |
| --- | --- | --- | --- | --- | --- |
| port-0 | 11958 | 6050 | 5904 | 4 | 3877580 |
| port-1 | 12228 | 6179 | 6045 | 4 | 4284730 |

### 64-42-cn-1e-06-K0

| Realization | Status | Accepted | Rejected | Final time | Endpoint SHA-256 | Seconds |
| --- | --- | --- | --- | --- | --- | --- |
| core | 0 | 11511 | 6138 | 100.0 | 5385f0970613 | 681.87184 |
| port-0 | 0 | 11511 | 6138 | 100.0 | 5385f0970613 | 734.72967 |
| port-1 | 0 | 10483 | 5029 | 100.0 | 043aeca54dc9 | 616.7137 |
| port-2 | 0 | 10850 | 5424 | 100.0 | 35365e22c9b8 | 668.1249 |

Run 1 and run 2 at dt₀ = 0.01 agree in all five fields: True.

Lowering SHA-256 values: `649473773a60c3b623ab3a7c803ae0ee7c06b01e280eeca0a214c92580446f42`, `649473773a60c3b623ab3a7c803ae0ee7c06b01e280eeca0a214c92580446f42`, `649473773a60c3b623ab3a7c803ae0ee7c06b01e280eeca0a214c92580446f42`.

Completed endpoints and work before the gate stop or matrix cancellation.

| Endpoint SHA-256 | Observed realizations |
| --- | --- |
| 5385f0970613 | core, port-0 |
| 043aeca54dc9 | port-1 |
| 35365e22c9b8 | port-2 |

| Port realization | Attempts | Accepted | S | E | JVPs |
| --- | --- | --- | --- | --- | --- |
| port-0 | 17649 | 11511 | 6133 | 5 | 4539716 |
| port-1 | 15512 | 10483 | 5024 | 5 | 3933884 |
| port-2 | 16274 | 10850 | 5419 | 5 | 4198472 |

## A4 revision 1 S0.1c″ fidelity and realisation spread

[Hosted S0.1c″ and analysis](https://github.com/GVourvachakis/moljax/actions/runs/50713343962)

| Cell | Runner CPU | Safety | kI | Order | Minimum factor | G2 | G4 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 64-42-bdf2-0.0001-K0 | Intel(R) Xeon(R) 6975P-C | 0.9 | 0.7 | 2 | 0.2 | n/a | Pass |
| 64-42-bdf2-1e-06-K0 | AMD EPYC 7763 64-Core Processor | 0.9 | 0.7 | 2 | 0.2 | n/a | Pass |
| 64-42-cn-0.0001-K0 | AMD EPYC 7763 64-Core Processor | 0.9 | 0.7 | 2 | 0.2 | Pass | Pass |
| 64-42-cn-1e-06-K0 | AMD EPYC 7763 64-Core Processor | 0.9 | 0.7 | 2 | 0.2 | n/a | Pass |

### 64-42-bdf2-0.0001-K0

The three calls used lowering SHA-256 `59bf3182ca3051dbe79c574c698781e7aa0d93acd75706fd8f9ffb5980f52f45`.

| Environment | CPU | Python | JAX | jaxlib | NumPy | SciPy |
| --- | --- | --- | --- | --- | --- | --- |
| Frozen D1 | AMD EPYC 7763 64-Core Processor | 3.12.3 | 0.11.2 | 0.11.2 | 2.5.4 | 1.18.1 |
| Run 3 | Intel(R) Xeon(R) 6975P-C | 3.12.3 | 0.11.2 | 0.11.2 | 2.5.4 | 1.18.1 |

| Run | Status | Accepted | Rejected | Final time | Endpoint SHA-256 prefix | Seconds |
| --- | --- | --- | --- | --- | --- | --- |
| K1-core | 0 | 1369 | 824 | 100 | a390da45dee9 | 329.51996 |
| K1-port | 0 | 1369 | 824 | 100 | a390da45dee9 | 340.83126 |
| PC-M2 | 0 | 7579 | 7554 | 100 | 7650e16345d3 | 726.1384 |
| core | 0 | 8039 | 8049 | 100 | a7ee6e5963f5 | 785.96071 |
| port-0 | 0 | 8039 | 8049 | 100 | a7ee6e5963f5 | 836.46705 |
| port-1 | 0 | 7786 | 7777 | 100 | 99da54c6cce4 | 819.62469 |
| port-2 | 0 | 7712 | 7697 | 100 | 9b7a072b94b5 | 767.31766 |

| Five-field comparison | Result |
| --- | --- |
| Run 1 against nominal run 2 | Equal |
| K1 moljax against K1 port | Equal |

#### Run 3 against frozen D1

Different realisation beginning at attempt 46.

| Field | Run 3 | Frozen D1 |
| --- | --- | --- |
| h | 0.0006301912578592751 | 0.0006301912578592752 |

#### Run 3 against nominal run 2

Different realisation beginning at attempt 14.

| Field | Run 3 | Nominal run 2 |
| --- | --- | --- |
| h | 4.3004069475856727e-7 | 4.300406947585674e-7 |

| Endpoint SHA-256 prefix | Runs that share the endpoint |
| --- | --- |
| 7650e16345d3 | PC-M2 |
| 99da54c6cce4 | port-1 |
| 9b7a072b94b5 | port-2 |
| a390da45dee9 | K1-core, K1-port |
| a7ee6e5963f5 | core, port-0 |

#### Three calls to one executable

| Run | Attempts | Accepted | S | E | JVPs | S_aux share | S_pri share | S_both share | Gap-1 share | Median anchor ratio | Endpoint u | Endpoint v |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| port-0 | 16088 | 8039 | 8045 | 4 | 4172682 | 0.95152268 | 0.00049720323 | 0.047980112 | 0.95885635 | 1.125 | 0 | 0 |
| port-1 | 15563 | 7786 | 7773 | 4 | 4089559 | 0.95046957 | 0.0010292037 | 0.048501222 | 0.95901284 | 1.125 | 3.4694293e-11 | 1.6075411e-11 |
| port-2 | 15409 | 7712 | 7693 | 4 | 3867037 | 0.95528402 | 0.0001299883 | 0.044585987 | 0.95749963 | 1.125 | 8.9633829e-12 | 4.5951279e-12 |

#### All distinct K0 endpoint groups

| Run | Attempts | Accepted | S | E | JVPs | S_aux share | S_pri share | S_both share | Gap-1 share | Median anchor ratio | Endpoint u | Endpoint v |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PC-M2 | 15133 | 7579 | 7550 | 4 | 3814702 | 0.95298013 | 0 | 0.047019868 | 0.95961396 | 1.125 | 4.1590897e-11 | 2.0235798e-11 |
| port-1 | 15563 | 7786 | 7773 | 4 | 4089559 | 0.95046957 | 0.0010292037 | 0.048501222 | 0.95901284 | 1.125 | 3.4694293e-11 | 1.6075411e-11 |
| port-2 | 15409 | 7712 | 7693 | 4 | 3867037 | 0.95528402 | 0.0001299883 | 0.044585987 | 0.95749963 | 1.125 | 8.9633829e-12 | 4.5951279e-12 |
| core | — | — | — | — | — | — | — | — | — | — | 0 | 0 |
| port-0 | 16088 | 8039 | 8045 | 4 | 4172682 | 0.95152268 | 0.00049720323 | 0.047980112 | 0.95885635 | 1.125 | 0 | 0 |

### 64-42-bdf2-1e-06-K0

The three calls used lowering SHA-256 `0869f0eeaedc74e28c03edc4272bd89e65c9d9f05aa1d1731192e858eb4c5336`.

| Environment | CPU | Python | JAX | jaxlib | NumPy | SciPy |
| --- | --- | --- | --- | --- | --- | --- |
| Frozen D1 | AMD EPYC 7763 64-Core Processor | 3.12.3 | 0.11.2 | 0.11.2 | 2.5.4 | 1.18.1 |
| Run 3 | AMD EPYC 7763 64-Core Processor | 3.12.3 | 0.11.2 | 0.11.2 | 2.5.4 | 1.18.1 |

| Run | Status | Accepted | Rejected | Final time | Endpoint SHA-256 prefix | Seconds |
| --- | --- | --- | --- | --- | --- | --- |
| K1-core | 0 | 6745 | 964 | 100 | 5851fe3ec03c | 273.44063 |
| K1-port | 0 | 6745 | 964 | 100 | 5851fe3ec03c | 316.58826 |
| PC-M2 | 0 | 13032 | 7770 | 100 | fe6e3fa00c5e | 974.7005 |
| core | 0 | 13031 | 7770 | 100 | 939b722dc8d2 | 978.09493 |
| port-0 | 0 | 13031 | 7770 | 100 | 939b722dc8d2 | 1089.3266 |
| port-1 | 0 | 13058 | 7798 | 100 | ea2a076133d7 | 1079.1157 |
| port-2 | 0 | 13015 | 7752 | 100 | 0d1e2c654297 | 1091.9891 |

| Five-field comparison | Result |
| --- | --- |
| Run 1 against nominal run 2 | Equal |
| K1 moljax against K1 port | Equal |

#### Run 3 against frozen D1

Same trajectory with 0 differing rows. Of those, 0 were accepted and 0 had both solves converged in both streams.

| Field | Differing rows | Maximum relative difference |
| --- | --- | --- |
| auxiliary.final_res_norm | 0 | 0 |
| error_ratio | 0 | 0 |
| h | 0 | 0 |
| h_prev | 0 | 0 |
| h_rho | 0 | 0 |
| primary.final_res_norm | 0 | 0 |
| raw_error_ratio | 0 | 0 |
| t | 0 | 0 |

#### Run 3 against nominal run 2

Different realisation beginning at attempt 65.

| Field | Run 3 | Nominal run 2 |
| --- | --- | --- |
| h | 3.083203869035189e-8 | 3.0832038690351876e-8 |

| Endpoint SHA-256 prefix | Runs that share the endpoint |
| --- | --- |
| 0d1e2c654297 | port-2 |
| 5851fe3ec03c | K1-core, K1-port |
| 939b722dc8d2 | core, port-0 |
| ea2a076133d7 | port-1 |
| fe6e3fa00c5e | PC-M2 |

#### Three calls to one executable

| Run | Attempts | Accepted | S | E | JVPs | S_aux share | S_pri share | S_both share | Gap-1 share | Median anchor ratio | Endpoint u | Endpoint v |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| port-0 | 20801 | 13031 | 7765 | 5 | 4089130 | 0.95556986 | 0.000128783 | 0.044301352 | 0.95337691 | 1.125 | 0 | 0 |
| port-1 | 20856 | 13058 | 7793 | 5 | 4074759 | 0.96099063 | 0.00051328115 | 0.038496086 | 0.96152742 | 1.125 | 2.1945608e-11 | 1.1586268e-11 |
| port-2 | 20767 | 13015 | 7747 | 5 | 4116072 | 0.95417581 | 0.0005163289 | 0.045307861 | 0.95797101 | 1.125 | 3.8097416e-11 | 2.0661336e-11 |

#### All distinct K0 endpoint groups

| Run | Attempts | Accepted | S | E | JVPs | S_aux share | S_pri share | S_both share | Gap-1 share | Median anchor ratio | Endpoint u | Endpoint v |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| port-2 | 20767 | 13015 | 7747 | 5 | 4116072 | 0.95417581 | 0.0005163289 | 0.045307861 | 0.95797101 | 1.125 | 3.8097416e-11 | 2.0661336e-11 |
| core | — | — | — | — | — | — | — | — | — | — | 0 | 0 |
| port-0 | 20801 | 13031 | 7765 | 5 | 4089130 | 0.95556986 | 0.000128783 | 0.044301352 | 0.95337691 | 1.125 | 0 | 0 |
| port-1 | 20856 | 13058 | 7793 | 5 | 4074759 | 0.96099063 | 0.00051328115 | 0.038496086 | 0.96152742 | 1.125 | 2.1945608e-11 | 1.1586268e-11 |
| PC-M2 | 20802 | 13032 | 7765 | 5 | 3938296 | 0.96316806 | 0 | 0.036831938 | 0.96167699 | 1.125 | 2.7800445e-11 | 1.4251941e-11 |

### 64-42-cn-0.0001-K0

The three calls used lowering SHA-256 `6367fd8dd9e792d605120eea4cde213b459c590ef3aa5e1bc1560de4bbc35dbd`.

S0.6 recorded the same stream SHA-256 on both calls, `a2b2f9b4b8d0f6924826685e979d4859fac0d7ab9c3eec0c8f322daac094683a`.

| Environment | CPU | Python | JAX | jaxlib | NumPy | SciPy |
| --- | --- | --- | --- | --- | --- | --- |
| Frozen D1 | AMD EPYC 9V74 80-Core Processor | 3.12.3 | 0.11.2 | 0.11.2 | 2.5.4 | 1.18.1 |
| Run 3 | AMD EPYC 7763 64-Core Processor | 3.12.3 | 0.11.2 | 0.11.2 | 2.5.4 | 1.18.1 |

| Run | Status | Accepted | Rejected | Final time | Endpoint SHA-256 prefix | Seconds |
| --- | --- | --- | --- | --- | --- | --- |
| K1-core | 0 | 1559 | 1054 | 100 | c2d974312322 | 421.88831 |
| K1-port | 0 | 1559 | 1054 | 100 | c2d974312322 | 446.25481 |
| PC-M2 | 0 | 6360 | 6244 | 100 | 6f95342fe3fd | 987.2521 |
| core | 0 | 5802 | 5642 | 100 | 0a49a14c10fd | 985.87303 |
| port-0 | 0 | 5802 | 5642 | 100 | 0a49a14c10fd | 1094.477 |
| port-1 | 0 | 5924 | 5773 | 100 | 40e9bc70b471 | 978.3487 |
| port-2 | 0 | 5504 | 5319 | 100 | 67a9b7dcae5f | 1021.7408 |
| repeat | 0 | 5802 | 5642 | 100 | 0a49a14c10fd | 1100.5372 |

| Five-field comparison | Result |
| --- | --- |
| Run 1 against nominal run 2 | Equal |
| K1 moljax against K1 port | Equal |

#### Run 3 against frozen D1

Different realisation beginning at attempt 57.

| Field | Run 3 | Frozen D1 |
| --- | --- | --- |
| h | 0.0002599585110873461 | 0.0002599585110873462 |

#### Run 3 against nominal run 2

Different realisation beginning at attempt 13.

| Field | Run 3 | Nominal run 2 |
| --- | --- | --- |
| h | 4.1291101297286427e-7 | 4.129110129728643e-7 |

| Endpoint SHA-256 prefix | Runs that share the endpoint |
| --- | --- |
| 0a49a14c10fd | core, port-0, repeat |
| 40e9bc70b471 | port-1 |
| 67a9b7dcae5f | port-2 |
| 6f95342fe3fd | PC-M2 |
| c2d974312322 | K1-core, K1-port |

#### Three calls to one executable

| Run | Attempts | Accepted | S | E | JVPs | S_aux share | S_pri share | S_both share | Gap-1 share | Median anchor ratio | Endpoint u | Endpoint v |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| port-0 | 11444 | 5802 | 5638 | 4 | 4389066 | 0.42568287 | 0 | 0.57431713 | 0.99268668 | 1.125 | 0 | 0 |
| port-1 | 11697 | 5924 | 5769 | 4 | 3991500 | 0.42503033 | 0.0005200208 | 0.57444964 | 0.99587552 | 1.125 | 1.4096364e-11 | 2.4459417e-11 |
| port-2 | 10823 | 5504 | 5315 | 4 | 4115125 | 0.420508 | 0.0011288805 | 0.57836312 | 0.99388504 | 1.125 | 3.6888019e-12 | 9.2673602e-12 |

#### All distinct K0 endpoint groups

| Run | Attempts | Accepted | S | E | JVPs | S_aux share | S_pri share | S_both share | Gap-1 share | Median anchor ratio | Endpoint u | Endpoint v |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| core | — | — | — | — | — | — | — | — | — | — | 0 | 0 |
| port-0 | 11444 | 5802 | 5638 | 4 | 4389066 | 0.42568287 | 0 | 0.57431713 | 0.99268668 | 1.125 | 0 | 0 |
| port-1 | 11697 | 5924 | 5769 | 4 | 3991500 | 0.42503033 | 0.0005200208 | 0.57444964 | 0.99587552 | 1.125 | 1.4096364e-11 | 2.4459417e-11 |
| port-2 | 10823 | 5504 | 5315 | 4 | 4115125 | 0.420508 | 0.0011288805 | 0.57836312 | 0.99388504 | 1.125 | 3.6888019e-12 | 9.2673602e-12 |
| PC-M2 | 12604 | 6360 | 6240 | 4 | 4238293 | 0.43108974 | 0.030608974 | 0.53830128 | 0.99164345 | 1.125 | 1.8993046e-12 | 1.2291605e-11 |

### 64-42-cn-1e-06-K0

The three calls used lowering SHA-256 `649473773a60c3b623ab3a7c803ae0ee7c06b01e280eeca0a214c92580446f42`.

| Environment | CPU | Python | JAX | jaxlib | NumPy | SciPy |
| --- | --- | --- | --- | --- | --- | --- |
| Frozen D1 | AMD EPYC 9V45 96-Core Processor | 3.12.3 | 0.11.2 | 0.11.2 | 2.5.4 | 1.18.1 |
| Run 3 | AMD EPYC 7763 64-Core Processor | 3.12.3 | 0.11.2 | 0.11.2 | 2.5.4 | 1.18.1 |

| Run | Status | Accepted | Rejected | Final time | Endpoint SHA-256 prefix | Seconds |
| --- | --- | --- | --- | --- | --- | --- |
| K1-core | 0 | 6754 | 991 | 100 | 1164d68ef7c0 | 542.16017 |
| K1-port | 0 | 6754 | 991 | 100 | 1164d68ef7c0 | 575.0759 |
| PC-M2 | 0 | 11150 | 5748 | 100 | a5d0519c0569 | 1092.5739 |
| core | 0 | 10663 | 5224 | 100 | b019f1ed192b | 1105.6309 |
| port-0 | 0 | 10663 | 5224 | 100 | b019f1ed192b | 1219.6765 |
| port-1 | 0 | 11167 | 5767 | 100 | e981a26dacd6 | 1167.2946 |
| port-2 | 0 | 11036 | 5626 | 100 | fa3bb916d5d0 | 1182.047 |

| Five-field comparison | Result |
| --- | --- |
| Run 1 against nominal run 2 | Equal |
| K1 moljax against K1 port | Equal |

#### Run 3 against frozen D1

Different realisation beginning at attempt 4,118.

| Field | Run 3 | Frozen D1 |
| --- | --- | --- |
| h | 0.00007963154513839882 | 0.00007963154513839301 |

#### Run 3 against nominal run 2

Different realisation beginning at attempt 13.

| Field | Run 3 | Nominal run 2 |
| --- | --- | --- |
| h | 1.7714441019738045e-8 | 1.7714441019738042e-8 |

| Endpoint SHA-256 prefix | Runs that share the endpoint |
| --- | --- |
| 1164d68ef7c0 | K1-core, K1-port |
| a5d0519c0569 | PC-M2 |
| b019f1ed192b | core, port-0 |
| e981a26dacd6 | port-1 |
| fa3bb916d5d0 | port-2 |

#### Three calls to one executable

| Run | Attempts | Accepted | S | E | JVPs | S_aux share | S_pri share | S_both share | Gap-1 share | Median anchor ratio | Endpoint u | Endpoint v |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| port-0 | 15887 | 10663 | 5219 | 5 | 4368740 | 0.41598007 | 0 | 0.58401993 | 0.98788385 | 1.125 | 0 | 0 |
| port-1 | 16934 | 11167 | 5762 | 5 | 4282123 | 0.42919125 | 0.0003471017 | 0.57046165 | 0.99284504 | 1.125 | 5.2033375e-12 | 8.4113513e-12 |
| port-2 | 16662 | 11036 | 5621 | 5 | 4346351 | 0.42376801 | 0.0048034158 | 0.57142857 | 0.99344136 | 1.125 | 1.9307534e-11 | 1.7434462e-11 |

#### All distinct K0 endpoint groups

| Run | Attempts | Accepted | S | E | JVPs | S_aux share | S_pri share | S_both share | Gap-1 share | Median anchor ratio | Endpoint u | Endpoint v |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PC-M2 | 16898 | 11150 | 5743 | 5 | 4195878 | 0.42782518 | 0.0036566255 | 0.5685182 | 0.9945314 | 1.125 | 5.5186791e-12 | 1.3304222e-11 |
| core | — | — | — | — | — | — | — | — | — | — | 0 | 0 |
| port-0 | 15887 | 10663 | 5219 | 5 | 4368740 | 0.41598007 | 0 | 0.58401993 | 0.98788385 | 1.125 | 0 | 0 |
| port-1 | 16934 | 11167 | 5762 | 5 | 4282123 | 0.42919125 | 0.0003471017 | 0.57046165 | 0.99284504 | 1.125 | 5.2033375e-12 | 8.4113513e-12 |
| port-2 | 16662 | 11036 | 5621 | 5 | 4346351 | 0.42376801 | 0.0048034158 | 0.57142857 | 0.99344136 | 1.125 | 1.9307534e-11 | 1.7434462e-11 |

### Report-only pre-hook comparison

| Port stream | Attempts | Exact matches | Mismatches |
| --- | --- | --- | --- |
| 64-42-bdf2-0.0001-K0/K1-port | 2193 | 2171 | 22 |
| 64-42-bdf2-0.0001-K0/port-0 | 16088 | 16055 | 33 |
| 64-42-bdf2-0.0001-K0/port-1 | 15563 | 15520 | 43 |
| 64-42-bdf2-0.0001-K0/port-2 | 15409 | 15373 | 36 |
| 64-42-bdf2-1e-06-K0/K1-port | 7709 | 7348 | 361 |
| 64-42-bdf2-1e-06-K0/port-0 | 20801 | 20427 | 374 |
| 64-42-bdf2-1e-06-K0/port-1 | 20856 | 20452 | 404 |
| 64-42-bdf2-1e-06-K0/port-2 | 20767 | 20406 | 361 |
| 64-42-cn-0.0001-K0/K1-port | 2613 | 2583 | 30 |
| 64-42-cn-0.0001-K0/port-0 | 11444 | 11406 | 38 |
| 64-42-cn-0.0001-K0/port-1 | 11697 | 11644 | 53 |
| 64-42-cn-0.0001-K0/port-2 | 10823 | 10765 | 58 |
| 64-42-cn-0.0001-K0/repeat | 11444 | 11406 | 38 |
| 64-42-cn-1e-06-K0/K1-port | 7745 | 7386 | 359 |
| 64-42-cn-1e-06-K0/port-0 | 15887 | 15532 | 355 |
| 64-42-cn-1e-06-K0/port-1 | 16934 | 16547 | 387 |
| 64-42-cn-1e-06-K0/port-2 | 16662 | 16266 | 396 |

The hosted analysis records each mismatch. Its JSON has SHA-256 `09c83525d2e7648bec8557831a3b4bc7c61855d88c26058e5b71a1543927dbef`.
