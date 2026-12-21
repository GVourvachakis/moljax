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

## S0.3a, S0.3b and S0.4 under A4 revision 1

[Hosted waves 2, 3a and 3b](https://github.com/GVourvachakis/moljax/actions/runs/50727216354)

### Baseline budget and extra seeds

| Stage | Cell | Status | Core status | Final time | Wall seconds | Attempts | Accepted | S | E | JVPs | Residual evaluations | Solve termination shares | Runner CPU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S0.3a | 64-42-cn-0.0001-K0 | complete | 0 | 100 | 784.37954 | 11958 | 6050 | 5904 | 4 | 3877580 | 253292 | Newton limit 1.45%, converged 61.34%, stagnation 37.21% | Intel(R) Xeon(R) 6975P-C |
| S0.3a | 64-42-cn-0.0001-K1 | complete | 0 | 100 | 413.82986 | 2891 | 1690 | 1197 | 4 | 1341118 | 79059 | Newton limit 8.77%, converged 67.69%, stagnation 23.54% | AMD EPYC 9V74 80-Core Processor |
| S0.3a | 64-42-cn-1e-06-K0 | complete | 0 | 100 | 914.43841 | 17649 | 11511 | 6133 | 5 | 4539716 | 330595 | Newton limit 1.33%, converged 72.69%, stagnation 25.98% | Intel(R) Xeon(R) 6975P-C |
| S0.3a | 64-42-cn-1e-06-K1 | complete | 0 | 100 | 382.94983 | 7812 | 6783 | 1024 | 5 | 1367445 | 120959 | Newton limit 4.26%, converged 89.56%, stagnation 6.18% | AMD EPYC 9V45 96-Core Processor |
| S0.3a | 64-42-bdf2-0.0001-K0 | complete | 0 | 100 | 1073.9441 | 16023 | 8007 | 8012 | 4 | 4103595 | 237930 | Newton limit 3.12%, converged 73.90%, stagnation 22.98% | AMD EPYC 7763 64-Core Processor |
| S0.3a | 64-42-bdf2-0.0001-K1 | complete | 0 | 100 | 142.83126 | 2193 | 1369 | 820 | 4 | 546908 | 35006 | Newton limit 5.18%, converged 81.28%, stagnation 13.54% | AMD EPYC 9V45 96-Core Processor |
| S0.3a | 64-42-bdf2-1e-06-K0 | complete | 0 | 100 | 1057.2707 | 20699 | 12982 | 7712 | 5 | 4069344 | 268862 | Newton limit 2.41%, converged 80.63%, stagnation 16.96% | INTEL(R) XEON(R) PLATINUM 8573C |
| S0.3a | 64-42-bdf2-1e-06-K1 | complete | 0 | 100 | 498.37927 | 7909 | 6840 | 1064 | 5 | 783349 | 82268 | Newton limit 2.05%, converged 93.22%, stagnation 4.73% | Intel(R) Xeon(R) 6975P-C |
| S0.3a | 128-42-cn-0.0001-K0 | complete | 0 | 100 | 5270.3949 | 11118 | 5630 | 5483 | 5 | 4422419 | 259379 | Newton limit 1.61%, converged 61.15%, stagnation 37.24% | Intel(R) Xeon(R) 6975P-C |
| S0.3a | 128-42-cn-0.0001-K1 | complete | 0 | 100 | 1089.3706 | 1674 | 1102 | 567 | 5 | 648086 | 42759 | Newton limit 3.82%, converged 69.89%, stagnation 26.28% | Intel(R) Xeon(R) 6975P-C |
| S0.3a | 128-42-cn-1e-06-K0 | complete | 0 | 100 | 3448.8844 | 15566 | 10322 | 5238 | 6 | 3731675 | 277432 | Newton limit 0.85%, converged 73.45%, stagnation 25.70% | AMD EPYC 7763 64-Core Processor |
| S0.3a | 128-42-cn-1e-06-K1 | complete | 0 | 100 | 2170.6334 | 7555 | 6474 | 1075 | 6 | 1276853 | 116112 | Newton limit 3.19%, converged 88.80%, stagnation 8.01% | Intel(R) Xeon(R) 6975P-C |
| S0.3a | 128-42-bdf2-0.0001-K0 | complete | 0 | 100 | 3360.0679 | 10364 | 5269 | 5088 | 7 | 2692156 | 154777 | Newton limit 2.95%, converged 73.96%, stagnation 23.09% | Intel(R) Xeon(R) 6975P-C |
| S0.3a | 128-42-bdf2-0.0001-K1 | complete | 0 | 100 | 662.76224 | 1427 | 988 | 432 | 7 | 346124 | 25714 | Newton limit 5.19%, converged 69.90%, stagnation 24.91% | Intel(R) Xeon(R) 6975P-C |
| S0.3a | 128-42-bdf2-1e-06-K0 | complete | 0 | 100 | 1931.7216 | 14303 | 9720 | 4577 | 6 | 2569796 | 176438 | Newton limit 2.06%, converged 83.29%, stagnation 14.64% | AMD EPYC 9V74 80-Core Processor |
| S0.3a | 128-42-bdf2-1e-06-K1 | complete | 0 | 100 | 434.76197 | 6336 | 5904 | 426 | 6 | 428566 | 61481 | Newton limit 1.15%, converged 93.31%, stagnation 5.54% | AMD EPYC 9V74 80-Core Processor |
| S0.3b | 64-43-cn-0.0001-K0 | complete | 0 | 100 | 680.09868 | 11479 | 5798 | 5677 | 4 | 4240996 | 260162 | Newton limit 1.75%, converged 61.02%, stagnation 37.23% | AMD EPYC 9V45 96-Core Processor |
| S0.3b | 64-43-cn-1e-06-K0 | complete | 0 | 100 | 945.4545 | 15947 | 10476 | 5466 | 5 | 4339216 | 302280 | Newton limit 1.48%, converged 73.02%, stagnation 25.50% | Intel(R) Xeon(R) 6975P-C |
| S0.3b | 64-43-bdf2-0.0001-K0 | complete | 0 | 100 | 1588.3591 | 14752 | 7375 | 7372 | 5 | 3939173 | 227219 | Newton limit 2.80%, converged 73.43%, stagnation 23.77% | Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz |
| S0.3b | 64-43-bdf2-1e-06-K0 | complete | 0 | 100 | 769.58611 | 19181 | 12037 | 7139 | 5 | 3843675 | 254075 | Newton limit 1.90%, converged 80.46%, stagnation 17.64% | Intel(R) Xeon(R) 6975P-C |
| S0.3b | 64-44-cn-0.0001-K0 | complete | 0 | 100 | 793.19714 | 10486 | 5310 | 5172 | 4 | 3886020 | 237814 | Newton limit 1.88%, converged 61.15%, stagnation 36.97% | AMD EPYC 9V74 80-Core Processor |
| S0.3b | 64-44-cn-1e-06-K0 | complete | 0 | 100 | 818.01111 | 15508 | 10146 | 5357 | 5 | 3947501 | 283512 | Newton limit 1.03%, converged 72.78%, stagnation 26.19% | Intel(R) Xeon(R) 6975P-C |
| S0.3b | 64-44-bdf2-0.0001-K0 | complete | 0 | 100 | 766.54694 | 14176 | 7088 | 7084 | 4 | 3634241 | 216358 | Newton limit 2.40%, converged 73.43%, stagnation 24.17% | AMD EPYC 9V74 80-Core Processor |
| S0.3b | 64-44-bdf2-1e-06-K0 | complete | 0 | 100 | 738.08544 | 17783 | 11245 | 6533 | 5 | 3540823 | 235444 | Newton limit 2.00%, converged 80.69%, stagnation 17.31% | Intel(R) Xeon(R) 6975P-C |

### Cross-job repeat of the nominal instrumented K0 runs

| Cell | Same stream | S0.1c″ seconds | Wave 2 seconds | Absolute spread, seconds | S0.1c″ CPU | Wave 2 CPU |
| --- | --- | --- | --- | --- | --- | --- |
| 64-42-cn-0.0001-K0 | No | 1094.477 | 784.37954 | 310.0975 | AMD EPYC 7763 64-Core Processor | Intel(R) Xeon(R) 6975P-C |
| 64-42-cn-1e-06-K0 | No | 1219.6765 | 914.43841 | 305.23805 | AMD EPYC 7763 64-Core Processor | Intel(R) Xeon(R) 6975P-C |
| 64-42-bdf2-0.0001-K0 | No | 836.46705 | 1073.9441 | 237.47704 | Intel(R) Xeon(R) 6975P-C | AMD EPYC 7763 64-Core Processor |
| 64-42-bdf2-1e-06-K0 | No | 1089.3266 | 1057.2707 | 32.055871 | AMD EPYC 7763 64-Core Processor | INTEL(R) XEON(R) PLATINUM 8573C |

### Reference RHS check and timing

| Size | Seed | Spacing | Status | RHS u | RHS v | Segment seconds | Projected minutes | Runner CPU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 64 | 42 | 0.0005 | complete | 1.2563394e-14 | 8.9307146e-15 | 0.6219357 | 1.0365595 | AMD EPYC 9V74 80-Core Processor |
| 64 | 42 | 0.00025 | complete | 1.2563394e-14 | 8.9307146e-15 | 0.90975721 | 1.516262 | AMD EPYC 9V45 96-Core Processor |
| 128 | 42 | 0.0005 | complete | 1.2800521e-14 | 9.2601784e-15 | 3.1632396 | 5.272066 | Intel(R) Xeon(R) 6975P-C |
| 128 | 42 | 0.00025 | complete | 1.2800521e-14 | 9.2601784e-15 | 7.1608949 | 11.934825 | Intel(R) Xeon(R) 6973P-C |
| 64 | 43 | 0.0005 | complete | 1.709455e-14 | 8.3814043e-15 | 0.66394441 | 1.106574 | Intel(R) Xeon(R) 6975P-C |
| 64 | 43 | 0.00025 | complete | 1.709455e-14 | 8.3814043e-15 | 0.87313325 | 1.4552221 | AMD EPYC 9V45 96-Core Processor |
| 64 | 44 | 0.0005 | complete | 1.645123e-14 | 7.2345326e-15 | 0.67605772 | 1.1267629 | Intel(R) Xeon(R) 6975P-C |
| 64 | 44 | 0.00025 | complete | 1.645123e-14 | 7.2345326e-15 | 1.26469 | 2.1078167 | AMD EPYC 9V74 80-Core Processor |

### Reference error indicators

| Size | Seed | Target time | e_ref u | e_ref v |
| --- | --- | --- | --- | --- |
| 64 | 42 | 0.25 | 0.010911091 | 0.005557856 |
| 64 | 42 | 0.5 | 0.0045604531 | 0.0022219991 |
| 64 | 42 | 1 | 0.0023328298 | 0.0011467184 |
| 64 | 42 | 2 | 0.0015503207 | 0.00075985937 |
| 64 | 42 | 5 | 0.001516274 | 0.0007406632 |
| 64 | 42 | 10 | 0.0015162761 | 0.0007406621 |
| 64 | 42 | 20 | 0.0015162761 | 0.0007406621 |
| 64 | 42 | 50 | 0.0015162761 | 0.0007406621 |
| 64 | 42 | 100 | 0.0015162761 | 0.0007406621 |
| 128 | 42 | 0.25 | 0.017511457 | 0.007968621 |
| 128 | 42 | 0.5 | 0.014362029 | 0.0065621373 |
| 128 | 42 | 1 | 0.013950533 | 0.0063932419 |
| 128 | 42 | 2 | 0.013872425 | 0.0063620331 |
| 128 | 42 | 5 | 0.013876527 | 0.006361135 |
| 128 | 42 | 10 | 0.013876528 | 0.0063611351 |
| 128 | 42 | 20 | 0.013876528 | 0.0063611351 |
| 128 | 42 | 50 | 0.013876528 | 0.0063611351 |
| 128 | 42 | 100 | 0.013876528 | 0.0063611351 |
| 64 | 43 | 0.25 | 0.011711759 | 0.0054399509 |
| 64 | 43 | 0.5 | 0.012594865 | 0.0057755555 |
| 64 | 43 | 1 | 0.012081159 | 0.0054476339 |
| 64 | 43 | 2 | 0.010925061 | 0.0049960634 |
| 64 | 43 | 5 | 0.0109211 | 0.0050008771 |
| 64 | 43 | 10 | 0.010921098 | 0.0050008786 |
| 64 | 43 | 20 | 0.010921098 | 0.0050008786 |
| 64 | 43 | 50 | 0.010921098 | 0.0050008786 |
| 64 | 43 | 100 | 0.010921098 | 0.0050008786 |
| 64 | 44 | 0.25 | 0.011208072 | 0.0050885393 |
| 64 | 44 | 0.5 | 0.0091330643 | 0.0041740418 |
| 64 | 44 | 1 | 0.0085411185 | 0.0039113375 |
| 64 | 44 | 2 | 0.0084809302 | 0.0038837688 |
| 64 | 44 | 5 | 0.008479357 | 0.0038829205 |
| 64 | 44 | 10 | 0.0084793571 | 0.0038829205 |
| 64 | 44 | 20 | 0.0084793571 | 0.0038829205 |
| 64 | 44 | 50 | 0.0084793571 | 0.0038829205 |
| 64 | 44 | 100 | 0.0084793571 | 0.0038829205 |

### Baseline snapshot and endpoint errors

| Cell | Target time | Actual time | Relative ∞ error u | Relative ∞ error v |
| --- | --- | --- | --- | --- |
| 64-42-bdf2-1e-06-K0 | 0.25 | 0.2503702 | 0.0014668401 | 0.00071052227 |
| 64-42-bdf2-1e-06-K1 | 0.25 | 0.2503702 | 0.0014668401 | 0.00071052227 |
| 64-42-cn-1e-06-K0 | 0.25 | 0.25034016 | 0.0014817413 | 0.00071817584 |
| 64-42-cn-1e-06-K1 | 0.25 | 0.25034016 | 0.0014817413 | 0.00071817584 |
| 64-42-bdf2-0.0001-K0 | 0.25 | 0.25056809 | 0.0029043346 | 0.0013611567 |
| 64-42-bdf2-0.0001-K1 | 0.25 | 0.25056809 | 0.0029043346 | 0.0013611567 |
| 64-42-cn-0.0001-K0 | 0.25 | 0.25157815 | 0.0015022478 | 0.00070285553 |
| 64-42-cn-0.0001-K1 | 0.25 | 0.25157815 | 0.0015022478 | 0.00070285553 |
| 64-42-cn-1e-06-K0 | 0.5 | 0.50008737 | 0.001590052 | 0.00077294348 |
| 64-42-cn-1e-06-K1 | 0.5 | 0.50008737 | 0.001590052 | 0.00077294348 |
| 64-42-bdf2-1e-06-K0 | 0.5 | 0.5006348 | 0.001583935 | 0.00076936605 |
| 64-42-bdf2-1e-06-K1 | 0.5 | 0.5006348 | 0.001583935 | 0.00076936605 |
| 64-42-cn-0.0001-K0 | 0.5 | 0.50647074 | 0.0014499632 | 0.00069416256 |
| 64-42-cn-0.0001-K1 | 0.5 | 0.50647074 | 0.0014499632 | 0.00069416256 |
| 64-42-bdf2-0.0001-K0 | 0.5 | 0.50930995 | 0.0018195525 | 0.00085661212 |
| 64-42-bdf2-0.0001-K1 | 0.5 | 0.50930995 | 0.0018195525 | 0.00085661212 |
| 64-42-bdf2-1e-06-K0 | 1 | 1.0001967 | 0.0013171307 | 0.00064534344 |
| 64-42-bdf2-1e-06-K1 | 1 | 1.0001967 | 0.0013171307 | 0.00064534344 |
| 64-42-cn-1e-06-K0 | 1 | 1.0025023 | 0.0013173258 | 0.00064536161 |
| 64-42-cn-1e-06-K1 | 1 | 1.0025022 | 0.0013173258 | 0.00064536159 |
| 64-42-bdf2-0.0001-K0 | 1 | 1.003781 | 0.0015194921 | 0.00069820316 |
| 64-42-bdf2-0.0001-K1 | 1 | 1.003781 | 0.0015194922 | 0.00069820318 |
| 64-42-cn-0.0001-K0 | 1 | 1.0061899 | 0.0013293063 | 0.00064279236 |
| 64-42-cn-0.0001-K1 | 1 | 1.0061899 | 0.0013293063 | 0.00064279236 |
| 64-42-cn-0.0001-K0 | 2 | 2.0009801 | 0.0012514961 | 0.00059827231 |
| 64-42-bdf2-0.0001-K0 | 2 | 2.0039925 | 0.0015169943 | 0.00069841634 |
| 64-42-cn-1e-06-K0 | 2 | 2.0044201 | 0.0011894445 | 0.00057613904 |
| 64-42-cn-1e-06-K1 | 2 | 2.00442 | 0.0011894445 | 0.00057613904 |
| 64-42-bdf2-0.0001-K1 | 2 | 2.0063361 | 0.0015326265 | 0.00070922733 |
| 64-42-bdf2-1e-06-K0 | 2 | 2.0079469 | 0.0011904268 | 0.00057622859 |
| 64-42-bdf2-1e-06-K1 | 2 | 2.0079469 | 0.0011904268 | 0.00057622859 |
| 64-42-cn-0.0001-K1 | 2 | 2.1137124 | 0.0012475121 | 0.0005953121 |
| 64-42-bdf2-1e-06-K0 | 5 | 5.0008521 | 0.0011833164 | 0.00057243494 |
| 64-42-cn-1e-06-K0 | 5 | 5.0037347 | 0.0011819758 | 0.00057212479 |
| 64-42-cn-0.0001-K0 | 5 | 5.0053288 | 0.0012457879 | 0.00059522261 |
| 64-42-bdf2-0.0001-K0 | 5 | 5.0073449 | 0.001517281 | 0.00069857072 |
| 64-42-bdf2-0.0001-K1 | 5 | 5.0225005 | 0.0015172753 | 0.00069856735 |
| 64-42-cn-1e-06-K1 | 5 | 5.066197 | 0.0011819743 | 0.00057212574 |
| 64-42-cn-0.0001-K1 | 5 | 5.136016 | 0.0012457847 | 0.00059522086 |
| 64-42-bdf2-1e-06-K1 | 5 | 5.7425847 | 0.0011832615 | 0.00057246816 |
| 64-42-cn-1e-06-K0 | 10 | 10.000709 | 0.0011819754 | 0.00057212506 |
| 64-42-bdf2-0.0001-K0 | 10 | 10.004804 | 0.0015172811 | 0.00069857075 |
| 64-42-bdf2-1e-06-K0 | 10 | 10.008544 | 0.0011833162 | 0.00057243504 |
| 64-42-cn-0.0001-K0 | 10 | 10.017236 | 0.0012457875 | 0.0005952224 |
| 64-42-cn-0.0001-K1 | 10 | 10.034161 | 0.0012457875 | 0.0005952224 |
| 64-42-bdf2-1e-06-K1 | 10 | 10.062386 | 0.0011833162 | 0.00057243504 |
| 64-42-cn-1e-06-K1 | 10 | 10.088592 | 0.0011819754 | 0.00057212506 |
| 64-42-bdf2-0.0001-K1 | 10 | 10.1975 | 0.0015172811 | 0.00069857075 |
| 64-42-cn-1e-06-K0 | 20 | 20.004266 | 0.0011819754 | 0.00057212506 |
| 64-42-bdf2-1e-06-K0 | 20 | 20.00497 | 0.0011833162 | 0.00057243504 |
| 64-42-bdf2-0.0001-K0 | 20 | 20.005722 | 0.0015172811 | 0.00069857075 |
| 64-42-cn-0.0001-K0 | 20 | 20.026014 | 0.0012457875 | 0.0005952224 |
| 64-42-bdf2-1e-06-K1 | 20 | 20.041019 | 0.0011833162 | 0.00057243504 |
| 64-42-cn-0.0001-K1 | 20 | 20.056826 | 0.0012457875 | 0.0005952224 |
| 64-42-bdf2-0.0001-K1 | 20 | 20.0975 | 0.0015172811 | 0.00069857075 |
| 64-42-cn-1e-06-K1 | 20 | 20.101807 | 0.0011819754 | 0.00057212506 |
| 64-42-cn-0.0001-K0 | 50 | 50.00017 | 0.0012457875 | 0.0005952224 |
| 64-42-cn-1e-06-K1 | 50 | 50.003538 | 0.0011819754 | 0.00057212506 |
| 64-42-cn-0.0001-K1 | 50 | 50.003807 | 0.0012457875 | 0.0005952224 |
| 64-42-bdf2-1e-06-K0 | 50 | 50.004467 | 0.0011833162 | 0.00057243504 |
| 64-42-cn-1e-06-K0 | 50 | 50.008203 | 0.0011819754 | 0.00057212506 |
| 64-42-bdf2-0.0001-K1 | 50 | 50.013502 | 0.0015172811 | 0.00069857075 |
| 64-42-bdf2-0.0001-K0 | 50 | 50.020832 | 0.0015172811 | 0.00069857075 |
| 64-42-bdf2-1e-06-K1 | 50 | 50.093903 | 0.0011833162 | 0.00057243504 |
| 64-42-bdf2-0.0001-K0 | 100 | 100 | 0.0015172811 | 0.00069857076 |
| 64-42-bdf2-0.0001-K1 | 100 | 100 | 0.0015172811 | 0.00069857075 |
| 64-42-bdf2-1e-06-K0 | 100 | 100 | 0.0011833162 | 0.00057243504 |
| 64-42-bdf2-1e-06-K1 | 100 | 100 | 0.0011833162 | 0.00057243504 |
| 64-42-cn-0.0001-K0 | 100 | 100 | 0.0012457875 | 0.0005952224 |
| 64-42-cn-0.0001-K1 | 100 | 100 | 0.0012457875 | 0.00059522239 |
| 64-42-cn-1e-06-K0 | 100 | 100 | 0.0011819754 | 0.00057212504 |
| 64-42-cn-1e-06-K1 | 100 | 100 | 0.0011819754 | 0.00057212506 |
| 128-42-bdf2-1e-06-K0 | 0.25 | 0.25016168 | 0.0030482397 | 0.0013875527 |
| 128-42-bdf2-1e-06-K1 | 0.25 | 0.25016168 | 0.0030482397 | 0.0013875527 |
| 128-42-cn-1e-06-K0 | 0.25 | 0.25005423 | 0.0030787724 | 0.0014017067 |
| 128-42-cn-1e-06-K1 | 0.25 | 0.25005423 | 0.0030787724 | 0.0014017067 |
| 128-42-cn-0.0001-K0 | 0.25 | 0.25086051 | 0.0022335475 | 0.0010058529 |
| 128-42-cn-0.0001-K1 | 0.25 | 0.25086051 | 0.0022335475 | 0.0010058529 |
| 128-42-bdf2-0.0001-K0 | 0.25 | 0.25405713 | 0.0022998512 | 0.0010902299 |
| 128-42-bdf2-0.0001-K1 | 0.25 | 0.25405713 | 0.0022998512 | 0.0010902299 |
| 128-42-bdf2-0.0001-K0 | 0.5 | 0.50050238 | 0.0015631808 | 0.0007176085 |
| 128-42-bdf2-0.0001-K1 | 0.5 | 0.50050238 | 0.0015631808 | 0.0007176085 |
| 128-42-bdf2-1e-06-K0 | 0.5 | 0.50075227 | 0.0025692213 | 0.0011770306 |
| 128-42-bdf2-1e-06-K1 | 0.5 | 0.50075227 | 0.0025692213 | 0.0011770306 |
| 128-42-cn-1e-06-K0 | 0.5 | 0.50113012 | 0.0025809133 | 0.0011827414 |
| 128-42-cn-1e-06-K1 | 0.5 | 0.50113012 | 0.0025809133 | 0.0011827414 |
| 128-42-cn-0.0001-K0 | 0.5 | 0.50842759 | 0.0021972549 | 0.0010050535 |
| 128-42-cn-0.0001-K1 | 0.5 | 0.50842759 | 0.0021972549 | 0.0010050535 |
| 128-42-bdf2-1e-06-K0 | 1 | 1.0003111 | 0.0024619575 | 0.0011290341 |
| 128-42-bdf2-1e-06-K1 | 1 | 1.0003111 | 0.0024619575 | 0.0011290341 |
| 128-42-cn-1e-06-K0 | 1 | 1.0032222 | 0.0024713764 | 0.0011334078 |
| 128-42-cn-1e-06-K1 | 1 | 1.0032222 | 0.0024713764 | 0.0011334078 |
| 128-42-bdf2-0.0001-K0 | 1 | 1.0090441 | 0.001504996 | 0.00069003372 |
| 128-42-bdf2-0.0001-K1 | 1 | 1.0090441 | 0.001504996 | 0.00069003373 |
| 128-42-cn-0.0001-K1 | 1 | 1.0090144 | 0.0021539377 | 0.00098874506 |
| 128-42-cn-0.0001-K0 | 1 | 1.0112091 | 0.0021541567 | 0.00098886633 |
| 128-42-cn-1e-06-K0 | 2 | 2.0045393 | 0.0024458754 | 0.0011214864 |
| 128-42-cn-1e-06-K1 | 2 | 2.0045394 | 0.0024458754 | 0.0011214864 |
| 128-42-bdf2-0.0001-K0 | 2 | 2.0087695 | 0.0015025691 | 0.00068909106 |
| 128-42-cn-0.0001-K1 | 2 | 2.0126053 | 0.002143075 | 0.00098279708 |
| 128-42-bdf2-1e-06-K0 | 2 | 2.0127921 | 0.0024365306 | 0.0011172306 |
| 128-42-bdf2-1e-06-K1 | 2 | 2.0127921 | 0.0024365306 | 0.0011172306 |
| 128-42-cn-0.0001-K0 | 2 | 2.0159198 | 0.0021405131 | 0.00098244606 |
| 128-42-bdf2-0.0001-K1 | 2 | 2.0793692 | 0.0015072943 | 0.00069208248 |
| 128-42-cn-0.0001-K0 | 5 | 5.0001696 | 0.002141388 | 0.00098195679 |
| 128-42-cn-1e-06-K0 | 5 | 5.0004494 | 0.0024443821 | 0.0011209976 |
| 128-42-bdf2-0.0001-K0 | 5 | 5.0041924 | 0.0015024425 | 0.00068917381 |
| 128-42-bdf2-1e-06-K0 | 5 | 5.0123773 | 0.0024352004 | 0.0011168537 |
| 128-42-cn-1e-06-K1 | 5 | 5.0469725 | 0.0024443817 | 0.0011209978 |
| 128-42-bdf2-1e-06-K1 | 5 | 5.0916559 | 0.0024351949 | 0.0011168564 |
| 128-42-bdf2-0.0001-K1 | 5 | 5.1111224 | 0.0015024423 | 0.00068917392 |
| 128-42-cn-0.0001-K1 | 5 | 5.1907908 | 0.0021413883 | 0.0009819566 |
| 128-42-cn-0.0001-K0 | 10 | 10.002224 | 0.0021413881 | 0.00098195676 |
| 128-42-cn-1e-06-K0 | 10 | 10.002201 | 0.0024443821 | 0.0011209976 |
| 128-42-bdf2-0.0001-K0 | 10 | 10.00617 | 0.0015024425 | 0.00068917381 |
| 128-42-bdf2-1e-06-K0 | 10 | 10.01256 | 0.0024352004 | 0.0011168537 |
| 128-42-cn-1e-06-K1 | 10 | 10.033869 | 0.0024443821 | 0.0011209976 |
| 128-42-bdf2-0.0001-K1 | 10 | 10.061122 | 0.0015024425 | 0.00068917381 |
| 128-42-cn-0.0001-K1 | 10 | 10.073291 | 0.0021413881 | 0.00098195676 |
| 128-42-bdf2-1e-06-K1 | 10 | 10.120406 | 0.0024352004 | 0.0011168537 |
| 128-42-cn-1e-06-K0 | 20 | 20.004943 | 0.0024443821 | 0.0011209976 |
| 128-42-cn-0.0001-K0 | 20 | 20.010675 | 0.0021413881 | 0.00098195676 |
| 128-42-bdf2-1e-06-K0 | 20 | 20.018543 | 0.0024352004 | 0.0011168537 |
| 128-42-bdf2-1e-06-K1 | 20 | 20.020406 | 0.0024352004 | 0.0011168537 |
| 128-42-cn-1e-06-K1 | 20 | 20.031725 | 0.0024443821 | 0.0011209976 |
| 128-42-bdf2-0.0001-K0 | 20 | 20.032849 | 0.0015024425 | 0.00068917381 |
| 128-42-cn-0.0001-K1 | 20 | 20.130791 | 0.0021413881 | 0.00098195676 |
| 128-42-bdf2-0.0001-K1 | 20 | 20.186122 | 0.0015024425 | 0.00068917381 |
| 128-42-cn-0.0001-K0 | 50 | 50.003827 | 0.0021413881 | 0.00098195676 |
| 128-42-cn-1e-06-K0 | 50 | 50.012076 | 0.0024443821 | 0.0011209976 |
| 128-42-bdf2-1e-06-K0 | 50 | 50.023672 | 0.0024352004 | 0.0011168537 |
| 128-42-bdf2-0.0001-K0 | 50 | 50.03853 | 0.0015024425 | 0.00068917381 |
| 128-42-cn-1e-06-K1 | 50 | 50.06231 | 0.0024443821 | 0.0011209976 |
| 128-42-bdf2-0.0001-K1 | 50 | 50.111122 | 0.0015024425 | 0.00068917381 |
| 128-42-cn-0.0001-K1 | 50 | 50.168291 | 0.0021413881 | 0.00098195676 |
| 128-42-bdf2-1e-06-K1 | 50 | 50.170406 | 0.0024352004 | 0.0011168537 |
| 128-42-bdf2-0.0001-K0 | 100 | 100 | 0.0015024425 | 0.00068917381 |
| 128-42-bdf2-0.0001-K1 | 100 | 100 | 0.0015024425 | 0.00068917381 |
| 128-42-bdf2-1e-06-K0 | 100 | 100 | 0.0024352004 | 0.0011168537 |
| 128-42-bdf2-1e-06-K1 | 100 | 100 | 0.0024352004 | 0.0011168537 |
| 128-42-cn-0.0001-K0 | 100 | 100 | 0.002141388 | 0.00098195676 |
| 128-42-cn-0.0001-K1 | 100 | 100 | 0.0021413881 | 0.00098195676 |
| 128-42-cn-1e-06-K0 | 100 | 100 | 0.0024443821 | 0.0011209976 |
| 128-42-cn-1e-06-K1 | 100 | 100 | 0.0024443821 | 0.0011209976 |
| 64-43-bdf2-1e-06-K0 | 0.25 | 0.25020403 | 0.0013011758 | 0.00060139021 |
| 64-43-cn-1e-06-K0 | 0.25 | 0.2503746 | 0.0013015671 | 0.00060170794 |
| 64-43-bdf2-0.0001-K0 | 0.25 | 0.25215474 | 0.0020597566 | 0.0010561443 |
| 64-43-cn-0.0001-K0 | 0.25 | 0.25330756 | 0.0013110107 | 0.00062644048 |
| 64-43-cn-1e-06-K0 | 0.5 | 0.50078199 | 0.0012520833 | 0.00056579154 |
| 64-43-bdf2-1e-06-K0 | 0.5 | 0.50119647 | 0.0012508352 | 0.00056586902 |
| 64-43-bdf2-0.0001-K0 | 0.5 | 0.50221515 | 0.0015335227 | 0.00075193491 |
| 64-43-cn-0.0001-K0 | 0.5 | 0.50745971 | 0.0012152861 | 0.00055706904 |
| 64-43-cn-1e-06-K0 | 1 | 1.000143 | 0.0016428458 | 0.00077189656 |
| 64-43-cn-0.0001-K0 | 1 | 1.0003598 | 0.0016467686 | 0.00078374646 |
| 64-43-bdf2-1e-06-K0 | 1 | 1.0005724 | 0.0016442288 | 0.0007729356 |
| 64-43-bdf2-0.0001-K0 | 1 | 1.0084556 | 0.0015775614 | 0.00076627492 |
| 64-43-cn-0.0001-K0 | 2 | 2.0017511 | 0.0012393896 | 0.00057868667 |
| 64-43-bdf2-1e-06-K0 | 2 | 2.0031833 | 0.0012530723 | 0.00057686809 |
| 64-43-cn-1e-06-K0 | 2 | 2.0052534 | 0.0012535766 | 0.00057728269 |
| 64-43-bdf2-0.0001-K0 | 2 | 2.0283109 | 0.0012690063 | 0.00061925397 |
| 64-43-cn-1e-06-K0 | 5 | 5.0034982 | 0.0012289958 | 0.00056334544 |
| 64-43-bdf2-0.0001-K0 | 5 | 5.0039566 | 0.0012534174 | 0.00060770445 |
| 64-43-bdf2-1e-06-K0 | 5 | 5.0193038 | 0.0012278316 | 0.0005629379 |
| 64-43-cn-0.0001-K0 | 5 | 5.0241998 | 0.0012095316 | 0.00056098928 |
| 64-43-cn-1e-06-K0 | 10 | 10.010293 | 0.0012289975 | 0.00056334444 |
| 64-43-bdf2-1e-06-K0 | 10 | 10.01513 | 0.0012278324 | 0.00056293741 |
| 64-43-cn-0.0001-K0 | 10 | 10.016266 | 0.0012095298 | 0.00056099071 |
| 64-43-bdf2-0.0001-K0 | 10 | 10.069668 | 0.001253418 | 0.00060770477 |
| 64-43-cn-1e-06-K0 | 20 | 20.003875 | 0.0012289975 | 0.00056334444 |
| 64-43-cn-0.0001-K0 | 20 | 20.009748 | 0.0012095298 | 0.0005609907 |
| 64-43-bdf2-1e-06-K0 | 20 | 20.015609 | 0.0012278324 | 0.00056293741 |
| 64-43-bdf2-0.0001-K0 | 20 | 20.043986 | 0.001253418 | 0.00060770477 |
| 64-43-cn-0.0001-K0 | 50 | 50.00957 | 0.0012095298 | 0.00056099071 |
| 64-43-bdf2-1e-06-K0 | 50 | 50.013932 | 0.0012278324 | 0.00056293741 |
| 64-43-cn-1e-06-K0 | 50 | 50.020764 | 0.0012289975 | 0.00056334444 |
| 64-43-bdf2-0.0001-K0 | 50 | 50.072209 | 0.001253418 | 0.00060770477 |
| 64-43-bdf2-0.0001-K0 | 100 | 100 | 0.001253418 | 0.00060770476 |
| 64-43-bdf2-1e-06-K0 | 100 | 100 | 0.0012278324 | 0.00056293742 |
| 64-43-cn-0.0001-K0 | 100 | 100 | 0.0012095298 | 0.0005609907 |
| 64-43-cn-1e-06-K0 | 100 | 100 | 0.0012289975 | 0.00056334444 |
| 64-44-bdf2-1e-06-K0 | 0.25 | 0.25023887 | 0.0033729435 | 0.0016411358 |
| 64-44-cn-0.0001-K0 | 0.25 | 0.25002825 | 0.0038155242 | 0.0019153316 |
| 64-44-cn-1e-06-K0 | 0.25 | 0.25030754 | 0.0033616248 | 0.001635277 |
| 64-44-bdf2-0.0001-K0 | 0.25 | 0.25235004 | 0.0059908628 | 0.0029920939 |
| 64-44-bdf2-1e-06-K0 | 0.5 | 0.50021337 | 0.0023775259 | 0.0011067128 |
| 64-44-cn-1e-06-K0 | 0.5 | 0.50105614 | 0.0023912517 | 0.0011125198 |
| 64-44-bdf2-0.0001-K0 | 0.5 | 0.50938133 | 0.0019633461 | 0.00097716343 |
| 64-44-cn-0.0001-K0 | 0.5 | 0.51006309 | 0.0019579954 | 0.00093990819 |
| 64-44-cn-1e-06-K0 | 1 | 1.0001151 | 0.0020469638 | 0.00094258202 |
| 64-44-bdf2-1e-06-K0 | 1 | 1.0024441 | 0.0020247002 | 0.0009323679 |
| 64-44-cn-0.0001-K0 | 1 | 1.0023145 | 0.0014073354 | 0.00066775047 |
| 64-44-bdf2-0.0001-K0 | 1 | 1.0186665 | 0.00093356557 | 0.000459386 |
| 64-44-bdf2-1e-06-K0 | 2 | 2.0051103 | 0.0019701457 | 0.00090606652 |
| 64-44-cn-1e-06-K0 | 2 | 2.0105591 | 0.0019923367 | 0.0009165076 |
| 64-44-cn-0.0001-K0 | 2 | 2.011846 | 0.0013259074 | 0.00061732925 |
| 64-44-bdf2-0.0001-K0 | 2 | 2.018578 | 0.00079353767 | 0.00038322669 |
| 64-44-cn-0.0001-K0 | 5 | 5.008198 | 0.0013227434 | 0.00061585303 |
| 64-44-cn-1e-06-K0 | 5 | 5.0085002 | 0.0019938011 | 0.0009152467 |
| 64-44-bdf2-0.0001-K0 | 5 | 5.0288706 | 0.00078954101 | 0.00038088347 |
| 64-44-bdf2-1e-06-K0 | 5 | 5.0452334 | 0.0019713058 | 0.00090485312 |
| 64-44-cn-1e-06-K0 | 10 | 10.00102 | 0.0019938012 | 0.00091524663 |
| 64-44-cn-0.0001-K0 | 10 | 10.017361 | 0.0013227432 | 0.00061585314 |
| 64-44-bdf2-1e-06-K0 | 10 | 10.023002 | 0.0019713058 | 0.0009048531 |
| 64-44-bdf2-0.0001-K0 | 10 | 10.02391 | 0.00078954094 | 0.00038088351 |
| 64-44-cn-0.0001-K0 | 20 | 20.004248 | 0.0013227432 | 0.00061585314 |
| 64-44-bdf2-0.0001-K0 | 20 | 20.004659 | 0.00078954094 | 0.00038088352 |
| 64-44-cn-1e-06-K0 | 20 | 20.0062 | 0.0019938012 | 0.00091524663 |
| 64-44-bdf2-1e-06-K0 | 20 | 20.012984 | 0.0019713058 | 0.0009048531 |
| 64-44-cn-1e-06-K0 | 50 | 50.000778 | 0.0019938012 | 0.00091524663 |
| 64-44-bdf2-1e-06-K0 | 50 | 50.008668 | 0.0019713058 | 0.00090485309 |
| 64-44-bdf2-0.0001-K0 | 50 | 50.012109 | 0.00078954095 | 0.00038088352 |
| 64-44-cn-0.0001-K0 | 50 | 50.031841 | 0.0013227432 | 0.00061585313 |
| 64-44-bdf2-0.0001-K0 | 100 | 100 | 0.00078954091 | 0.0003808835 |
| 64-44-bdf2-1e-06-K0 | 100 | 100 | 0.0019713058 | 0.00090485308 |
| 64-44-cn-0.0001-K0 | 100 | 100 | 0.0013227432 | 0.00061585313 |
| 64-44-cn-1e-06-K0 | 100 | 100 | 0.0019938012 | 0.00091524663 |

### Settling curves

| Size | Seed | Spacing | ‖F(u(0))‖ | ‖F(u(0.5))‖ | ‖F(u(50))‖ | ‖F(u(100))‖ | ‖u(0.25)−u(T)‖ | ‖u(50)−u(T)‖ | ‖u(100)−u(T)‖ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 64 | 42 | 0.0005 | 474805.7 | 36.50804 | 4.6464307e-9 | 4.5465684e-9 | 26.319975 | 3.6258142e-14 | 0 |
| 64 | 42 | 0.00025 | 474805.7 | 36.666549 | 4.6486863e-9 | 4.6767021e-9 | 26.279574 | 3.6431855e-14 | 0 |
| 128 | 42 | 0.0005 | 3729450 | 36.327264 | 3.2460112e-8 | 3.2505769e-8 | 27.032215 | 8.9909197e-11 | 0 |
| 128 | 42 | 0.00025 | 3729450 | 36.485948 | 3.3731334e-8 | 3.3719209e-8 | 27.515016 | 6.9485084e-14 | 0 |
| 64 | 43 | 0.0005 | 469975.45 | 38.592004 | 4.622931e-9 | 4.5158852e-9 | 44.636724 | 4.139206e-14 | 0 |
| 64 | 43 | 0.00025 | 469975.45 | 39.273561 | 4.3481741e-9 | 4.4577049e-9 | 44.391268 | 7.400589e-14 | 0 |
| 64 | 44 | 0.0005 | 467263.21 | 18.77907 | 4.3291653e-9 | 4.4311996e-9 | 17.053628 | 2.6217312e-14 | 0 |
| 64 | 44 | 0.00025 | 467263.21 | 19.337485 | 4.1768115e-9 | 4.2305791e-9 | 17.377019 | 8.1130235e-13 | 0 |

### S0.5 shadow manifest

| Field | Defined | Null |
| --- | --- | --- |
| ab2 | 183229 | 316195 |
| bdf2_pred | 258647 | 240777 |
| ee_guard_fallback | 183462 | 315962 |
| ee_raw | 183462 | 315962 |
| incr | 442109 | 57315 |
| pred_guard_fallback | 258647 | 240777 |

| Stream | Field | Defined | Null |
| --- | --- | --- | --- |
| 128-42-bdf2-0.0001-K0/wave-2 | ab2 | 0 | 10364 |
| 128-42-bdf2-0.0001-K0/wave-2 | bdf2_pred | 10049 | 315 |
| 128-42-bdf2-0.0001-K0/wave-2 | ee_guard_fallback | 6 | 10358 |
| 128-42-bdf2-0.0001-K0/wave-2 | ee_raw | 6 | 10358 |
| 128-42-bdf2-0.0001-K0/wave-2 | incr | 10055 | 309 |
| 128-42-bdf2-0.0001-K0/wave-2 | pred_guard_fallback | 10049 | 315 |
| 128-42-bdf2-0.0001-K1/wave-2 | ab2 | 0 | 1427 |
| 128-42-bdf2-0.0001-K1/wave-2 | bdf2_pred | 994 | 433 |
| 128-42-bdf2-0.0001-K1/wave-2 | ee_guard_fallback | 6 | 1421 |
| 128-42-bdf2-0.0001-K1/wave-2 | ee_raw | 6 | 1421 |
| 128-42-bdf2-0.0001-K1/wave-2 | incr | 1000 | 427 |
| 128-42-bdf2-0.0001-K1/wave-2 | pred_guard_fallback | 994 | 433 |
| 128-42-bdf2-1e-06-K0/wave-2 | ab2 | 0 | 14303 |
| 128-42-bdf2-1e-06-K0/wave-2 | bdf2_pred | 14094 | 209 |
| 128-42-bdf2-1e-06-K0/wave-2 | ee_guard_fallback | 7 | 14296 |
| 128-42-bdf2-1e-06-K0/wave-2 | ee_raw | 7 | 14296 |
| 128-42-bdf2-1e-06-K0/wave-2 | incr | 14101 | 202 |
| 128-42-bdf2-1e-06-K0/wave-2 | pred_guard_fallback | 14094 | 209 |
| 128-42-bdf2-1e-06-K1/wave-2 | ab2 | 0 | 6336 |
| 128-42-bdf2-1e-06-K1/wave-2 | bdf2_pred | 5907 | 429 |
| 128-42-bdf2-1e-06-K1/wave-2 | ee_guard_fallback | 7 | 6329 |
| 128-42-bdf2-1e-06-K1/wave-2 | ee_raw | 7 | 6329 |
| 128-42-bdf2-1e-06-K1/wave-2 | incr | 5914 | 422 |
| 128-42-bdf2-1e-06-K1/wave-2 | pred_guard_fallback | 5907 | 429 |
| 128-42-cn-0.0001-K0/wave-2 | ab2 | 7956 | 3162 |
| 128-42-cn-0.0001-K0/wave-2 | bdf2_pred | 0 | 11118 |
| 128-42-cn-0.0001-K0/wave-2 | ee_guard_fallback | 7962 | 3156 |
| 128-42-cn-0.0001-K0/wave-2 | ee_raw | 7962 | 3156 |
| 128-42-cn-0.0001-K0/wave-2 | incr | 7962 | 3156 |
| 128-42-cn-0.0001-K0/wave-2 | pred_guard_fallback | 0 | 11118 |
| 128-42-cn-0.0001-K1/wave-2 | ab2 | 1227 | 447 |
| 128-42-cn-0.0001-K1/wave-2 | bdf2_pred | 0 | 1674 |
| 128-42-cn-0.0001-K1/wave-2 | ee_guard_fallback | 1233 | 441 |
| 128-42-cn-0.0001-K1/wave-2 | ee_raw | 1233 | 441 |
| 128-42-cn-0.0001-K1/wave-2 | incr | 1233 | 441 |
| 128-42-cn-0.0001-K1/wave-2 | pred_guard_fallback | 0 | 1674 |
| 128-42-cn-1e-06-K0/wave-2 | ab2 | 12530 | 3036 |
| 128-42-cn-1e-06-K0/wave-2 | bdf2_pred | 0 | 15566 |
| 128-42-cn-1e-06-K0/wave-2 | ee_guard_fallback | 12537 | 3029 |
| 128-42-cn-1e-06-K0/wave-2 | ee_raw | 12537 | 3029 |
| 128-42-cn-1e-06-K0/wave-2 | incr | 12537 | 3029 |
| 128-42-cn-1e-06-K0/wave-2 | pred_guard_fallback | 0 | 15566 |
| 128-42-cn-1e-06-K1/wave-2 | ab2 | 6930 | 625 |
| 128-42-cn-1e-06-K1/wave-2 | bdf2_pred | 0 | 7555 |
| 128-42-cn-1e-06-K1/wave-2 | ee_guard_fallback | 6937 | 618 |
| 128-42-cn-1e-06-K1/wave-2 | ee_raw | 6937 | 618 |
| 128-42-cn-1e-06-K1/wave-2 | incr | 6937 | 618 |
| 128-42-cn-1e-06-K1/wave-2 | pred_guard_fallback | 0 | 7555 |
| 64-42-bdf2-0.0001-K0/K1-port | ab2 | 0 | 2193 |
| 64-42-bdf2-0.0001-K0/K1-port | bdf2_pred | 2187 | 6 |
| 64-42-bdf2-0.0001-K0/K1-port | ee_guard_fallback | 5 | 2188 |
| 64-42-bdf2-0.0001-K0/K1-port | ee_raw | 5 | 2188 |
| 64-42-bdf2-0.0001-K0/K1-port | incr | 2192 | 1 |
| 64-42-bdf2-0.0001-K0/K1-port | pred_guard_fallback | 2187 | 6 |
| 64-42-bdf2-0.0001-K0/port-0 | ab2 | 0 | 16088 |
| 64-42-bdf2-0.0001-K0/port-0 | bdf2_pred | 15693 | 395 |
| 64-42-bdf2-0.0001-K0/port-0 | ee_guard_fallback | 5 | 16083 |
| 64-42-bdf2-0.0001-K0/port-0 | ee_raw | 5 | 16083 |
| 64-42-bdf2-0.0001-K0/port-0 | incr | 15698 | 390 |
| 64-42-bdf2-0.0001-K0/port-0 | pred_guard_fallback | 15693 | 395 |
| 64-42-bdf2-0.0001-K0/port-1 | ab2 | 0 | 15563 |
| 64-42-bdf2-0.0001-K0/port-1 | bdf2_pred | 15173 | 390 |
| 64-42-bdf2-0.0001-K0/port-1 | ee_guard_fallback | 5 | 15558 |
| 64-42-bdf2-0.0001-K0/port-1 | ee_raw | 5 | 15558 |
| 64-42-bdf2-0.0001-K0/port-1 | incr | 15178 | 385 |
| 64-42-bdf2-0.0001-K0/port-1 | pred_guard_fallback | 15173 | 390 |
| 64-42-bdf2-0.0001-K0/port-2 | ab2 | 0 | 15409 |
| 64-42-bdf2-0.0001-K0/port-2 | bdf2_pred | 15060 | 349 |
| 64-42-bdf2-0.0001-K0/port-2 | ee_guard_fallback | 5 | 15404 |
| 64-42-bdf2-0.0001-K0/port-2 | ee_raw | 5 | 15404 |
| 64-42-bdf2-0.0001-K0/port-2 | incr | 15065 | 344 |
| 64-42-bdf2-0.0001-K0/port-2 | pred_guard_fallback | 15060 | 349 |
| 64-42-bdf2-0.0001-K0/wave-2 | ab2 | 0 | 16023 |
| 64-42-bdf2-0.0001-K0/wave-2 | bdf2_pred | 15663 | 360 |
| 64-42-bdf2-0.0001-K0/wave-2 | ee_guard_fallback | 5 | 16018 |
| 64-42-bdf2-0.0001-K0/wave-2 | ee_raw | 5 | 16018 |
| 64-42-bdf2-0.0001-K0/wave-2 | incr | 15668 | 355 |
| 64-42-bdf2-0.0001-K0/wave-2 | pred_guard_fallback | 15663 | 360 |
| 64-42-bdf2-0.0001-K1/wave-2 | ab2 | 0 | 2193 |
| 64-42-bdf2-0.0001-K1/wave-2 | bdf2_pred | 2187 | 6 |
| 64-42-bdf2-0.0001-K1/wave-2 | ee_guard_fallback | 5 | 2188 |
| 64-42-bdf2-0.0001-K1/wave-2 | ee_raw | 5 | 2188 |
| 64-42-bdf2-0.0001-K1/wave-2 | incr | 2192 | 1 |
| 64-42-bdf2-0.0001-K1/wave-2 | pred_guard_fallback | 2187 | 6 |
| 64-42-bdf2-1e-06-K0/K1-port | ab2 | 0 | 7709 |
| 64-42-bdf2-1e-06-K0/K1-port | bdf2_pred | 7698 | 11 |
| 64-42-bdf2-1e-06-K0/K1-port | ee_guard_fallback | 6 | 7703 |
| 64-42-bdf2-1e-06-K0/K1-port | ee_raw | 6 | 7703 |
| 64-42-bdf2-1e-06-K0/K1-port | incr | 7704 | 5 |
| 64-42-bdf2-1e-06-K0/K1-port | pred_guard_fallback | 7698 | 11 |
| 64-42-bdf2-1e-06-K0/port-0 | ab2 | 0 | 20801 |
| 64-42-bdf2-1e-06-K0/port-0 | bdf2_pred | 20450 | 351 |
| 64-42-bdf2-1e-06-K0/port-0 | ee_guard_fallback | 6 | 20795 |
| 64-42-bdf2-1e-06-K0/port-0 | ee_raw | 6 | 20795 |
| 64-42-bdf2-1e-06-K0/port-0 | incr | 20456 | 345 |
| 64-42-bdf2-1e-06-K0/port-0 | pred_guard_fallback | 20450 | 351 |
| 64-42-bdf2-1e-06-K0/port-1 | ab2 | 0 | 20856 |
| 64-42-bdf2-1e-06-K0/port-1 | bdf2_pred | 20546 | 310 |
| 64-42-bdf2-1e-06-K0/port-1 | ee_guard_fallback | 6 | 20850 |
| 64-42-bdf2-1e-06-K0/port-1 | ee_raw | 6 | 20850 |
| 64-42-bdf2-1e-06-K0/port-1 | incr | 20552 | 304 |
| 64-42-bdf2-1e-06-K0/port-1 | pred_guard_fallback | 20546 | 310 |
| 64-42-bdf2-1e-06-K0/port-2 | ab2 | 0 | 20767 |
| 64-42-bdf2-1e-06-K0/port-2 | bdf2_pred | 20406 | 361 |
| 64-42-bdf2-1e-06-K0/port-2 | ee_guard_fallback | 6 | 20761 |
| 64-42-bdf2-1e-06-K0/port-2 | ee_raw | 6 | 20761 |
| 64-42-bdf2-1e-06-K0/port-2 | incr | 20412 | 355 |
| 64-42-bdf2-1e-06-K0/port-2 | pred_guard_fallback | 20406 | 361 |
| 64-42-bdf2-1e-06-K0/wave-2 | ab2 | 0 | 20699 |
| 64-42-bdf2-1e-06-K0/wave-2 | bdf2_pred | 20387 | 312 |
| 64-42-bdf2-1e-06-K0/wave-2 | ee_guard_fallback | 6 | 20693 |
| 64-42-bdf2-1e-06-K0/wave-2 | ee_raw | 6 | 20693 |
| 64-42-bdf2-1e-06-K0/wave-2 | incr | 20393 | 306 |
| 64-42-bdf2-1e-06-K0/wave-2 | pred_guard_fallback | 20387 | 312 |
| 64-42-bdf2-1e-06-K1/wave-2 | ab2 | 0 | 7909 |
| 64-42-bdf2-1e-06-K1/wave-2 | bdf2_pred | 7895 | 14 |
| 64-42-bdf2-1e-06-K1/wave-2 | ee_guard_fallback | 6 | 7903 |
| 64-42-bdf2-1e-06-K1/wave-2 | ee_raw | 6 | 7903 |
| 64-42-bdf2-1e-06-K1/wave-2 | incr | 7901 | 8 |
| 64-42-bdf2-1e-06-K1/wave-2 | pred_guard_fallback | 7895 | 14 |
| 64-42-cn-0.0001-K0/K1-port | ab2 | 1997 | 616 |
| 64-42-cn-0.0001-K0/K1-port | bdf2_pred | 0 | 2613 |
| 64-42-cn-0.0001-K0/K1-port | ee_guard_fallback | 2002 | 611 |
| 64-42-cn-0.0001-K0/K1-port | ee_raw | 2002 | 611 |
| 64-42-cn-0.0001-K0/K1-port | incr | 2002 | 611 |
| 64-42-cn-0.0001-K0/K1-port | pred_guard_fallback | 0 | 2613 |
| 64-42-cn-0.0001-K0/port-0 | ab2 | 8201 | 3243 |
| 64-42-cn-0.0001-K0/port-0 | bdf2_pred | 0 | 11444 |
| 64-42-cn-0.0001-K0/port-0 | ee_guard_fallback | 8206 | 3238 |
| 64-42-cn-0.0001-K0/port-0 | ee_raw | 8206 | 3238 |
| 64-42-cn-0.0001-K0/port-0 | incr | 8206 | 3238 |
| 64-42-cn-0.0001-K0/port-0 | pred_guard_fallback | 0 | 11444 |
| 64-42-cn-0.0001-K0/port-1 | ab2 | 8375 | 3322 |
| 64-42-cn-0.0001-K0/port-1 | bdf2_pred | 0 | 11697 |
| 64-42-cn-0.0001-K0/port-1 | ee_guard_fallback | 8380 | 3317 |
| 64-42-cn-0.0001-K0/port-1 | ee_raw | 8380 | 3317 |
| 64-42-cn-0.0001-K0/port-1 | incr | 8380 | 3317 |
| 64-42-cn-0.0001-K0/port-1 | pred_guard_fallback | 0 | 11697 |
| 64-42-cn-0.0001-K0/port-2 | ab2 | 7738 | 3085 |
| 64-42-cn-0.0001-K0/port-2 | bdf2_pred | 0 | 10823 |
| 64-42-cn-0.0001-K0/port-2 | ee_guard_fallback | 7743 | 3080 |
| 64-42-cn-0.0001-K0/port-2 | ee_raw | 7743 | 3080 |
| 64-42-cn-0.0001-K0/port-2 | incr | 7743 | 3080 |
| 64-42-cn-0.0001-K0/port-2 | pred_guard_fallback | 0 | 10823 |
| 64-42-cn-0.0001-K0/repeat | ab2 | 8201 | 3243 |
| 64-42-cn-0.0001-K0/repeat | bdf2_pred | 0 | 11444 |
| 64-42-cn-0.0001-K0/repeat | ee_guard_fallback | 8206 | 3238 |
| 64-42-cn-0.0001-K0/repeat | ee_raw | 8206 | 3238 |
| 64-42-cn-0.0001-K0/repeat | incr | 8206 | 3238 |
| 64-42-cn-0.0001-K0/repeat | pred_guard_fallback | 0 | 11444 |
| 64-42-cn-0.0001-K0/wave-2 | ab2 | 8594 | 3364 |
| 64-42-cn-0.0001-K0/wave-2 | bdf2_pred | 0 | 11958 |
| 64-42-cn-0.0001-K0/wave-2 | ee_guard_fallback | 8599 | 3359 |
| 64-42-cn-0.0001-K0/wave-2 | ee_raw | 8599 | 3359 |
| 64-42-cn-0.0001-K0/wave-2 | incr | 8599 | 3359 |
| 64-42-cn-0.0001-K0/wave-2 | pred_guard_fallback | 0 | 11958 |
| 64-42-cn-0.0001-K1/wave-2 | ab2 | 2204 | 687 |
| 64-42-cn-0.0001-K1/wave-2 | bdf2_pred | 0 | 2891 |
| 64-42-cn-0.0001-K1/wave-2 | ee_guard_fallback | 2209 | 682 |
| 64-42-cn-0.0001-K1/wave-2 | ee_raw | 2209 | 682 |
| 64-42-cn-0.0001-K1/wave-2 | incr | 2209 | 682 |
| 64-42-cn-0.0001-K1/wave-2 | pred_guard_fallback | 0 | 2891 |
| 64-42-cn-1e-06-K0/K1-port | ab2 | 7144 | 601 |
| 64-42-cn-1e-06-K0/K1-port | bdf2_pred | 0 | 7745 |
| 64-42-cn-1e-06-K0/K1-port | ee_guard_fallback | 7150 | 595 |
| 64-42-cn-1e-06-K0/K1-port | ee_raw | 7150 | 595 |
| 64-42-cn-1e-06-K0/K1-port | incr | 7150 | 595 |
| 64-42-cn-1e-06-K0/K1-port | pred_guard_fallback | 0 | 7745 |
| 64-42-cn-1e-06-K0/port-0 | ab2 | 12833 | 3054 |
| 64-42-cn-1e-06-K0/port-0 | bdf2_pred | 0 | 15887 |
| 64-42-cn-1e-06-K0/port-0 | ee_guard_fallback | 12839 | 3048 |
| 64-42-cn-1e-06-K0/port-0 | ee_raw | 12839 | 3048 |
| 64-42-cn-1e-06-K0/port-0 | incr | 12839 | 3048 |
| 64-42-cn-1e-06-K0/port-0 | pred_guard_fallback | 0 | 15887 |
| 64-42-cn-1e-06-K0/port-1 | ab2 | 13639 | 3295 |
| 64-42-cn-1e-06-K0/port-1 | bdf2_pred | 0 | 16934 |
| 64-42-cn-1e-06-K0/port-1 | ee_guard_fallback | 13645 | 3289 |
| 64-42-cn-1e-06-K0/port-1 | ee_raw | 13645 | 3289 |
| 64-42-cn-1e-06-K0/port-1 | incr | 13645 | 3289 |
| 64-42-cn-1e-06-K0/port-1 | pred_guard_fallback | 0 | 16934 |
| 64-42-cn-1e-06-K0/port-2 | ab2 | 13417 | 3245 |
| 64-42-cn-1e-06-K0/port-2 | bdf2_pred | 0 | 16662 |
| 64-42-cn-1e-06-K0/port-2 | ee_guard_fallback | 13423 | 3239 |
| 64-42-cn-1e-06-K0/port-2 | ee_raw | 13423 | 3239 |
| 64-42-cn-1e-06-K0/port-2 | incr | 13423 | 3239 |
| 64-42-cn-1e-06-K0/port-2 | pred_guard_fallback | 0 | 16662 |
| 64-42-cn-1e-06-K0/wave-2 | ab2 | 14137 | 3512 |
| 64-42-cn-1e-06-K0/wave-2 | bdf2_pred | 0 | 17649 |
| 64-42-cn-1e-06-K0/wave-2 | ee_guard_fallback | 14143 | 3506 |
| 64-42-cn-1e-06-K0/wave-2 | ee_raw | 14143 | 3506 |
| 64-42-cn-1e-06-K0/wave-2 | incr | 14143 | 3506 |
| 64-42-cn-1e-06-K0/wave-2 | pred_guard_fallback | 0 | 17649 |
| 64-42-cn-1e-06-K1/wave-2 | ab2 | 7199 | 613 |
| 64-42-cn-1e-06-K1/wave-2 | bdf2_pred | 0 | 7812 |
| 64-42-cn-1e-06-K1/wave-2 | ee_guard_fallback | 7205 | 607 |
| 64-42-cn-1e-06-K1/wave-2 | ee_raw | 7205 | 607 |
| 64-42-cn-1e-06-K1/wave-2 | incr | 7205 | 607 |
| 64-42-cn-1e-06-K1/wave-2 | pred_guard_fallback | 0 | 7812 |
| 64-43-bdf2-0.0001-K0/wave-2 | ab2 | 0 | 14752 |
| 64-43-bdf2-0.0001-K0/wave-2 | bdf2_pred | 14278 | 474 |
| 64-43-bdf2-0.0001-K0/wave-2 | ee_guard_fallback | 5 | 14747 |
| 64-43-bdf2-0.0001-K0/wave-2 | ee_raw | 5 | 14747 |
| 64-43-bdf2-0.0001-K0/wave-2 | incr | 14283 | 469 |
| 64-43-bdf2-0.0001-K0/wave-2 | pred_guard_fallback | 14278 | 474 |
| 64-43-bdf2-1e-06-K0/wave-2 | ab2 | 0 | 19181 |
| 64-43-bdf2-1e-06-K0/wave-2 | bdf2_pred | 18818 | 363 |
| 64-43-bdf2-1e-06-K0/wave-2 | ee_guard_fallback | 6 | 19175 |
| 64-43-bdf2-1e-06-K0/wave-2 | ee_raw | 6 | 19175 |
| 64-43-bdf2-1e-06-K0/wave-2 | incr | 18824 | 357 |
| 64-43-bdf2-1e-06-K0/wave-2 | pred_guard_fallback | 18818 | 363 |
| 64-43-cn-0.0001-K0/wave-2 | ab2 | 8203 | 3276 |
| 64-43-cn-0.0001-K0/wave-2 | bdf2_pred | 0 | 11479 |
| 64-43-cn-0.0001-K0/wave-2 | ee_guard_fallback | 8208 | 3271 |
| 64-43-cn-0.0001-K0/wave-2 | ee_raw | 8208 | 3271 |
| 64-43-cn-0.0001-K0/wave-2 | incr | 8208 | 3271 |
| 64-43-cn-0.0001-K0/wave-2 | pred_guard_fallback | 0 | 11479 |
| 64-43-cn-1e-06-K0/wave-2 | ab2 | 12790 | 3157 |
| 64-43-cn-1e-06-K0/wave-2 | bdf2_pred | 0 | 15947 |
| 64-43-cn-1e-06-K0/wave-2 | ee_guard_fallback | 12796 | 3151 |
| 64-43-cn-1e-06-K0/wave-2 | ee_raw | 12796 | 3151 |
| 64-43-cn-1e-06-K0/wave-2 | incr | 12796 | 3151 |
| 64-43-cn-1e-06-K0/wave-2 | pred_guard_fallback | 0 | 15947 |
| 64-44-bdf2-0.0001-K0/wave-2 | ab2 | 0 | 14176 |
| 64-44-bdf2-0.0001-K0/wave-2 | bdf2_pred | 13721 | 455 |
| 64-44-bdf2-0.0001-K0/wave-2 | ee_guard_fallback | 5 | 14171 |
| 64-44-bdf2-0.0001-K0/wave-2 | ee_raw | 5 | 14171 |
| 64-44-bdf2-0.0001-K0/wave-2 | incr | 13726 | 450 |
| 64-44-bdf2-0.0001-K0/wave-2 | pred_guard_fallback | 13721 | 455 |
| 64-44-bdf2-1e-06-K0/wave-2 | ab2 | 0 | 17783 |
| 64-44-bdf2-1e-06-K0/wave-2 | bdf2_pred | 17441 | 342 |
| 64-44-bdf2-1e-06-K0/wave-2 | ee_guard_fallback | 6 | 17777 |
| 64-44-bdf2-1e-06-K0/wave-2 | ee_raw | 6 | 17777 |
| 64-44-bdf2-1e-06-K0/wave-2 | incr | 17447 | 336 |
| 64-44-bdf2-1e-06-K0/wave-2 | pred_guard_fallback | 17441 | 342 |
| 64-44-cn-0.0001-K0/wave-2 | ab2 | 7500 | 2986 |
| 64-44-cn-0.0001-K0/wave-2 | bdf2_pred | 0 | 10486 |
| 64-44-cn-0.0001-K0/wave-2 | ee_guard_fallback | 7505 | 2981 |
| 64-44-cn-0.0001-K0/wave-2 | ee_raw | 7505 | 2981 |
| 64-44-cn-0.0001-K0/wave-2 | incr | 7505 | 2981 |
| 64-44-cn-0.0001-K0/wave-2 | pred_guard_fallback | 0 | 10486 |
| 64-44-cn-1e-06-K0/wave-2 | ab2 | 12414 | 3094 |
| 64-44-cn-1e-06-K0/wave-2 | bdf2_pred | 0 | 15508 |
| 64-44-cn-1e-06-K0/wave-2 | ee_guard_fallback | 12420 | 3088 |
| 64-44-cn-1e-06-K0/wave-2 | ee_raw | 12420 | 3088 |
| 64-44-cn-1e-06-K0/wave-2 | incr | 12420 | 3088 |
| 64-44-cn-1e-06-K0/wave-2 | pred_guard_fallback | 0 | 15508 |
