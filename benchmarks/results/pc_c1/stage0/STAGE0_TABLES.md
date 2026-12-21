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

## S0.7 reference adequacy under A5 revision 1

R-T passed. Metric M is **aligned**. R-ref selected the **reference-free** branch.

### Reference ladder

| N | Seed | Target | Pair | Raw u / v | Aligned u / v | ‖s‖ | Raw p u / v | Aligned p u / v |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 64 | 42 | 0.25 | L0–L1 | 0.0109110913 / 0.00555785598 | 0.0103593151 / 0.00529195264 | 0.0107750387 | 3.30791673 / 3.37194002 | 4.51163522 / 4.52238113 |
| 64 | 42 | 0.25 | L1–L2 | 0.00110175754 / 0.000536849064 | 0.000454143928 / 0.000230273296 | 0.00512087273 | 1.73686561 / 1.75666811 | 2.21606535 / 2.20206076 |
| 64 | 42 | 0.25 | L2–L3 | 0.00033055017 / 0.000158870186 | 9.77442841e-05 / 5.00446017e-05 | 0.00198261436 | 1.30280865 / 1.28814151 | 1.40391974 / 1.42818153 |
| 64 | 42 | 0.25 | L3–L4 | 0.000133983989 / 6.5053875e-05 | 3.69376631e-05 / 1.85965232e-05 | 0.00077920462 | — | — |
| 64 | 42 | 0.5 | L0–L1 | 0.00456045311 / 0.00222199912 | 0.00322730403 / 0.00158406467 | 0.0107558657 | 2.02142021 / 2.00353287 | 2.74880206 / 2.73414146 |
| 64 | 42 | 0.5 | L1–L2 | 0.00112331066 / 0.000554141138 | 0.000480140134 / 0.000238075286 | 0.00511944898 | 1.83640945 / 1.86837497 | 3.26127264 / 3.24145049 |
| 64 | 42 | 0.5 | L2–L3 | 0.000314547002 / 0.000151769144 | 5.00757106e-05 / 2.51733194e-05 | 0.00198252454 | 1.42497364 / 1.41359523 | 2.2594561 / 2.27606553 |
| 64 | 42 | 0.5 | L3–L4 | 0.000117145535 / 5.6970354e-05 | 1.04583473e-05 / 5.19728449e-06 | 0.000779141654 | — | — |
| 64 | 42 | 1 | L0–L1 | 0.00233282983 / 0.0011467184 | 0.000902681114 / 0.000445449375 | 0.0107558265 | 1.44638242 / 1.45269387 | 2.45255413 / 2.45195339 |
| 64 | 42 | 1 | L1–L2 | 0.000856009464 / 0.000418940506 | 0.000164908104 / 8.1411702e-05 | 0.0051194436 | 1.54375232 / 1.55405241 | 2.99119558 / 2.99066519 |
| 64 | 42 | 1 | L2–L3 | 0.000293604571 / 0.000142671084 | 2.07396969e-05 / 1.0242522e-05 | 0.00198252361 | 1.4133855 / 1.42061427 | 5.5063823 / 5.49760323 |
| 64 | 42 | 1 | L3–L4 | 0.000110227861 / 5.32952438e-05 | 4.56263962e-07 / 2.26706217e-07 | 0.000779141273 | — | — |
| 64 | 42 | 2 | L0–L1 | 0.00155032066 / 0.000759859368 | 4.58337751e-05 / 2.25961227e-05 | 0.0107558265 | 1.08852137 / 1.09979788 | 2.20691699 / 2.20677752 |
| 64 | 42 | 2 | L1–L2 | 0.000729027571 / 0.000354536595 | 9.92744336e-06 / 4.89471825e-06 | 0.0051194436 | 1.37333584 / 1.39287076 | 2.74093214 / 2.74076574 |
| 64 | 42 | 2 | L2–L3 | 0.000281402966 / 0.000135009768 | 1.48502795e-06 / 7.32276335e-07 | 0.00198252367 | 1.35275588 / 1.34329388 | 4.32051864 / 4.32150974 |
| 64 | 42 | 2 | L3–L4 | 0.000110181473 / 5.32100221e-05 | 7.43239737e-08 / 3.66244357e-08 | 0.000779141273 | — | — |
| 64 | 42 | 5 | L0–L1 | 0.00151627402 / 0.000740663197 | 2.76073598e-09 / 1.29696288e-09 | 0.0107558265 | 1.06973039 / 1.078113 | 1.88471007 / 1.95409305 |
| 64 | 42 | 5 | L1–L2 | 0.00072236511 / 0.000350813594 | 7.47602269e-10 / 3.34724056e-10 | 0.0051194436 | 1.36523621 / 1.38280445 | 2.31882115 / 2.52903356 |
| 64 | 42 | 5 | L2–L3 | 0.000280401099 / 0.000134527415 | 1.49842803e-10 / 5.79925178e-11 | 0.00198252361 | 1.34822847 / 1.33767171 | 2.36973897 / 3.08911168 |
| 64 | 42 | 5 | L3–L4 | 0.000110134276 / 5.32269386e-05 | 2.89916797e-11 / 6.81485608e-12 | 0.000779141273 | — | — |
| 64 | 43 | 0.25 | L0–L1 | 0.0117117588 / 0.0054399509 | 0.00384581608 / 0.00203708423 | 0.0770182055 | 3.24755976 / 3.22672139 | 3.06324654 / 3.0609862 |
| 64 | 43 | 0.25 | L1–L2 | 0.00123313102 / 0.000581105589 | 0.000460107611 / 0.00024409581 | 0.00769257851 | 2.66713593 / 2.57663041 | 2.11526606 / 2.10891241 |
| 64 | 43 | 0.25 | L2–L3 | 0.000194142807 / 9.74118991e-05 | 0.000106194222 / 5.65867083e-05 | 0.000845077171 | 0.767613144 / 0.703929544 | 0.411301519 / 0.4128773 |
| 64 | 43 | 0.25 | L3–L4 | 0.000114037246 / 5.98009527e-05 | 7.98521827e-05 / 4.25036258e-05 | 0.000266979392 | — | — |
| 64 | 43 | 0.5 | L0–L1 | 0.0125948655 / 0.00577555555 | 0.00514457828 / 0.00264121185 | 0.077018021 | 3.33431922 / 3.32640198 | 3.62238761 / 3.6192709 |
| 64 | 43 | 0.5 | L1–L2 | 0.0012487153 / 0.000575767293 | 0.000417736528 / 0.000214928562 | 0.00769253139 | 2.07005208 / 1.94788621 | 0.96665835 / 0.979056406 |
| 64 | 43 | 0.5 | L2–L3 | 0.000297382675 / 0.000149236417 | 0.00021375156 / 0.000109035718 | 0.000845160451 | 0.81325331 / 0.782762735 | 0.6667348 / 0.667700565 |
| 64 | 43 | 0.5 | L3–L4 | 0.000169239613 / 8.67440613e-05 | 0.000134648686 / 6.86389907e-05 | 0.000267067819 | — | — |
| 64 | 43 | 1 | L0–L1 | 0.012081159 / 0.00544763391 | 0.00346670057 / 0.00171134163 | 0.0770180207 | 3.44597947 / 3.43199577 | 5.36703078 / 5.38768894 |
| 64 | 43 | 1 | L1–L2 | 0.00110857586 / 0.000504747577 | 8.39999599e-05 / 4.08771621e-05 | 0.00769253135 | 1.46105871 / 1.34974899 | -1.91339094 / -1.93061579 |
| 64 | 43 | 1 | L2–L3 | 0.00040266411 / 0.000198042914 | 0.000316422346 / 0.000155831051 | 0.000845160512 | 1.10109304 / 1.09161665 | 1.04957926 / 1.04919799 |
| 64 | 43 | 1 | L3–L4 | 0.000187707181 / 9.29287193e-05 | 0.000152866494 / 7.53032868e-05 | 0.000267067872 | — | — |
| 64 | 43 | 2 | L0–L1 | 0.0109250612 / 0.00499606344 | 2.76043725e-05 / 1.35033607e-05 | 0.0770180207 | 3.31258745 / 3.30530542 | -0.523900264 / -0.535006781 |
| 64 | 43 | 2 | L1–L2 | 0.00109960243 / 0.000505396079 | 3.96905917e-05 / 1.95656805e-05 | 0.00769253135 | 3.06583462 / 2.99099695 | 1.17685705 / 1.17579651 |
| 64 | 43 | 2 | L2–L3 | 0.000131318983 / 6.35699794e-05 | 1.7555706e-05 / 8.66053933e-06 | 0.000845160513 | 1.60493591 / 1.56686857 | 1.53103873 / 1.53081017 |
| 64 | 43 | 2 | L3–L4 | 4.3171154e-05 / 2.14574264e-05 | 6.07476829e-06 / 2.99726512e-06 | 0.000267067872 | — | — |
| 64 | 43 | 5 | L0–L1 | 0.0109210995 / 0.00500087706 | 1.28434188e-08 / 5.92501625e-09 | 0.0770180207 | 3.3271657 / 3.32255736 | 1.64793134 / 1.5788355 |
| 64 | 43 | 5 | L1–L2 | 0.00108815231 / 0.000499869628 | 4.09830127e-09 / 1.98341092e-09 | 0.00769253135 | 3.18849283 / 3.13474401 | 2.03596084 / 2.01719744 |
| 64 | 43 | 5 | L2–L3 | 0.000119359696 / 5.69121214e-05 | 9.99352254e-10 / 4.89977079e-10 | 0.000845160513 | 1.67329438 / 1.6159494 | 2.18617778 / 2.1859014 |
| 64 | 43 | 5 | L3–L4 | 3.74236296e-05 / 1.85675898e-05 | 2.1959048e-10 / 1.07684668e-10 | 0.000267067872 | — | — |
| 64 | 44 | 0.25 | L0–L1 | 0.0112080718 / 0.00508853929 | 0.00581565506 / 0.00278520643 | 0.0597770119 | 2.03554456 / 1.97101374 | 1.76767848 / 1.73375468 |
| 64 | 44 | 0.25 | L1–L2 | 0.0027338264 / 0.00129795272 | 0.00170794702 / 0.000837423656 | 0.0124000491 | 2.42697184 / 2.33717619 | 2.26213543 / 2.22895429 |
| 64 | 44 | 0.25 | L2–L3 | 0.000508369645 / 0.000256861336 | 0.000356044086 / 0.000178633589 | 0.00167703235 | 1.94646802 / 1.93887672 | 2.04600115 / 2.03209959 |
| 64 | 44 | 0.25 | L3–L4 | 0.000131896828 / 6.69944286e-05 | 8.62176257e-05 / 4.36757321e-05 | 0.000352304739 | — | — |
| 64 | 44 | 0.5 | L0–L1 | 0.00913306425 / 0.00417404183 | 0.00264793714 / 0.00130939457 | 0.0597710566 | 2.16490986 / 2.14996071 | 2.1313808 / 2.12460508 |
| 64 | 44 | 0.5 | L1–L2 | 0.00203663736 / 0.000940489894 | 0.000604363348 / 0.000300262212 | 0.012398662 | 2.71292116 / 2.65785602 | 2.55179027 / 2.544895 |
| 64 | 44 | 0.5 | L2–L3 | 0.000310629762 / 0.000149025211 | 0.000103070102 / 5.14530293e-05 | 0.00167701641 | 2.22360637 / 2.17582366 | 2.53483727 / 2.52621764 |
| 64 | 44 | 0.5 | L3–L4 | 6.65075342e-05 / 3.29815877e-05 | 1.77856872e-05 / 8.93189615e-06 | 0.000352423408 | — | — |
| 64 | 44 | 1 | L0–L1 | 0.0085411185 / 0.00391133754 | 0.000545043019 / 0.000268619229 | 0.0597710504 | 2.25791738 / 2.24352029 | 2.17452847 / 2.17403538 |
| 64 | 44 | 1 | L1–L2 | 0.00178572217 / 0.000825958819 | 0.000120734805 / 5.95233322e-05 | 0.0123986589 | 2.84839362 / 2.80546205 | 2.63668883 / 2.63619952 |
| 64 | 44 | 1 | L2–L3 | 0.000247948777 / 0.000118149032 | 1.94137779e-05 / 9.57441188e-06 | 0.00167701643 | 2.2595494 / 2.1992773 | 2.85100516 / 2.85067138 |
| 64 | 44 | 1 | L3–L4 | 5.17809274e-05 / 2.57265606e-05 | 2.69074156e-06 / 1.32731656e-06 | 0.000352423928 | — | — |
| 64 | 44 | 2 | L0–L1 | 0.00848093023 / 0.00388376882 | 2.38797988e-05 / 1.17815241e-05 | 0.0597710504 | 2.27650152 / 2.26898012 | 2.07197413 / 2.07166653 |
| 64 | 44 | 2 | L1–L2 | 0.00175044411 / 0.000805790782 | 5.6794241e-06 / 2.80264253e-06 | 0.0123986589 | 2.88643607 / 2.85364973 | 2.59304961 / 2.59285434 |
| 64 | 44 | 2 | L2–L3 | 0.000236725156 / 0.000111477733 | 9.41279469e-07 / 4.64558894e-07 | 0.00167701643 | 2.26166809 / 2.18692043 | 3.01063938 / 3.01067919 |
| 64 | 44 | 2 | L3–L4 | 4.93644697e-05 / 2.44827095e-05 | 1.16795424e-07 / 5.76416011e-08 | 0.000352423929 | — | — |
| 64 | 44 | 5 | L0–L1 | 0.00847935702 / 0.0038829205 | 2.4883795e-09 / 7.08262871e-10 | 0.0597710504 | 2.27755992 / 2.26995794 | 2.10347592 / 1.97001032 |
| 64 | 44 | 5 | L1–L2 | 0.00174883593 / 0.000805068935 | 5.79038267e-10 / 1.80784951e-10 | 0.0123986589 | 2.88528206 / 2.85449021 | 2.70377328 / 2.56292783 |
| 64 | 44 | 5 | L2–L3 | 0.000236696928 / 0.000111313002 | 8.88772089e-11 / 3.05945538e-11 | 0.00167701643 | 2.26395951 / 2.18518612 | 2.66965779 / 2.99862276 |
| 64 | 44 | 5 | L3–L4 | 4.92802496e-05 / 2.44759369e-05 | 1.3968293e-11 / 3.82797178e-12 | 0.000352423928 | — | — |
| 128 | 42 | 0.25 | L0–L1 | 0.0175114571 / 0.00796862105 | 0.00462089089 / 0.0023523611 | 0.197080958 | 2.89397754 / 2.89100578 | 2.59604979 / 2.60414962 |
| 128 | 42 | 0.25 | L1–L2 | 0.00235585328 / 0.00107424593 | 0.000764252482 / 0.000386880501 | 0.0257927726 | 2.61250943 / 2.61821657 | 2.86483155 / 2.87752111 |
| 128 | 42 | 0.25 | L2–L3 | 0.000385216194 / 0.000174961299 | 0.000104914769 / 5.26449449e-05 | 0.00443333446 | 1.2561633 / 1.26616436 | 2.46608117 / 2.52391392 |
| 128 | 42 | 0.25 | L3–L4 | 0.000161273014 / 7.27425535e-05 | 1.8987694e-05 / 9.15340921e-06 | 0.00206028464 | — | — |
| 128 | 42 | 0.5 | L0–L1 | 0.0143620286 / 0.00656213729 | 0.00108495861 / 0.000542874673 | 0.197091217 | 2.89635244 / 2.89120841 | 2.0581141 / 2.06084715 |
| 128 | 42 | 0.5 | L1–L2 | 0.00192897601 / 0.000884514295 | 0.000260530812 / 0.000130113624 | 0.02579418 | 2.53660233 / 2.53572371 | 2.56879201 / 2.57254191 |
| 128 | 42 | 0.5 | L2–L3 | 0.000332455436 / 0.000152537266 | 4.39112344e-05 / 2.18731078e-05 | 0.00443358528 | 1.17073326 / 1.18036404 | 3.06445348 / 3.0677275 |
| 128 | 42 | 0.5 | L3–L4 | 0.000147675215 / 6.7305565e-05 | 5.24908043e-06 / 2.60875022e-06 | 0.0020603911 | — | — |
| 128 | 42 | 1 | L0–L1 | 0.013950533 / 0.00639324193 | 0.000263554572 / 0.000130157747 | 0.197091234 | 2.9249791 / 2.92344423 | 1.92800847 / 1.92739646 |
| 128 | 42 | 1 | L1–L2 | 0.00183689509 / 0.000842707258 | 6.925995e-05 / 3.42188866e-05 | 0.0257941829 | 2.53657581 / 2.53571796 | 2.5088818 / 2.50834017 |
| 128 | 42 | 1 | L2–L3 | 0.000316591278 / 0.000145328091 | 1.21684005e-05 / 6.01423295e-06 | 0.00443358618 | 1.12181955 / 1.1258958 | 3.19227627 / 3.19184607 |
| 128 | 42 | 1 | L3–L4 | 0.000145478097 / 6.65918622e-05 | 1.33125908e-06 / 6.58171143e-07 | 0.00206039153 | — | — |
| 128 | 42 | 2 | L0–L1 | 0.0138724252 / 0.00636203306 | 1.50784162e-05 / 7.45108196e-06 | 0.197091234 | 2.93347284 / 2.93358294 | 1.92552771 / 1.92523453 |
| 128 | 42 | 2 | L1–L2 | 0.00181588807 / 0.000832720895 | 3.96930186e-06 / 1.9618509e-06 | 0.0257941829 | 2.53954869 / 2.54038801 | 2.50734867 / 2.50709504 |
| 128 | 42 | 2 | L2–L3 | 0.000312326434 / 0.000143141798 | 6.98114996e-07 / 3.45108128e-07 | 0.00443358618 | 1.10693713 / 1.1071536 | 3.2298444 / 3.22999263 |
| 128 | 42 | 2 | L3–L4 | 0.000145006498 / 6.64477112e-05 | 7.44126757e-08 / 3.67815919e-08 | 0.00206039148 | — | — |
| 128 | 42 | 5 | L0–L1 | 0.0138765274 / 0.00636113501 | 8.0236561e-10 / 3.96700902e-10 | 0.197091234 | 2.93493628 / 2.93389316 | 1.85130969 / 1.85127585 |
| 128 | 42 | 5 | L1–L2 | 0.00181458343 / 0.000832424334 | 2.22368138e-10 / 1.0994453e-10 | 0.0257941829 | 2.53967748 / 2.54128165 | 2.48962227 / 2.48968624 |
| 128 | 42 | 5 | L2–L3 | 0.000312074182 / 0.000143002214 | 3.95932888e-11 / 1.95750729e-11 | 0.00443358617 | 1.10605368 / 1.10541635 | 3.24026017 / 3.23907027 |
| 128 | 42 | 5 | L3–L4 | 0.000144978135 / 6.64628992e-05 | 4.18992329e-12 / 2.07322329e-12 | 0.00206039147 | — | — |

### R-T at the settled times

| N | Seed | Target | L0–L1 raw u / v | Aligned u / v | ‖s‖ | Pass u | Pass v |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 64 | 42 | 5 | 0.00151627402 / 0.000740663197 | 2.76073598e-09 / 1.29696288e-09 | 0.0107558265 | True | True |
| 64 | 42 | 10 | 0.00151627611 / 0.000740662103 | 3.20072673e-10 / 4.49094026e-11 | 0.0107558265 | True | True |
| 64 | 43 | 5 | 0.0109210995 / 0.00500087706 | 1.28434188e-08 / 5.92501625e-09 | 0.0770180207 | True | True |
| 64 | 43 | 10 | 0.0109210975 / 0.00500087862 | 2.16224209e-09 / 3.03906166e-10 | 0.0770180207 | True | True |
| 64 | 44 | 5 | 0.00847935702 / 0.0038829205 | 2.4883795e-09 / 7.08262871e-10 | 0.0597710504 | True | True |
| 64 | 44 | 10 | 0.00847935714 / 0.00388292055 | 1.6553524e-09 / 2.32611847e-10 | 0.0597710504 | True | True |
| 128 | 42 | 5 | 0.0138765274 / 0.00636113501 | 8.0236561e-10 / 3.96700902e-10 | 0.197091234 | True | True |
| 128 | 42 | 10 | 0.0138765276 / 0.00636113514 | 3.73350387e-14 / 1.90833191e-14 | 0.197091234 | True | True |

### Wave-2 B errors against L4

| Run | Source | Target | Actual t | Raw u / v | Aligned u / v | ‖s‖ |
| --- | --- | --- | --- | --- | --- | --- |
| 64-42-cn-0.0001-K0 | waves/pc-c1-b-64-42-cn-1e-4-K0 | 0.25 | 0.251578153 | 0.000753986946 / 0.000369229305 | 0.000660631818 / 0.000331567467 | 0.00134062248 |
| 64-42-cn-0.0001-K0 | waves/pc-c1-b-64-42-cn-1e-4-K0 | 0.5 | 0.506470742 | 0.000329228818 / 0.000156633613 | 0.000248537801 / 0.000123243747 | 0.00133983067 |
| 64-42-cn-0.0001-K0 | waves/pc-c1-b-64-42-cn-1e-4-K0 | 1 | 1.00618989 | 0.000199895523 / 9.17094835e-05 | 5.56149083e-05 / 2.74953781e-05 | 0.00133983029 |
| 64-42-cn-0.0001-K0 | waves/pc-c1-b-64-42-cn-1e-4-K0 | 2 | 2.00098015 | 0.000189123396 / 8.7276236e-05 | 3.05183806e-06 / 1.50549734e-06 | 0.00133983029 |
| 64-42-cn-0.0001-K0 | waves/pc-c1-b-64-42-cn-1e-4-K0 | 5 | 5.00532879 | 0.000189141501 / 8.72254423e-05 | 2.10330429e-10 / 9.92847041e-11 | 0.00133983032 |
| 64-42-cn-0.0001-K1 | waves/pc-c1-b-64-42-cn-1e-4-K1 | 0.25 | 0.251578153 | 0.000753986946 / 0.000369229305 | 0.000660631818 / 0.000331567467 | 0.00134062248 |
| 64-42-cn-0.0001-K1 | waves/pc-c1-b-64-42-cn-1e-4-K1 | 0.5 | 0.506470743 | 0.000329228817 / 0.000156633613 | 0.0002485378 / 0.000123243747 | 0.00133983067 |
| 64-42-cn-0.0001-K1 | waves/pc-c1-b-64-42-cn-1e-4-K1 | 1 | 1.00618989 | 0.000199895516 / 9.17094844e-05 | 5.56149118e-05 / 2.74953813e-05 | 0.00133983029 |
| 64-42-cn-0.0001-K1 | waves/pc-c1-b-64-42-cn-1e-4-K1 | 2 | 2.11371235 | 0.000189656955 / 8.7596602e-05 | 1.18435574e-05 / 5.84270224e-06 | 0.00133983029 |
| 64-42-cn-0.0001-K1 | waves/pc-c1-b-64-42-cn-1e-4-K1 | 5 | 5.13601603 | 0.000189141301 / 8.72254292e-05 | 4.67722089e-09 / 2.30778057e-09 | 0.00133983031 |
| 64-42-cn-1e-06-K0 | waves/pc-c1-b-64-42-cn-1e-6-K0 | 0.25 | 0.250340156 | 9.87922238e-05 / 4.8409991e-05 | 4.14662794e-05 / 2.07296661e-05 | 0.000489921671 |
| 64-42-cn-1e-06-K0 | waves/pc-c1-b-64-42-cn-1e-6-K0 | 0.5 | 0.50008737 | 8.07310166e-05 / 3.97619893e-05 | 1.59238439e-05 / 7.85255706e-06 | 0.000489862568 |
| 64-42-cn-1e-06-K0 | waves/pc-c1-b-64-42-cn-1e-6-K0 | 1 | 1.00250226 | 7.10777838e-05 / 3.46734948e-05 | 2.87868848e-06 / 1.42247962e-06 | 0.000489862299 |
| 64-42-cn-1e-06-K0 | waves/pc-c1-b-64-42-cn-1e-6-K0 | 2 | 2.00442007 | 6.92262003e-05 / 3.36392665e-05 | 2.06469728e-07 / 1.01857889e-07 | 0.00048986229 |
| 64-42-cn-1e-06-K0 | waves/pc-c1-b-64-42-cn-1e-6-K0 | 5 | 5.00373466 | 6.91439829e-05 / 3.35560665e-05 | 1.43244038e-10 / 6.97415886e-11 | 0.000489862252 |
| 64-42-cn-1e-06-K1 | waves/pc-c1-b-64-42-cn-1e-6-K1 | 0.25 | 0.250340156 | 9.87922238e-05 / 4.8409991e-05 | 4.14662794e-05 / 2.07296661e-05 | 0.000489921671 |
| 64-42-cn-1e-06-K1 | waves/pc-c1-b-64-42-cn-1e-6-K1 | 0.5 | 0.50008737 | 8.07310166e-05 / 3.97619893e-05 | 1.59238439e-05 / 7.85255706e-06 | 0.000489862568 |
| 64-42-cn-1e-06-K1 | waves/pc-c1-b-64-42-cn-1e-6-K1 | 1 | 1.00250224 | 7.10777924e-05 / 3.46735001e-05 | 2.87869518e-06 / 1.42248314e-06 | 0.000489862354 |
| 64-42-cn-1e-06-K1 | waves/pc-c1-b-64-42-cn-1e-6-K1 | 2 | 2.00441998 | 6.92262006e-05 / 3.36392666e-05 | 2.06470425e-07 / 1.01858072e-07 | 0.000489862287 |
| 64-42-cn-1e-06-K1 | waves/pc-c1-b-64-42-cn-1e-6-K1 | 5 | 5.06619704 | 6.91425265e-05 / 3.35569571e-05 | 2.30615968e-09 / 1.13758846e-09 | 0.000489862299 |
| 64-42-bdf2-0.0001-K0 | waves/pc-c1-b-64-42-bdf2-1e-4-K0 | 0.25 | 0.250568091 | 0.00269363303 / 0.0013319023 | 0.00233892374 / 0.00117221637 | 0.00415683231 |
| 64-42-bdf2-0.0001-K0 | waves/pc-c1-b-64-42-bdf2-1e-4-K0 | 0.5 | 0.509309951 | 0.00111978009 / 0.000543632323 | 0.000820192697 / 0.000405962059 | 0.0041531111 |
| 64-42-bdf2-0.0001-K0 | waves/pc-c1-b-64-42-bdf2-1e-4-K0 | 1 | 1.00378099 | 0.000641232462 / 0.000294161349 | 0.000191160518 / 9.45346368e-05 | 0.00415310934 |
| 64-42-bdf2-0.0001-K0 | waves/pc-c1-b-64-42-bdf2-1e-4-K0 | 2 | 2.00399249 | 0.000588250169 / 0.000270988633 | 1.17971275e-05 / 5.81953364e-06 | 0.00415310934 |
| 64-42-bdf2-0.0001-K0 | waves/pc-c1-b-64-42-bdf2-1e-4-K0 | 5 | 5.0073449 | 0.000586989393 / 0.000270376327 | 9.32870294e-10 / 4.42581395e-10 | 0.00415310934 |
| 64-42-bdf2-0.0001-K1 | waves/pc-c1-b-64-42-bdf2-1e-4-K1 | 0.25 | 0.250568091 | 0.00269363303 / 0.0013319023 | 0.00233892374 / 0.00117221638 | 0.00415683231 |
| 64-42-bdf2-0.0001-K1 | waves/pc-c1-b-64-42-bdf2-1e-4-K1 | 0.5 | 0.509309952 | 0.00111978008 / 0.000543632322 | 0.000820192696 / 0.000405962058 | 0.0041531111 |
| 64-42-bdf2-0.0001-K1 | waves/pc-c1-b-64-42-bdf2-1e-4-K1 | 1 | 1.00378097 | 0.000641232475 / 0.000294161355 | 0.000191160545 / 9.45346502e-05 | 0.00415310934 |
| 64-42-bdf2-0.0001-K1 | waves/pc-c1-b-64-42-bdf2-1e-4-K1 | 2 | 2.00633609 | 0.000593581274 / 0.000273580454 | 4.55581259e-05 / 2.2473915e-05 | 0.00415310934 |
| 64-42-bdf2-0.0001-K1 | waves/pc-c1-b-64-42-bdf2-1e-4-K1 | 5 | 5.02250049 | 0.000586990678 / 0.000270376764 | 1.29217463e-08 / 6.36827591e-09 | 0.00415310934 |
| 64-42-bdf2-1e-06-K0 | waves/pc-c1-b-64-42-bdf2-1e-6-K0 | 0.25 | 0.250370195 | 0.000106934079 / 5.09348917e-05 | 4.64738279e-05 / 2.29319534e-05 | 0.00049835503 |
| 64-42-bdf2-1e-06-K0 | waves/pc-c1-b-64-42-bdf2-1e-6-K0 | 0.5 | 0.500634798 | 8.79862909e-05 / 4.27984148e-05 | 2.31255614e-05 / 1.13801996e-05 | 0.000498305914 |
| 64-42-bdf2-1e-06-K0 | waves/pc-c1-b-64-42-bdf2-1e-6-K0 | 1 | 1.00019674 | 7.34731076e-05 / 3.56771607e-05 | 4.6767599e-06 / 2.31151297e-06 | 0.000498305626 |
| 64-42-bdf2-1e-06-K0 | waves/pc-c1-b-64-42-bdf2-1e-6-K0 | 2 | 2.00794687 | 7.08555296e-05 / 3.411877e-05 | 6.23983352e-07 / 3.07818258e-07 | 0.000498305637 |
| 64-42-bdf2-1e-06-K0 | waves/pc-c1-b-64-42-bdf2-1e-6-K0 | 5 | 5.00085213 | 7.04846095e-05 / 3.38662145e-05 | 5.46429968e-10 / 2.68903013e-10 | 0.000498305627 |
| 64-42-bdf2-1e-06-K1 | waves/pc-c1-b-64-42-bdf2-1e-6-K1 | 0.25 | 0.250370195 | 0.000106934079 / 5.09348917e-05 | 4.64738279e-05 / 2.29319534e-05 | 0.00049835503 |
| 64-42-bdf2-1e-06-K1 | waves/pc-c1-b-64-42-bdf2-1e-6-K1 | 0.5 | 0.500634798 | 8.79862909e-05 / 4.27984148e-05 | 2.31255614e-05 / 1.13801996e-05 | 0.000498305914 |
| 64-42-bdf2-1e-06-K1 | waves/pc-c1-b-64-42-bdf2-1e-6-K1 | 1 | 1.00019674 | 7.34731076e-05 / 3.56771607e-05 | 4.6767599e-06 / 2.31151297e-06 | 0.000498305626 |
| 64-42-bdf2-1e-06-K1 | waves/pc-c1-b-64-42-bdf2-1e-6-K1 | 2 | 2.00794687 | 7.08555297e-05 / 3.411877e-05 | 6.23984506e-07 / 3.07817774e-07 | 0.000498305626 |
| 64-42-bdf2-1e-06-K1 | waves/pc-c1-b-64-42-bdf2-1e-6-K1 | 5 | 5.74258473 | 7.04937041e-05 / 3.38991446e-05 | 8.11621309e-08 / 4.00402939e-08 | 0.000498305626 |
| 64-43-cn-0.0001-K0 | waves/pc-c1-b-64-43-cn-1e-4-K0 | 0.25 | 0.253307556 | 0.000486026602 / 0.000256119802 | 0.000300476287 / 0.000158196616 | 0.00135910509 |
| 64-43-cn-0.0001-K0 | waves/pc-c1-b-64-43-cn-1e-4-K0 | 0.5 | 0.507459711 | 0.000239493195 / 0.000124567088 | 5.34199099e-05 / 2.80988055e-05 | 0.00136021756 |
| 64-43-cn-0.0001-K0 | waves/pc-c1-b-64-43-cn-1e-4-K0 | 1 | 1.00035981 | 0.000277013956 / 0.000138185161 | 9.37492814e-05 / 4.61757486e-05 | 0.00136021815 |
| 64-43-cn-0.0001-K0 | waves/pc-c1-b-64-43-cn-1e-4-K0 | 2 | 2.00175112 | 0.000194110576 / 9.54307982e-05 | 3.49958283e-06 / 1.72696331e-06 | 0.00136021815 |
| 64-43-cn-0.0001-K0 | waves/pc-c1-b-64-43-cn-1e-4-K0 | 5 | 5.02419975 | 0.000191440731 / 9.39018592e-05 | 6.42886887e-10 / 3.17646256e-10 | 0.00136021815 |
| 64-43-cn-1e-06-K0 | waves/pc-c1-b-64-43-cn-1e-6-K0 | 0.25 | 0.250374596 | 0.000104313761 / 5.48670393e-05 | 7.84102728e-05 / 4.15951125e-05 | 0.000188542373 |
| 64-43-cn-1e-06-K0 | waves/pc-c1-b-64-43-cn-1e-6-K0 | 0.5 | 0.500781993 | 0.000162054629 / 8.29814967e-05 | 0.000136113774 / 6.94969152e-05 | 0.00018861067 |
| 64-43-cn-1e-06-K0 | waves/pc-c1-b-64-43-cn-1e-6-K0 | 1 | 1.00014305 | 0.00017248513 / 8.51941107e-05 | 0.000146277903 / 7.20645232e-05 | 0.000188610701 |
| 64-43-cn-1e-06-K0 | waves/pc-c1-b-64-43-cn-1e-6-K0 | 2 | 2.0052534 | 3.13073191e-05 / 1.55414961e-05 | 5.01743837e-06 / 2.47580568e-06 | 0.000188610701 |
| 64-43-cn-1e-06-K0 | waves/pc-c1-b-64-43-cn-1e-6-K0 | 5 | 5.00349818 | 2.64061744e-05 / 1.30962242e-05 | 4.37942253e-10 / 2.16915828e-10 | 0.000188610702 |
| 64-43-bdf2-0.0001-K0 | waves/pc-c1-b-64-43-bdf2-1e-4-K0 | 0.25 | 0.252154739 | 0.00158077415 / 0.000835651639 | 0.00102565162 / 0.000544416421 | 0.00408045891 |
| 64-43-bdf2-0.0001-K0 | waves/pc-c1-b-64-43-bdf2-1e-4-K0 | 0.5 | 0.502215153 | 0.000880505468 / 0.000455152122 | 0.000337796036 / 0.00017476429 | 0.00408422878 |
| 64-43-bdf2-0.0001-K0 | waves/pc-c1-b-64-43-bdf2-1e-4-K0 | 1 | 1.00845562 | 0.000702761616 / 0.000351469784 | 0.000149907784 / 7.38927315e-05 | 0.00408423091 |
| 64-43-bdf2-0.0001-K0 | waves/pc-c1-b-64-43-bdf2-1e-4-K0 | 2 | 2.02831089 | 0.000597205202 / 0.000294154418 | 2.99656972e-05 / 1.47859524e-05 | 0.00408423091 |
| 64-43-bdf2-0.0001-K0 | waves/pc-c1-b-64-43-bdf2-1e-4-K0 | 5 | 5.00395656 | 0.000575557446 / 0.000281358699 | 4.3695425e-09 / 2.1441903e-09 | 0.00408423091 |
| 64-43-bdf2-1e-06-K0 | waves/pc-c1-b-64-43-bdf2-1e-6-K0 | 0.25 | 0.250204035 | 0.000117881012 / 6.21228911e-05 | 8.62273428e-05 / 4.55801985e-05 | 0.000227859442 |
| 64-43-bdf2-1e-06-K0 | waves/pc-c1-b-64-43-bdf2-1e-6-K0 | 0.5 | 0.501196469 | 0.000166800836 / 8.52947474e-05 | 0.000135199675 / 6.9174524e-05 | 0.000227967247 |
| 64-43-bdf2-1e-06-K0 | waves/pc-c1-b-64-43-bdf2-1e-6-K0 | 1 | 1.00057239 | 0.000177323073 / 8.76298708e-05 | 0.000145882494 / 7.18684994e-05 | 0.000227967302 |
| 64-43-bdf2-1e-06-K0 | waves/pc-c1-b-64-43-bdf2-1e-6-K0 | 2 | 2.00318328 | 3.62948847e-05 / 1.8104133e-05 | 4.68389151e-06 / 2.31124689e-06 | 0.000227967332 |
| 64-43-bdf2-1e-06-K0 | waves/pc-c1-b-64-43-bdf2-1e-6-K0 | 5 | 5.01930383 | 3.196429e-05 / 1.58642502e-05 | 2.58259467e-09 / 1.27347196e-09 | 0.000227967301 |
| 64-44-cn-0.0001-K0 | waves/pc-c1-b-64-44-cn-1e-4-K0 | 0.25 | 0.250028247 | 0.00135897726 / 0.000658887826 | 0.00098819648 / 0.00049577803 | 0.00529852003 |
| 64-44-cn-0.0001-K0 | waves/pc-c1-b-64-44-cn-1e-4-K0 | 0.5 | 0.51006309 | 0.000788572629 / 0.000362695898 | 0.000177010529 / 8.85010963e-05 | 0.00529872867 |
| 64-44-cn-0.0001-K0 | waves/pc-c1-b-64-44-cn-1e-4-K0 | 1 | 1.00231455 | 0.000753603149 / 0.000344654943 | 1.88018732e-05 / 9.29313216e-06 | 0.00529872886 |
| 64-44-cn-0.0001-K0 | waves/pc-c1-b-64-44-cn-1e-4-K0 | 2 | 2.01184602 | 0.000751873092 / 0.000344639394 | 9.01445583e-08 / 4.44692568e-08 | 0.00529872886 |
| 64-44-cn-0.0001-K0 | waves/pc-c1-b-64-44-cn-1e-4-K0 | 5 | 5.00819798 | 0.000751877796 / 0.000344645748 | 1.67889859e-10 / 3.34273602e-11 | 0.00529872887 |
| 64-44-cn-1e-06-K0 | waves/pc-c1-b-64-44-cn-1e-6-K0 | 0.25 | 0.250307544 | 9.08024428e-05 / 4.56047666e-05 | 5.49403861e-05 / 2.77325189e-05 | 0.000280951968 |
| 64-44-cn-1e-06-K0 | waves/pc-c1-b-64-44-cn-1e-6-K0 | 0.5 | 0.50105614 | 4.56631338e-05 / 2.24336736e-05 | 8.31733728e-06 / 4.20701311e-06 | 0.000281037277 |
| 64-44-cn-1e-06-K0 | waves/pc-c1-b-64-44-cn-1e-6-K0 | 1 | 1.00011507 | 4.02020782e-05 / 1.91961059e-05 | 8.07129546e-07 / 3.98186009e-07 | 0.000281037712 |
| 64-44-cn-1e-06-K0 | waves/pc-c1-b-64-44-cn-1e-6-K0 | 2 | 2.01055907 | 3.9770214e-05 / 1.89209728e-05 | 9.87482631e-08 / 4.87498257e-08 | 0.000281037702 |
| 64-44-cn-1e-06-K0 | waves/pc-c1-b-64-44-cn-1e-6-K0 | 5 | 5.00850019 | 3.97144195e-05 / 1.88919456e-05 | 6.46765373e-11 / 3.17994565e-11 | 0.000281037711 |
| 64-44-bdf2-0.0001-K0 | waves/pc-c1-b-64-44-bdf2-1e-4-K0 | 0.25 | 0.252350036 | 0.00435449951 / 0.00211067704 | 0.00321815355 / 0.00161630011 | 0.0168603502 |
| 64-44-bdf2-0.0001-K0 | waves/pc-c1-b-64-44-bdf2-1e-4-K0 | 0.5 | 0.509381326 | 0.00251871328 / 0.00115868694 | 0.000585668445 / 0.000292685726 | 0.0168611699 |
| 64-44-bdf2-0.0001-K0 | waves/pc-c1-b-64-44-bdf2-1e-4-K0 | 1 | 1.0186665 | 0.00239973575 / 0.00109648608 | 5.48934066e-05 / 2.71605426e-05 | 0.0168611712 |
| 64-44-bdf2-0.0001-K0 | waves/pc-c1-b-64-44-bdf2-1e-4-K0 | 2 | 2.01857804 | 0.00239267989 / 0.00109592076 | 8.19932887e-08 / 4.03818095e-08 | 0.0168611712 |
| 64-44-bdf2-0.0001-K0 | waves/pc-c1-b-64-44-bdf2-1e-4-K0 | 5 | 5.02887056 | 0.00239268882 / 0.00109594137 | 6.08066464e-10 / 1.53978686e-10 | 0.0168611712 |
| 64-44-bdf2-1e-06-K0 | waves/pc-c1-b-64-44-bdf2-1e-6-K0 | 0.25 | 0.250238866 | 0.000130941847 / 6.53724884e-05 | 8.55231446e-05 / 4.30193316e-05 | 0.000412588286 |
| 64-44-bdf2-1e-06-K0 | waves/pc-c1-b-64-44-bdf2-1e-6-K0 | 0.5 | 0.500213372 | 6.59878724e-05 / 3.11980899e-05 | 1.42880841e-05 / 7.19527123e-06 | 0.000412673102 |
| 64-44-bdf2-1e-06-K0 | waves/pc-c1-b-64-44-bdf2-1e-6-K0 | 1 | 1.00244412 | 5.88071702e-05 / 2.70950834e-05 | 1.35571485e-06 / 6.69224628e-07 | 0.000412673516 |
| 64-44-bdf2-1e-06-K0 | waves/pc-c1-b-64-44-bdf2-1e-6-K0 | 2 | 2.00511029 | 5.85762347e-05 / 2.68720184e-05 | 4.42473165e-07 / 2.18433191e-07 | 0.00041267351 |
| 64-44-bdf2-1e-06-K0 | waves/pc-c1-b-64-44-bdf2-1e-6-K0 | 5 | 5.04523337 | 5.84076206e-05 / 2.68078623e-05 | 2.39065371e-10 / 1.15459282e-10 | 0.000412673517 |
| 128-42-cn-0.0001-K0 | waves/pc-c1-b-128-42-cn-1e-4-K0 | 0.25 | 0.250860513 | 0.000956365356 / 0.000485548067 | 0.000843006137 / 0.000429163825 | 0.00239500163 |
| 128-42-cn-0.0001-K0 | waves/pc-c1-b-128-42-cn-1e-4-K0 | 0.5 | 0.508427588 | 0.00030227844 / 0.000150632545 | 0.000152058864 / 7.62900261e-05 | 0.00239476581 |
| 128-42-cn-0.0001-K0 | waves/pc-c1-b-128-42-cn-1e-4-K0 | 1 | 1.01120911 | 0.000190442276 / 9.4416584e-05 | 2.73955289e-05 / 1.35730011e-05 | 0.0023947659 |
| 128-42-cn-0.0001-K0 | waves/pc-c1-b-128-42-cn-1e-4-K0 | 2 | 2.01591979 | 0.00016821064 / 8.2823332e-05 | 1.17262734e-06 / 5.79883411e-07 | 0.00239476598 |
| 128-42-cn-0.0001-K0 | waves/pc-c1-b-128-42-cn-1e-4-K0 | 5 | 5.00016957 | 0.000167313312 / 8.23328423e-05 | 7.06382366e-11 / 3.82523076e-11 | 0.00239476589 |
| 128-42-cn-0.0001-K1 | waves/pc-c1-b-128-42-cn-1e-4-K1 | 0.25 | 0.250860513 | 0.000956365356 / 0.000485548067 | 0.000843006137 / 0.000429163825 | 0.00239500163 |
| 128-42-cn-0.0001-K1 | waves/pc-c1-b-128-42-cn-1e-4-K1 | 0.5 | 0.508427588 | 0.000302278439 / 0.000150632545 | 0.000152058864 / 7.6290026e-05 | 0.00239476581 |
| 128-42-cn-0.0001-K1 | waves/pc-c1-b-128-42-cn-1e-4-K1 | 1 | 1.00901436 | 0.000191515114 / 9.49528115e-05 | 2.85686853e-05 / 1.41567831e-05 | 0.0023947659 |
| 128-42-cn-0.0001-K1 | waves/pc-c1-b-128-42-cn-1e-4-K1 | 2 | 2.01260529 | 0.000175986828 / 8.70801222e-05 | 1.07598449e-05 / 5.32079556e-06 | 0.0023947659 |
| 128-42-cn-0.0001-K1 | waves/pc-c1-b-128-42-cn-1e-4-K1 | 5 | 5.19079078 | 0.00016731242 / 8.23323365e-05 | 1.21512503e-09 / 6.02249447e-10 | 0.00239476587 |
| 128-42-cn-1e-06-K0 | waves/pc-c1-b-128-42-cn-1e-6-K0 | 0.25 | 0.250054229 | 0.000183889687 / 8.28276391e-05 | 1.2129402e-05 / 5.92648864e-06 | 0.00246890338 |
| 128-42-cn-1e-06-K0 | waves/pc-c1-b-128-42-cn-1e-6-K0 | 0.5 | 0.501130121 | 0.00017437636 / 7.94994069e-05 | 1.23943841e-06 / 6.23228309e-07 | 0.0024689991 |
| 128-42-cn-1e-06-K0 | waves/pc-c1-b-128-42-cn-1e-6-K0 | 1 | 1.00322221 | 0.000173851586 / 7.96515548e-05 | 4.10087524e-08 / 2.01990391e-08 | 0.00246899939 |
| 128-42-cn-1e-06-K0 | waves/pc-c1-b-128-42-cn-1e-6-K0 | 2 | 2.00453928 | 0.00017386153 / 7.97153328e-05 | 1.20083556e-07 / 5.93839139e-08 | 0.0024689994 |
| 128-42-cn-1e-06-K0 | waves/pc-c1-b-128-42-cn-1e-6-K0 | 5 | 5.0004494 | 0.000173827878 / 7.97153669e-05 | 4.80251365e-11 / 2.43136492e-11 | 0.00246899933 |
| 128-42-cn-1e-06-K1 | waves/pc-c1-b-128-42-cn-1e-6-K1 | 0.25 | 0.250054229 | 0.000183889687 / 8.28276391e-05 | 1.2129402e-05 / 5.92648864e-06 | 0.00246890338 |
| 128-42-cn-1e-06-K1 | waves/pc-c1-b-128-42-cn-1e-6-K1 | 0.5 | 0.501130121 | 0.00017437636 / 7.94994069e-05 | 1.23943841e-06 / 6.23228309e-07 | 0.0024689991 |
| 128-42-cn-1e-06-K1 | waves/pc-c1-b-128-42-cn-1e-6-K1 | 1 | 1.00322221 | 0.000173851586 / 7.96515548e-05 | 4.10087525e-08 / 2.01990388e-08 | 0.00246899939 |
| 128-42-cn-1e-06-K1 | waves/pc-c1-b-128-42-cn-1e-6-K1 | 2 | 2.00453937 | 0.00017386153 / 7.97153328e-05 | 1.200836e-07 / 5.9383931e-08 | 0.0024689994 |
| 128-42-cn-1e-06-K1 | waves/pc-c1-b-128-42-cn-1e-6-K1 | 5 | 5.04697253 | 0.000173828209 / 7.9715186e-05 | 1.24853522e-09 / 6.17553106e-10 | 0.00246899942 |
| 128-42-bdf2-0.0001-K0 | waves/pc-c1-b-128-42-bdf2-1e-4-K0 | 0.25 | 0.254057129 | 0.00277892794 / 0.00140507036 | 0.00237954952 / 0.00121017925 | 0.012003987 |
| 128-42-bdf2-0.0001-K0 | waves/pc-c1-b-128-42-bdf2-1e-4-K0 | 0.5 | 0.500502379 | 0.00117604397 / 0.000576435623 | 0.000471108343 / 0.000236373248 | 0.0120046214 |
| 128-42-bdf2-0.0001-K0 | waves/pc-c1-b-128-42-bdf2-1e-4-K0 | 1 | 1.00904408 | 0.000899214402 / 0.000433324002 | 9.35363323e-05 / 4.63809656e-05 | 0.0120046211 |
| 128-42-bdf2-0.0001-K0 | waves/pc-c1-b-128-42-bdf2-1e-4-K0 | 2 | 2.00876952 | 0.000844865049 / 0.000400955969 | 3.77102892e-06 / 1.86480173e-06 | 0.0120046211 |
| 128-42-bdf2-0.0001-K0 | waves/pc-c1-b-128-42-bdf2-1e-4-K0 | 5 | 5.00419236 | 0.000842857116 / 0.0003996344 | 3.24640167e-10 / 1.60404467e-10 | 0.0120046211 |
| 128-42-bdf2-0.0001-K1 | waves/pc-c1-b-128-42-bdf2-1e-4-K1 | 0.25 | 0.254057129 | 0.00277892794 / 0.00140507036 | 0.00237954952 / 0.00121017925 | 0.012003987 |
| 128-42-bdf2-0.0001-K1 | waves/pc-c1-b-128-42-bdf2-1e-4-K1 | 0.5 | 0.500502379 | 0.00117604398 / 0.000576435624 | 0.000471108345 / 0.000236373249 | 0.0120046214 |
| 128-42-bdf2-0.0001-K1 | waves/pc-c1-b-128-42-bdf2-1e-4-K1 | 1 | 1.00904408 | 0.000899214412 / 0.000433324007 | 9.35363476e-05 / 4.63809732e-05 | 0.0120046211 |
| 128-42-bdf2-0.0001-K1 | waves/pc-c1-b-128-42-bdf2-1e-4-K1 | 2 | 2.07936922 | 0.000863863515 / 0.00041336566 | 3.7224187e-05 / 1.84076011e-05 | 0.0120046211 |
| 128-42-bdf2-0.0001-K1 | waves/pc-c1-b-128-42-bdf2-1e-4-K1 | 5 | 5.11112238 | 0.000842856455 / 0.000399633986 | 1.46269775e-09 / 7.23325527e-10 | 0.0120046211 |
| 128-42-bdf2-1e-06-K0 | waves/pc-c1-b-128-42-bdf2-1e-6-K0 | 0.25 | 0.250161683 | 0.000184281031 / 8.3510607e-05 | 3.0506043e-05 / 1.55438944e-05 | 0.0023426415 |
| 128-42-bdf2-1e-06-K0 | waves/pc-c1-b-128-42-bdf2-1e-6-K0 | 0.5 | 0.50075227 | 0.000167266654 / 7.6186372e-05 | 5.26750306e-06 / 2.63667611e-06 | 0.00234269537 |
| 128-42-bdf2-1e-06-K0 | waves/pc-c1-b-128-42-bdf2-1e-6-K0 | 1 | 1.00031107 | 0.000165220507 / 7.57100904e-05 | 1.00155683e-06 / 4.96359431e-07 | 0.00234269564 |
| 128-42-bdf2-1e-06-K0 | waves/pc-c1-b-128-42-bdf2-1e-6-K0 | 2 | 2.01279209 | 0.000165121616 / 7.57070585e-05 | 5.0471726e-07 / 2.49586037e-07 | 0.00234269565 |
| 128-42-bdf2-1e-06-K0 | waves/pc-c1-b-128-42-bdf2-1e-6-K0 | 5 | 5.01237728 | 0.00016500265 / 7.56519393e-05 | 2.46035897e-10 / 1.21661395e-10 | 0.00234269567 |
| 128-42-bdf2-1e-06-K1 | waves/pc-c1-b-128-42-bdf2-1e-6-K1 | 0.25 | 0.250161683 | 0.000184281031 / 8.3510607e-05 | 3.0506043e-05 / 1.55438944e-05 | 0.0023426415 |
| 128-42-bdf2-1e-06-K1 | waves/pc-c1-b-128-42-bdf2-1e-6-K1 | 0.5 | 0.50075227 | 0.000167266654 / 7.6186372e-05 | 5.26750306e-06 / 2.63667611e-06 | 0.00234269537 |
| 128-42-bdf2-1e-06-K1 | waves/pc-c1-b-128-42-bdf2-1e-6-K1 | 1 | 1.00031107 | 0.000165220507 / 7.57100904e-05 | 1.00155683e-06 / 4.96359432e-07 | 0.00234269564 |
| 128-42-bdf2-1e-06-K1 | waves/pc-c1-b-128-42-bdf2-1e-6-K1 | 2 | 2.01279208 | 0.000165121616 / 7.57070585e-05 | 5.04717061e-07 / 2.49585975e-07 | 0.00234269565 |
| 128-42-bdf2-1e-06-K1 | waves/pc-c1-b-128-42-bdf2-1e-6-K1 | 5 | 5.0916559 | 0.000165006599 / 7.56497007e-05 | 1.69335387e-08 / 8.37393644e-09 | 0.00234269566 |

### R-ref at the early targets

| N | Seed | Target | Wave-2 runs | e3 u / v | Smallest B error u / v | Pass u | Pass v | Resolves |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 64 | 42 | 0.25 | 8 | 3.69376631e-05 / 1.85965232e-05 | 4.14662794e-05 / 2.07296661e-05 | False | False | False |
| 64 | 42 | 0.5 | 8 | 1.04583473e-05 / 5.19728449e-06 | 1.59238439e-05 / 7.85255706e-06 | False | False | False |
| 64 | 42 | 1 | 8 | 4.56263962e-07 / 2.26706217e-07 | 2.87868848e-06 / 1.42247962e-06 | False | False | False |
| 64 | 42 | 2 | 8 | 7.43239737e-08 / 3.66244357e-08 | 2.06469728e-07 / 1.01857889e-07 | False | False | False |
| 64 | 43 | 0.25 | 4 | 7.98521827e-05 / 4.25036258e-05 | 7.84102728e-05 / 4.15951125e-05 | False | False | False |
| 64 | 43 | 0.5 | 4 | 0.000134648686 / 6.86389907e-05 | 5.34199099e-05 / 2.80988055e-05 | False | False | False |
| 64 | 43 | 1 | 4 | 0.000152866494 / 7.53032868e-05 | 9.37492814e-05 / 4.61757486e-05 | False | False | False |
| 64 | 43 | 2 | 4 | 6.07476829e-06 / 2.99726512e-06 | 3.49958283e-06 / 1.72696331e-06 | False | False | False |
| 64 | 44 | 0.25 | 4 | 8.62176257e-05 / 4.36757321e-05 | 5.49403861e-05 / 2.77325189e-05 | False | False | False |
| 64 | 44 | 0.5 | 4 | 1.77856872e-05 / 8.93189615e-06 | 8.31733728e-06 / 4.20701311e-06 | False | False | False |
| 64 | 44 | 1 | 4 | 2.69074156e-06 / 1.32731656e-06 | 8.07129546e-07 / 3.98186009e-07 | False | False | False |
| 64 | 44 | 2 | 4 | 1.16795424e-07 / 5.76416011e-08 | 8.19932887e-08 / 4.03818095e-08 | False | False | False |
| 128 | 42 | 0.25 | 8 | 1.8987694e-05 / 9.15340921e-06 | 1.2129402e-05 / 5.92648864e-06 | False | False | False |
| 128 | 42 | 0.5 | 8 | 5.24908043e-06 / 2.60875022e-06 | 1.23943841e-06 / 6.23228309e-07 | False | False | False |
| 128 | 42 | 1 | 8 | 1.33125908e-06 / 6.58171143e-07 | 4.10087524e-08 / 2.01990388e-08 | False | False | False |
| 128 | 42 | 2 | 8 | 7.44126757e-08 / 3.67815919e-08 | 1.20083556e-07 / 5.93839139e-08 | False | False | False |

### Yardstick realizations

| Run | Source | Target | Actual t | Raw u / v | Aligned u / v | ‖s‖ |
| --- | --- | --- | --- | --- | --- | --- |
| 64-42-cn-0.0001-K0 | waves/pc-c1-b-64-42-cn-1e-4-K0 | 0.25 | 0.251578153 | 0.000753986946 / 0.000369229305 | 0.000660631818 / 0.000331567467 | 0.00134062248 |
| 64-42-cn-0.0001-K0 | waves/pc-c1-b-64-42-cn-1e-4-K0 | 0.5 | 0.506470742 | 0.000329228818 / 0.000156633613 | 0.000248537801 / 0.000123243747 | 0.00133983067 |
| 64-42-cn-0.0001-K0 | waves/pc-c1-b-64-42-cn-1e-4-K0 | 1 | 1.00618989 | 0.000199895523 / 9.17094835e-05 | 5.56149083e-05 / 2.74953781e-05 | 0.00133983029 |
| 64-42-cn-0.0001-K0 | waves/pc-c1-b-64-42-cn-1e-4-K0 | 2 | 2.00098015 | 0.000189123396 / 8.7276236e-05 | 3.05183806e-06 / 1.50549734e-06 | 0.00133983029 |
| 64-42-cn-0.0001-K0 | waves/pc-c1-b-64-42-cn-1e-4-K0 | 5 | 5.00532879 | 0.000189141501 / 8.72254423e-05 | 2.10330429e-10 / 9.92847041e-11 | 0.00133983032 |
| 64-42-cn-0.0001-K0 | fidelity/pc-c1-a4-cell-cn-1e-4/port-0 | 0.25 | 0.251578153 | 0.000753986946 / 0.000369229305 | 0.000660631818 / 0.000331567467 | 0.00134062248 |
| 64-42-cn-0.0001-K0 | fidelity/pc-c1-a4-cell-cn-1e-4/port-0 | 0.5 | 0.506470742 | 0.000329228818 / 0.000156633613 | 0.000248537801 / 0.000123243747 | 0.00133983067 |
| 64-42-cn-0.0001-K0 | fidelity/pc-c1-a4-cell-cn-1e-4/port-0 | 1 | 1.00618989 | 0.000199895518 / 9.17094824e-05 | 5.56149065e-05 / 2.74953775e-05 | 0.00133983029 |
| 64-42-cn-0.0001-K0 | fidelity/pc-c1-a4-cell-cn-1e-4/port-0 | 2 | 2.01649614 | 0.000189103092 / 8.72640506e-05 | 2.71522456e-06 / 1.33944314e-06 | 0.00133983029 |
| 64-42-cn-0.0001-K0 | fidelity/pc-c1-a4-cell-cn-1e-4/port-0 | 5 | 5.01748416 | 0.000189141492 / 8.72254409e-05 | 2.12781857e-10 / 1.01391577e-10 | 0.00133983025 |
| 64-42-cn-0.0001-K0 | fidelity/pc-c1-a4-cell-cn-1e-4/port-1 | 0.25 | 0.251578153 | 0.000753986946 / 0.000369229305 | 0.000660631818 / 0.000331567467 | 0.00134062248 |
| 64-42-cn-0.0001-K0 | fidelity/pc-c1-a4-cell-cn-1e-4/port-1 | 0.5 | 0.506470742 | 0.000329228818 / 0.000156633613 | 0.000248537801 / 0.000123243747 | 0.00133983067 |
| 64-42-cn-0.0001-K0 | fidelity/pc-c1-a4-cell-cn-1e-4/port-1 | 1 | 1.00618989 | 0.000199895516 / 9.17094812e-05 | 5.56149005e-05 / 2.74953747e-05 | 0.00133983029 |
| 64-42-cn-0.0001-K0 | fidelity/pc-c1-a4-cell-cn-1e-4/port-1 | 2 | 2.00961897 | 0.000189126787 / 8.72782686e-05 | 3.10777841e-06 / 1.53306016e-06 | 0.00133983029 |
| 64-42-cn-0.0001-K0 | fidelity/pc-c1-a4-cell-cn-1e-4/port-1 | 5 | 5.00121611 | 0.000189141502 / 8.72254416e-05 | 1.89400737e-10 / 9.05932847e-11 | 0.00133983032 |
| 64-42-cn-0.0001-K0 | fidelity/pc-c1-a4-cell-cn-1e-4/port-2 | 0.25 | 0.251578153 | 0.000753986946 / 0.000369229305 | 0.000660631818 / 0.000331567467 | 0.00134062248 |
| 64-42-cn-0.0001-K0 | fidelity/pc-c1-a4-cell-cn-1e-4/port-2 | 0.5 | 0.506470742 | 0.000329228818 / 0.000156633613 | 0.000248537801 / 0.000123243747 | 0.00133983067 |
| 64-42-cn-0.0001-K0 | fidelity/pc-c1-a4-cell-cn-1e-4/port-2 | 1 | 1.00618989 | 0.000199895511 / 9.17094823e-05 | 5.56149008e-05 / 2.74953755e-05 | 0.00133983029 |
| 64-42-cn-0.0001-K0 | fidelity/pc-c1-a4-cell-cn-1e-4/port-2 | 2 | 2.01091397 | 0.00018911814 / 8.72730818e-05 | 2.96455193e-06 / 1.46242399e-06 | 0.00133983029 |
| 64-42-cn-0.0001-K0 | fidelity/pc-c1-a4-cell-cn-1e-4/port-2 | 5 | 5.0218031 | 0.00018914149 / 8.72254385e-05 | 2.12079481e-10 / 1.00405306e-10 | 0.00133983024 |
| 64-42-cn-0.0001-K1 | waves/pc-c1-b-64-42-cn-1e-4-K1 | 0.25 | 0.251578153 | 0.000753986946 / 0.000369229305 | 0.000660631818 / 0.000331567467 | 0.00134062248 |
| 64-42-cn-0.0001-K1 | waves/pc-c1-b-64-42-cn-1e-4-K1 | 0.5 | 0.506470743 | 0.000329228817 / 0.000156633613 | 0.0002485378 / 0.000123243747 | 0.00133983067 |
| 64-42-cn-0.0001-K1 | waves/pc-c1-b-64-42-cn-1e-4-K1 | 1 | 1.00618989 | 0.000199895516 / 9.17094844e-05 | 5.56149118e-05 / 2.74953813e-05 | 0.00133983029 |
| 64-42-cn-0.0001-K1 | waves/pc-c1-b-64-42-cn-1e-4-K1 | 2 | 2.11371235 | 0.000189656955 / 8.7596602e-05 | 1.18435574e-05 / 5.84270224e-06 | 0.00133983029 |
| 64-42-cn-0.0001-K1 | waves/pc-c1-b-64-42-cn-1e-4-K1 | 5 | 5.13601603 | 0.000189141301 / 8.72254292e-05 | 4.67722089e-09 / 2.30778057e-09 | 0.00133983031 |
| 64-42-cn-0.0001-K1 | fidelity/pc-c1-a4-cell-cn-1e-4/K1-port | 0.25 | 0.251578153 | 0.000753986946 / 0.000369229305 | 0.000660631818 / 0.000331567467 | 0.00134062248 |
| 64-42-cn-0.0001-K1 | fidelity/pc-c1-a4-cell-cn-1e-4/K1-port | 0.5 | 0.506470743 | 0.000329228817 / 0.000156633613 | 0.0002485378 / 0.000123243747 | 0.00133983067 |
| 64-42-cn-0.0001-K1 | fidelity/pc-c1-a4-cell-cn-1e-4/K1-port | 1 | 1.00618989 | 0.000199895516 / 9.17094844e-05 | 5.56149118e-05 / 2.74953813e-05 | 0.00133983029 |
| 64-42-cn-0.0001-K1 | fidelity/pc-c1-a4-cell-cn-1e-4/K1-port | 2 | 2.11371236 | 0.000189656957 / 8.75966025e-05 | 1.18435581e-05 / 5.8427021e-06 | 0.0013398303 |
| 64-42-cn-0.0001-K1 | fidelity/pc-c1-a4-cell-cn-1e-4/K1-port | 5 | 5.0877393 | 0.000189141364 / 8.72254301e-05 | 3.05913398e-09 / 1.51298656e-09 | 0.0013398303 |
| 64-42-cn-0.0001-K1 | yard/pc-c1-a5-yard-cn-1e-4/port-1 | 0.25 | 0.251578153 | 0.000753986946 / 0.000369229305 | 0.000660631818 / 0.000331567468 | 0.00134062248 |
| 64-42-cn-0.0001-K1 | yard/pc-c1-a5-yard-cn-1e-4/port-1 | 0.5 | 0.506470743 | 0.000329228817 / 0.000156633613 | 0.0002485378 / 0.000123243747 | 0.00133983067 |
| 64-42-cn-0.0001-K1 | yard/pc-c1-a5-yard-cn-1e-4/port-1 | 1 | 1.00618989 | 0.000199895516 / 9.17094844e-05 | 5.56149118e-05 / 2.74953813e-05 | 0.00133983029 |
| 64-42-cn-0.0001-K1 | yard/pc-c1-a5-yard-cn-1e-4/port-1 | 2 | 2.11371235 | 0.000189656955 / 8.7596602e-05 | 1.18435576e-05 / 5.84270244e-06 | 0.00133983029 |
| 64-42-cn-0.0001-K1 | yard/pc-c1-a5-yard-cn-1e-4/port-1 | 5 | 5.04362561 | 0.000189141318 / 8.72254261e-05 | 4.19172647e-09 / 2.06817536e-09 | 0.00133983035 |
| 64-42-cn-0.0001-K1 | yard/pc-c1-a5-yard-cn-1e-4/port-2 | 0.25 | 0.251578153 | 0.000753986946 / 0.000369229305 | 0.000660631818 / 0.000331567467 | 0.00134062248 |
| 64-42-cn-0.0001-K1 | yard/pc-c1-a5-yard-cn-1e-4/port-2 | 0.5 | 0.506470743 | 0.000329228817 / 0.000156633613 | 0.0002485378 / 0.000123243747 | 0.00133983067 |
| 64-42-cn-0.0001-K1 | yard/pc-c1-a5-yard-cn-1e-4/port-2 | 1 | 1.00618989 | 0.000199895516 / 9.17094844e-05 | 5.56149118e-05 / 2.74953813e-05 | 0.00133983029 |
| 64-42-cn-0.0001-K1 | yard/pc-c1-a5-yard-cn-1e-4/port-2 | 2 | 2.11371235 | 0.000189656955 / 8.7596602e-05 | 1.18435576e-05 / 5.84270226e-06 | 0.00133983029 |
| 64-42-cn-0.0001-K1 | yard/pc-c1-a5-yard-cn-1e-4/port-2 | 5 | 5.02422432 | 0.000189141279 / 8.72254197e-05 | 4.89254708e-09 / 2.41323702e-09 | 0.0013398303 |
| 64-42-cn-1e-06-K0 | waves/pc-c1-b-64-42-cn-1e-6-K0 | 0.25 | 0.250340156 | 9.87922238e-05 / 4.8409991e-05 | 4.14662794e-05 / 2.07296661e-05 | 0.000489921671 |
| 64-42-cn-1e-06-K0 | waves/pc-c1-b-64-42-cn-1e-6-K0 | 0.5 | 0.50008737 | 8.07310166e-05 / 3.97619893e-05 | 1.59238439e-05 / 7.85255706e-06 | 0.000489862568 |
| 64-42-cn-1e-06-K0 | waves/pc-c1-b-64-42-cn-1e-6-K0 | 1 | 1.00250226 | 7.10777838e-05 / 3.46734948e-05 | 2.87868848e-06 / 1.42247962e-06 | 0.000489862299 |
| 64-42-cn-1e-06-K0 | waves/pc-c1-b-64-42-cn-1e-6-K0 | 2 | 2.00442007 | 6.92262003e-05 / 3.36392665e-05 | 2.06469728e-07 / 1.01857889e-07 | 0.00048986229 |
| 64-42-cn-1e-06-K0 | waves/pc-c1-b-64-42-cn-1e-6-K0 | 5 | 5.00373466 | 6.91439829e-05 / 3.35560665e-05 | 1.43244038e-10 / 6.97415886e-11 | 0.000489862252 |
| 64-42-cn-1e-06-K0 | fidelity/pc-c1-a4-cell-cn-1e-6/port-0 | 0.25 | 0.250340156 | 9.87922238e-05 / 4.8409991e-05 | 4.14662794e-05 / 2.07296661e-05 | 0.000489921671 |
| 64-42-cn-1e-06-K0 | fidelity/pc-c1-a4-cell-cn-1e-6/port-0 | 0.5 | 0.50008737 | 8.07310166e-05 / 3.97619893e-05 | 1.59238439e-05 / 7.85255706e-06 | 0.000489862568 |
| 64-42-cn-1e-06-K0 | fidelity/pc-c1-a4-cell-cn-1e-6/port-0 | 1 | 1.00250231 | 7.10777575e-05 / 3.4673479e-05 | 2.87865274e-06 / 1.42246314e-06 | 0.000489862286 |
| 64-42-cn-1e-06-K0 | fidelity/pc-c1-a4-cell-cn-1e-6/port-0 | 2 | 2.00442033 | 6.92261993e-05 / 3.36392664e-05 | 2.06468804e-07 / 1.01856653e-07 | 0.000489862286 |
| 64-42-cn-1e-06-K0 | fidelity/pc-c1-a4-cell-cn-1e-6/port-0 | 5 | 5.01582995 | 6.91439658e-05 / 3.35560761e-05 | 1.59479226e-10 / 7.80765043e-11 | 0.000489862213 |
| 64-42-cn-1e-06-K0 | fidelity/pc-c1-a4-cell-cn-1e-6/port-1 | 0.25 | 0.250340156 | 9.87922239e-05 / 4.8409991e-05 | 4.14662794e-05 / 2.07296661e-05 | 0.000489921671 |
| 64-42-cn-1e-06-K0 | fidelity/pc-c1-a4-cell-cn-1e-6/port-1 | 0.5 | 0.50008737 | 8.07310166e-05 / 3.97619893e-05 | 1.59238439e-05 / 7.85255706e-06 | 0.000489862568 |
| 64-42-cn-1e-06-K0 | fidelity/pc-c1-a4-cell-cn-1e-6/port-1 | 1 | 1.00250226 | 7.10777848e-05 / 3.46734954e-05 | 2.87868434e-06 / 1.42247819e-06 | 0.000489862355 |
| 64-42-cn-1e-06-K0 | fidelity/pc-c1-a4-cell-cn-1e-6/port-1 | 2 | 2.00442005 | 6.92262005e-05 / 3.36392668e-05 | 2.06470166e-07 / 1.01857745e-07 | 0.000489862287 |
| 64-42-cn-1e-06-K0 | fidelity/pc-c1-a4-cell-cn-1e-6/port-1 | 5 | 5.02457413 | 6.91439985e-05 / 3.35560626e-05 | 1.26339557e-10 / 6.0248653e-11 | 0.000489862276 |
| 64-42-cn-1e-06-K0 | fidelity/pc-c1-a4-cell-cn-1e-6/port-2 | 0.25 | 0.250340156 | 9.87922238e-05 / 4.8409991e-05 | 4.14662794e-05 / 2.07296661e-05 | 0.00048992167 |
| 64-42-cn-1e-06-K0 | fidelity/pc-c1-a4-cell-cn-1e-6/port-2 | 0.5 | 0.50008737 | 8.07310166e-05 / 3.97619893e-05 | 1.59238439e-05 / 7.85255708e-06 | 0.000489862567 |
| 64-42-cn-1e-06-K0 | fidelity/pc-c1-a4-cell-cn-1e-6/port-2 | 1 | 1.00250234 | 7.10777374e-05 / 3.46734667e-05 | 2.87861776e-06 / 1.42244617e-06 | 0.00048986235 |
| 64-42-cn-1e-06-K0 | fidelity/pc-c1-a4-cell-cn-1e-6/port-2 | 2 | 2.00442053 | 6.92261988e-05 / 3.3639266e-05 | 2.06467888e-07 / 1.0185617e-07 | 0.000489862286 |
| 64-42-cn-1e-06-K0 | fidelity/pc-c1-a4-cell-cn-1e-6/port-2 | 5 | 5.00049481 | 6.91440088e-05 / 3.35560571e-05 | 1.140242e-10 / 5.37566178e-11 | 0.000489862296 |
| 64-42-cn-1e-06-K1 | waves/pc-c1-b-64-42-cn-1e-6-K1 | 0.25 | 0.250340156 | 9.87922238e-05 / 4.8409991e-05 | 4.14662794e-05 / 2.07296661e-05 | 0.000489921671 |
| 64-42-cn-1e-06-K1 | waves/pc-c1-b-64-42-cn-1e-6-K1 | 0.5 | 0.50008737 | 8.07310166e-05 / 3.97619893e-05 | 1.59238439e-05 / 7.85255706e-06 | 0.000489862568 |
| 64-42-cn-1e-06-K1 | waves/pc-c1-b-64-42-cn-1e-6-K1 | 1 | 1.00250224 | 7.10777924e-05 / 3.46735001e-05 | 2.87869518e-06 / 1.42248314e-06 | 0.000489862354 |
| 64-42-cn-1e-06-K1 | waves/pc-c1-b-64-42-cn-1e-6-K1 | 2 | 2.00441998 | 6.92262006e-05 / 3.36392666e-05 | 2.06470425e-07 / 1.01858072e-07 | 0.000489862287 |
| 64-42-cn-1e-06-K1 | waves/pc-c1-b-64-42-cn-1e-6-K1 | 5 | 5.06619704 | 6.91425265e-05 / 3.35569571e-05 | 2.30615968e-09 / 1.13758846e-09 | 0.000489862299 |
| 64-42-cn-1e-06-K1 | fidelity/pc-c1-a4-cell-cn-1e-6/K1-port | 0.25 | 0.250340156 | 9.87922238e-05 / 4.8409991e-05 | 4.14662794e-05 / 2.07296661e-05 | 0.000489921671 |
| 64-42-cn-1e-06-K1 | fidelity/pc-c1-a4-cell-cn-1e-6/K1-port | 0.5 | 0.50008737 | 8.07310166e-05 / 3.97619893e-05 | 1.59238439e-05 / 7.85255706e-06 | 0.000489862568 |
| 64-42-cn-1e-06-K1 | fidelity/pc-c1-a4-cell-cn-1e-6/K1-port | 1 | 1.00250226 | 7.10777847e-05 / 3.46734953e-05 | 2.87868431e-06 / 1.42247818e-06 | 0.000489862354 |
| 64-42-cn-1e-06-K1 | fidelity/pc-c1-a4-cell-cn-1e-6/K1-port | 2 | 2.00442005 | 6.92262005e-05 / 3.36392668e-05 | 2.06469903e-07 / 1.01857847e-07 | 0.00048986229 |
| 64-42-cn-1e-06-K1 | fidelity/pc-c1-a4-cell-cn-1e-6/K1-port | 5 | 5.05297589 | 6.91432906e-05 / 3.35565006e-05 | 1.18319793e-09 / 5.84701099e-10 | 0.00048986234 |
| 64-42-cn-1e-06-K1 | yard/pc-c1-a5-yard-cn-1e-6/port-1 | 0.25 | 0.250340156 | 9.87922239e-05 / 4.8409991e-05 | 4.14662794e-05 / 2.07296661e-05 | 0.000489921671 |
| 64-42-cn-1e-06-K1 | yard/pc-c1-a5-yard-cn-1e-6/port-1 | 0.5 | 0.50008737 | 8.07310166e-05 / 3.97619893e-05 | 1.59238439e-05 / 7.85255706e-06 | 0.000489862568 |
| 64-42-cn-1e-06-K1 | yard/pc-c1-a5-yard-cn-1e-6/port-1 | 1 | 1.00250226 | 7.10777838e-05 / 3.46734948e-05 | 2.87868969e-06 / 1.4224801e-06 | 0.000489862287 |
| 64-42-cn-1e-06-K1 | yard/pc-c1-a5-yard-cn-1e-6/port-1 | 2 | 2.00442007 | 6.92262004e-05 / 3.36392665e-05 | 2.06469683e-07 / 1.01857875e-07 | 0.000489862291 |
| 64-42-cn-1e-06-K1 | yard/pc-c1-a5-yard-cn-1e-6/port-1 | 5 | 5.06624918 | 6.91425195e-05 / 3.35569533e-05 | 2.3062367e-09 / 1.13799699e-09 | 0.000489862241 |
| 64-42-cn-1e-06-K1 | yard/pc-c1-a5-yard-cn-1e-6/port-2 | 0.25 | 0.250340156 | 9.87922238e-05 / 4.8409991e-05 | 4.14662794e-05 / 2.07296661e-05 | 0.00048992167 |
| 64-42-cn-1e-06-K1 | yard/pc-c1-a5-yard-cn-1e-6/port-2 | 0.5 | 0.50008737 | 8.07310166e-05 / 3.97619893e-05 | 1.59238439e-05 / 7.85255708e-06 | 0.000489862567 |
| 64-42-cn-1e-06-K1 | yard/pc-c1-a5-yard-cn-1e-6/port-2 | 1 | 1.00250229 | 7.1077767e-05 / 3.46734847e-05 | 2.87865932e-06 / 1.42246675e-06 | 0.000489862355 |
| 64-42-cn-1e-06-K1 | yard/pc-c1-a5-yard-cn-1e-6/port-2 | 2 | 2.00442023 | 6.92261998e-05 / 3.36392663e-05 | 2.06468879e-07 / 1.01857252e-07 | 0.00048986229 |
| 64-42-cn-1e-06-K1 | yard/pc-c1-a5-yard-cn-1e-6/port-2 | 5 | 5.07216082 | 6.91428038e-05 / 3.35567909e-05 | 1.89747852e-09 / 9.34826919e-10 | 0.00048986231 |
| 64-42-bdf2-0.0001-K0 | waves/pc-c1-b-64-42-bdf2-1e-4-K0 | 0.25 | 0.250568091 | 0.00269363303 / 0.0013319023 | 0.00233892374 / 0.00117221637 | 0.00415683231 |
| 64-42-bdf2-0.0001-K0 | waves/pc-c1-b-64-42-bdf2-1e-4-K0 | 0.5 | 0.509309951 | 0.00111978009 / 0.000543632323 | 0.000820192697 / 0.000405962059 | 0.0041531111 |
| 64-42-bdf2-0.0001-K0 | waves/pc-c1-b-64-42-bdf2-1e-4-K0 | 1 | 1.00378099 | 0.000641232462 / 0.000294161349 | 0.000191160518 / 9.45346368e-05 | 0.00415310934 |
| 64-42-bdf2-0.0001-K0 | waves/pc-c1-b-64-42-bdf2-1e-4-K0 | 2 | 2.00399249 | 0.000588250169 / 0.000270988633 | 1.17971275e-05 / 5.81953364e-06 | 0.00415310934 |
| 64-42-bdf2-0.0001-K0 | waves/pc-c1-b-64-42-bdf2-1e-4-K0 | 5 | 5.0073449 | 0.000586989393 / 0.000270376327 | 9.32870294e-10 / 4.42581395e-10 | 0.00415310934 |
| 64-42-bdf2-0.0001-K0 | fidelity/pc-c1-a4-cell-bdf2-1e-4/port-0 | 0.25 | 0.250568091 | 0.00269363303 / 0.0013319023 | 0.00233892374 / 0.00117221637 | 0.00415683232 |
| 64-42-bdf2-0.0001-K0 | fidelity/pc-c1-a4-cell-bdf2-1e-4/port-0 | 0.5 | 0.509309951 | 0.00111978009 / 0.000543632323 | 0.000820192698 / 0.000405962058 | 0.00415311111 |
| 64-42-bdf2-0.0001-K0 | fidelity/pc-c1-a4-cell-bdf2-1e-4/port-0 | 1 | 1.00378099 | 0.000641232463 / 0.000294161349 | 0.000191160519 / 9.45346373e-05 | 0.00415310934 |
| 64-42-bdf2-0.0001-K0 | fidelity/pc-c1-a4-cell-bdf2-1e-4/port-0 | 2 | 2.00802844 | 0.000588092789 / 0.000270876479 | 1.03363074e-05 / 5.09893534e-06 | 0.00415310934 |
| 64-42-bdf2-0.0001-K0 | fidelity/pc-c1-a4-cell-bdf2-1e-4/port-0 | 5 | 5.04990882 | 0.000586989379 / 0.000270376322 | 7.96105207e-10 / 3.74976694e-10 | 0.00415310934 |
| 64-42-bdf2-0.0001-K0 | fidelity/pc-c1-a4-cell-bdf2-1e-4/port-1 | 0.25 | 0.250568091 | 0.00269363303 / 0.0013319023 | 0.00233892374 / 0.00117221637 | 0.00415683233 |
| 64-42-bdf2-0.0001-K0 | fidelity/pc-c1-a4-cell-bdf2-1e-4/port-1 | 0.5 | 0.509309951 | 0.00111978009 / 0.000543632323 | 0.000820192698 / 0.000405962058 | 0.00415311111 |
| 64-42-bdf2-0.0001-K0 | fidelity/pc-c1-a4-cell-bdf2-1e-4/port-1 | 1 | 1.00378099 | 0.000641232462 / 0.000294161349 | 0.000191160518 / 9.45346369e-05 | 0.00415310934 |
| 64-42-bdf2-0.0001-K0 | fidelity/pc-c1-a4-cell-bdf2-1e-4/port-1 | 2 | 2.00757667 | 0.000588072989 / 0.00027086238 | 1.01525589e-05 / 5.00829205e-06 | 0.00415310934 |
| 64-42-bdf2-0.0001-K0 | fidelity/pc-c1-a4-cell-bdf2-1e-4/port-1 | 5 | 5.00109216 | 0.000586989389 / 0.000270376326 | 8.89945128e-10 / 4.2139007e-10 | 0.00415310934 |
| 64-42-bdf2-0.0001-K0 | fidelity/pc-c1-a4-cell-bdf2-1e-4/port-2 | 0.25 | 0.250568091 | 0.00269363303 / 0.0013319023 | 0.00233892374 / 0.00117221637 | 0.00415683233 |
| 64-42-bdf2-0.0001-K0 | fidelity/pc-c1-a4-cell-bdf2-1e-4/port-2 | 0.5 | 0.509309951 | 0.00111978009 / 0.000543632323 | 0.000820192698 / 0.000405962058 | 0.00415311111 |
| 64-42-bdf2-0.0001-K0 | fidelity/pc-c1-a4-cell-bdf2-1e-4/port-2 | 1 | 1.00378099 | 0.000641232462 / 0.000294161349 | 0.000191160518 / 9.45346367e-05 | 0.00415310934 |
| 64-42-bdf2-0.0001-K0 | fidelity/pc-c1-a4-cell-bdf2-1e-4/port-2 | 2 | 2.01319551 | 0.000588112591 / 0.00027089052 | 1.05198516e-05 / 5.18948401e-06 | 0.00415310934 |
| 64-42-bdf2-0.0001-K0 | fidelity/pc-c1-a4-cell-bdf2-1e-4/port-2 | 5 | 5.00155649 | 0.000586989394 / 0.000270376327 | 9.30764474e-10 / 4.4172752e-10 | 0.00415310934 |
| 64-42-bdf2-0.0001-K1 | waves/pc-c1-b-64-42-bdf2-1e-4-K1 | 0.25 | 0.250568091 | 0.00269363303 / 0.0013319023 | 0.00233892374 / 0.00117221638 | 0.00415683231 |
| 64-42-bdf2-0.0001-K1 | waves/pc-c1-b-64-42-bdf2-1e-4-K1 | 0.5 | 0.509309952 | 0.00111978008 / 0.000543632322 | 0.000820192696 / 0.000405962058 | 0.0041531111 |
| 64-42-bdf2-0.0001-K1 | waves/pc-c1-b-64-42-bdf2-1e-4-K1 | 1 | 1.00378097 | 0.000641232475 / 0.000294161355 | 0.000191160545 / 9.45346502e-05 | 0.00415310934 |
| 64-42-bdf2-0.0001-K1 | waves/pc-c1-b-64-42-bdf2-1e-4-K1 | 2 | 2.00633609 | 0.000593581274 / 0.000273580454 | 4.55581259e-05 / 2.2473915e-05 | 0.00415310934 |
| 64-42-bdf2-0.0001-K1 | waves/pc-c1-b-64-42-bdf2-1e-4-K1 | 5 | 5.02250049 | 0.000586990678 / 0.000270376764 | 1.29217463e-08 / 6.36827591e-09 | 0.00415310934 |
| 64-42-bdf2-0.0001-K1 | yard/pc-c1-a5-yard-bdf2-1e-4/port-1 | 0.25 | 0.250568091 | 0.00269363303 / 0.0013319023 | 0.00233892374 / 0.00117221637 | 0.00415683233 |
| 64-42-bdf2-0.0001-K1 | yard/pc-c1-a5-yard-bdf2-1e-4/port-1 | 0.5 | 0.509309952 | 0.00111978008 / 0.000543632322 | 0.000820192697 / 0.000405962058 | 0.00415311111 |
| 64-42-bdf2-0.0001-K1 | yard/pc-c1-a5-yard-bdf2-1e-4/port-1 | 1 | 1.00378097 | 0.000641232475 / 0.000294161355 | 0.000191160545 / 9.45346502e-05 | 0.00415310934 |
| 64-42-bdf2-0.0001-K1 | yard/pc-c1-a5-yard-bdf2-1e-4/port-1 | 2 | 2.00633609 | 0.000593581274 / 0.000273580454 | 4.55581259e-05 / 2.2473915e-05 | 0.00415310934 |
| 64-42-bdf2-0.0001-K1 | yard/pc-c1-a5-yard-bdf2-1e-4/port-1 | 5 | 5.10125088 | 0.000586990479 / 0.000270376697 | 1.1062235e-08 / 5.45091634e-09 | 0.00415310934 |
| 64-42-bdf2-0.0001-K1 | yard/pc-c1-a5-yard-bdf2-1e-4/port-2 | 0.25 | 0.250568091 | 0.00269363303 / 0.0013319023 | 0.00233892374 / 0.00117221637 | 0.00415683233 |
| 64-42-bdf2-0.0001-K1 | yard/pc-c1-a5-yard-bdf2-1e-4/port-2 | 0.5 | 0.509309952 | 0.00111978008 / 0.000543632322 | 0.000820192696 / 0.000405962058 | 0.0041531111 |
| 64-42-bdf2-0.0001-K1 | yard/pc-c1-a5-yard-bdf2-1e-4/port-2 | 1 | 1.00378097 | 0.000641232475 / 0.000294161355 | 0.000191160545 / 9.45346502e-05 | 0.00415310934 |
| 64-42-bdf2-0.0001-K1 | yard/pc-c1-a5-yard-bdf2-1e-4/port-2 | 2 | 2.00633609 | 0.000593581274 / 0.000273580454 | 4.55581259e-05 / 2.2473915e-05 | 0.00415310934 |
| 64-42-bdf2-0.0001-K1 | yard/pc-c1-a5-yard-bdf2-1e-4/port-2 | 5 | 5.02250088 | 0.000586990678 / 0.000270376764 | 1.29223656e-08 / 6.36857819e-09 | 0.00415310934 |
| 64-42-bdf2-1e-06-K0 | waves/pc-c1-b-64-42-bdf2-1e-6-K0 | 0.25 | 0.250370195 | 0.000106934079 / 5.09348917e-05 | 4.64738279e-05 / 2.29319534e-05 | 0.00049835503 |
| 64-42-bdf2-1e-06-K0 | waves/pc-c1-b-64-42-bdf2-1e-6-K0 | 0.5 | 0.500634798 | 8.79862909e-05 / 4.27984148e-05 | 2.31255614e-05 / 1.13801996e-05 | 0.000498305914 |
| 64-42-bdf2-1e-06-K0 | waves/pc-c1-b-64-42-bdf2-1e-6-K0 | 1 | 1.00019674 | 7.34731076e-05 / 3.56771607e-05 | 4.6767599e-06 / 2.31151297e-06 | 0.000498305626 |
| 64-42-bdf2-1e-06-K0 | waves/pc-c1-b-64-42-bdf2-1e-6-K0 | 2 | 2.00794687 | 7.08555296e-05 / 3.411877e-05 | 6.23983352e-07 / 3.07818258e-07 | 0.000498305637 |
| 64-42-bdf2-1e-06-K0 | waves/pc-c1-b-64-42-bdf2-1e-6-K0 | 5 | 5.00085213 | 7.04846095e-05 / 3.38662145e-05 | 5.46429968e-10 / 2.68903013e-10 | 0.000498305627 |
| 64-42-bdf2-1e-06-K0 | fidelity/pc-c1-a4-cell-bdf2-1e-6/port-0 | 0.25 | 0.250370195 | 0.000106934079 / 5.09348917e-05 | 4.64738279e-05 / 2.29319534e-05 | 0.00049835503 |
| 64-42-bdf2-1e-06-K0 | fidelity/pc-c1-a4-cell-bdf2-1e-6/port-0 | 0.5 | 0.500634798 | 8.79862909e-05 / 4.27984148e-05 | 2.31255614e-05 / 1.13801996e-05 | 0.000498305914 |
| 64-42-bdf2-1e-06-K0 | fidelity/pc-c1-a4-cell-bdf2-1e-6/port-0 | 1 | 1.00019674 | 7.34731076e-05 / 3.56771607e-05 | 4.6767599e-06 / 2.31151297e-06 | 0.000498305626 |
| 64-42-bdf2-1e-06-K0 | fidelity/pc-c1-a4-cell-bdf2-1e-6/port-0 | 2 | 2.00794687 | 7.08555296e-05 / 3.411877e-05 | 6.23984496e-07 / 3.07817771e-07 | 0.000498305626 |
| 64-42-bdf2-1e-06-K0 | fidelity/pc-c1-a4-cell-bdf2-1e-6/port-0 | 5 | 5.01188986 | 7.04845979e-05 / 3.38662214e-05 | 5.63327511e-10 / 2.77302893e-10 | 0.000498305626 |
| 64-42-bdf2-1e-06-K0 | fidelity/pc-c1-a4-cell-bdf2-1e-6/port-1 | 0.25 | 0.250370195 | 0.00010693408 / 5.09348918e-05 | 4.64738279e-05 / 2.29319534e-05 | 0.000498355031 |
| 64-42-bdf2-1e-06-K0 | fidelity/pc-c1-a4-cell-bdf2-1e-6/port-1 | 0.5 | 0.500634798 | 8.79862911e-05 / 4.27984149e-05 | 2.31255614e-05 / 1.13801997e-05 | 0.000498305915 |
| 64-42-bdf2-1e-06-K0 | fidelity/pc-c1-a4-cell-bdf2-1e-6/port-1 | 1 | 1.00019674 | 7.34731078e-05 / 3.56771608e-05 | 4.67675991e-06 / 2.31151298e-06 | 0.000498305627 |
| 64-42-bdf2-1e-06-K0 | fidelity/pc-c1-a4-cell-bdf2-1e-6/port-1 | 2 | 2.00794687 | 7.08555298e-05 / 3.411877e-05 | 6.23983011e-07 / 3.07818395e-07 | 0.000498305641 |
| 64-42-bdf2-1e-06-K0 | fidelity/pc-c1-a4-cell-bdf2-1e-6/port-1 | 5 | 5.0298409 | 7.0484632e-05 / 3.3866201e-05 | 5.13523989e-10 / 2.52500243e-10 | 0.000498305626 |
| 64-42-bdf2-1e-06-K0 | fidelity/pc-c1-a4-cell-bdf2-1e-6/port-2 | 0.25 | 0.250370195 | 0.000106934079 / 5.09348916e-05 | 4.6473828e-05 / 2.29319535e-05 | 0.00049835503 |
| 64-42-bdf2-1e-06-K0 | fidelity/pc-c1-a4-cell-bdf2-1e-6/port-2 | 0.5 | 0.500634798 | 8.79862908e-05 / 4.27984148e-05 | 2.31255613e-05 / 1.13801996e-05 | 0.000498305914 |
| 64-42-bdf2-1e-06-K0 | fidelity/pc-c1-a4-cell-bdf2-1e-6/port-2 | 1 | 1.00019674 | 7.34731075e-05 / 3.56771606e-05 | 4.67675989e-06 / 2.31151297e-06 | 0.000498305625 |
| 64-42-bdf2-1e-06-K0 | fidelity/pc-c1-a4-cell-bdf2-1e-6/port-2 | 2 | 2.00794687 | 7.08555296e-05 / 3.41187699e-05 | 6.23982973e-07 / 3.07818408e-07 | 0.00049830564 |
| 64-42-bdf2-1e-06-K0 | fidelity/pc-c1-a4-cell-bdf2-1e-6/port-2 | 5 | 5.01325296 | 7.04845649e-05 / 3.38662413e-05 | 6.11808033e-10 / 3.01378396e-10 | 0.000498305625 |
| 64-42-bdf2-1e-06-K1 | waves/pc-c1-b-64-42-bdf2-1e-6-K1 | 0.25 | 0.250370195 | 0.000106934079 / 5.09348917e-05 | 4.64738279e-05 / 2.29319534e-05 | 0.00049835503 |
| 64-42-bdf2-1e-06-K1 | waves/pc-c1-b-64-42-bdf2-1e-6-K1 | 0.5 | 0.500634798 | 8.79862909e-05 / 4.27984148e-05 | 2.31255614e-05 / 1.13801996e-05 | 0.000498305914 |
| 64-42-bdf2-1e-06-K1 | waves/pc-c1-b-64-42-bdf2-1e-6-K1 | 1 | 1.00019674 | 7.34731076e-05 / 3.56771607e-05 | 4.6767599e-06 / 2.31151297e-06 | 0.000498305626 |
| 64-42-bdf2-1e-06-K1 | waves/pc-c1-b-64-42-bdf2-1e-6-K1 | 2 | 2.00794687 | 7.08555297e-05 / 3.411877e-05 | 6.23984506e-07 / 3.07817774e-07 | 0.000498305626 |
| 64-42-bdf2-1e-06-K1 | waves/pc-c1-b-64-42-bdf2-1e-6-K1 | 5 | 5.74258473 | 7.04937041e-05 / 3.38991446e-05 | 8.11621309e-08 / 4.00402939e-08 | 0.000498305626 |
| 64-42-bdf2-1e-06-K1 | fidelity/pc-c1-a4-cell-bdf2-1e-6/K1-port | 0.25 | 0.250370195 | 0.000106934079 / 5.09348917e-05 | 4.64738279e-05 / 2.29319534e-05 | 0.00049835503 |
| 64-42-bdf2-1e-06-K1 | fidelity/pc-c1-a4-cell-bdf2-1e-6/K1-port | 0.5 | 0.500634798 | 8.79862909e-05 / 4.27984148e-05 | 2.31255614e-05 / 1.13801996e-05 | 0.000498305914 |
| 64-42-bdf2-1e-06-K1 | fidelity/pc-c1-a4-cell-bdf2-1e-6/K1-port | 1 | 1.00019674 | 7.34731076e-05 / 3.56771607e-05 | 4.6767599e-06 / 2.31151297e-06 | 0.000498305626 |
| 64-42-bdf2-1e-06-K1 | fidelity/pc-c1-a4-cell-bdf2-1e-6/K1-port | 2 | 2.00794687 | 7.08555297e-05 / 3.411877e-05 | 6.23982987e-07 / 3.07818413e-07 | 0.00049830564 |
| 64-42-bdf2-1e-06-K1 | fidelity/pc-c1-a4-cell-bdf2-1e-6/K1-port | 5 | 5.13224014 | 7.04647703e-05 / 3.3881601e-05 | 3.82130311e-08 / 1.88514912e-08 | 0.000498305625 |
| 64-42-bdf2-1e-06-K1 | yard/pc-c1-a5-yard-bdf2-1e-6/port-1 | 0.25 | 0.250370195 | 0.00010693408 / 5.09348918e-05 | 4.64738279e-05 / 2.29319534e-05 | 0.000498355031 |
| 64-42-bdf2-1e-06-K1 | yard/pc-c1-a5-yard-bdf2-1e-6/port-1 | 0.5 | 0.500634798 | 8.79862911e-05 / 4.27984149e-05 | 2.31255614e-05 / 1.13801997e-05 | 0.000498305915 |
| 64-42-bdf2-1e-06-K1 | yard/pc-c1-a5-yard-bdf2-1e-6/port-1 | 1 | 1.00019674 | 7.34731078e-05 / 3.56771608e-05 | 4.67675991e-06 / 2.31151297e-06 | 0.000498305627 |
| 64-42-bdf2-1e-06-K1 | yard/pc-c1-a5-yard-bdf2-1e-6/port-1 | 2 | 2.00794687 | 7.08555298e-05 / 3.411877e-05 | 6.23982986e-07 / 3.07818414e-07 | 0.000498305641 |
| 64-42-bdf2-1e-06-K1 | yard/pc-c1-a5-yard-bdf2-1e-6/port-1 | 5 | 5.13223953 | 7.04647701e-05 / 3.38816008e-05 | 3.8212373e-08 / 1.88513031e-08 | 0.000498305626 |
| 64-42-bdf2-1e-06-K1 | yard/pc-c1-a5-yard-bdf2-1e-6/port-2 | 0.25 | 0.250370195 | 0.000106934079 / 5.09348916e-05 | 4.6473828e-05 / 2.29319535e-05 | 0.00049835503 |
| 64-42-bdf2-1e-06-K1 | yard/pc-c1-a5-yard-bdf2-1e-6/port-2 | 0.5 | 0.500634798 | 8.79862908e-05 / 4.27984148e-05 | 2.31255613e-05 / 1.13801996e-05 | 0.000498305914 |
| 64-42-bdf2-1e-06-K1 | yard/pc-c1-a5-yard-bdf2-1e-6/port-2 | 1 | 1.00019674 | 7.34731075e-05 / 3.56771607e-05 | 4.67675011e-06 / 2.31150891e-06 | 0.000498305719 |
| 64-42-bdf2-1e-06-K1 | yard/pc-c1-a5-yard-bdf2-1e-6/port-2 | 2 | 2.00794687 | 7.08555296e-05 / 3.41187699e-05 | 6.23982987e-07 / 3.07818413e-07 | 0.00049830564 |
| 64-42-bdf2-1e-06-K1 | yard/pc-c1-a5-yard-bdf2-1e-6/port-2 | 5 | 5.13223104 | 7.04647702e-05 / 3.3881601e-05 | 3.82127586e-08 / 1.88515743e-08 | 0.000498305625 |

### Yardstick ranges

| Cell | Target | Realizations | Metric | Field | Minimum | Maximum | Max/min |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 64-42-bdf2-0.0001-K0 | 0.25 | 4 | raw | u | 0.00269363303 | 0.00269363303 | 1 |
| 64-42-bdf2-0.0001-K0 | 0.25 | 4 | raw | v | 0.0013319023 | 0.0013319023 | 1 |
| 64-42-bdf2-0.0001-K0 | 0.25 | 4 | aligned | u | 0.00233892374 | 0.00233892374 | 1 |
| 64-42-bdf2-0.0001-K0 | 0.25 | 4 | aligned | v | 0.00117221637 | 0.00117221637 | 1 |
| 64-42-bdf2-0.0001-K0 | 0.5 | 4 | raw | u | 0.00111978009 | 0.00111978009 | 1 |
| 64-42-bdf2-0.0001-K0 | 0.5 | 4 | raw | v | 0.000543632323 | 0.000543632323 | 1 |
| 64-42-bdf2-0.0001-K0 | 0.5 | 4 | aligned | u | 0.000820192697 | 0.000820192698 | 1 |
| 64-42-bdf2-0.0001-K0 | 0.5 | 4 | aligned | v | 0.000405962058 | 0.000405962059 | 1 |
| 64-42-bdf2-0.0001-K0 | 1 | 4 | raw | u | 0.000641232462 | 0.000641232463 | 1 |
| 64-42-bdf2-0.0001-K0 | 1 | 4 | raw | v | 0.000294161349 | 0.000294161349 | 1 |
| 64-42-bdf2-0.0001-K0 | 1 | 4 | aligned | u | 0.000191160518 | 0.000191160519 | 1.00000001 |
| 64-42-bdf2-0.0001-K0 | 1 | 4 | aligned | v | 9.45346367e-05 | 9.45346373e-05 | 1.00000001 |
| 64-42-bdf2-0.0001-K0 | 2 | 4 | raw | u | 0.000588072989 | 0.000588250169 | 1.00030129 |
| 64-42-bdf2-0.0001-K0 | 2 | 4 | raw | v | 0.00027086238 | 0.000270988633 | 1.00046611 |
| 64-42-bdf2-0.0001-K0 | 2 | 4 | aligned | u | 1.01525589e-05 | 1.17971275e-05 | 1.16198563 |
| 64-42-bdf2-0.0001-K0 | 2 | 4 | aligned | v | 5.00829205e-06 | 5.81953364e-06 | 1.16197969 |
| 64-42-bdf2-0.0001-K0 | 5 | 4 | raw | u | 0.000586989379 | 0.000586989394 | 1.00000003 |
| 64-42-bdf2-0.0001-K0 | 5 | 4 | raw | v | 0.000270376322 | 0.000270376327 | 1.00000002 |
| 64-42-bdf2-0.0001-K0 | 5 | 4 | aligned | u | 7.96105207e-10 | 9.32870294e-10 | 1.17179273 |
| 64-42-bdf2-0.0001-K0 | 5 | 4 | aligned | v | 3.74976694e-10 | 4.42581395e-10 | 1.18029041 |
| 64-42-bdf2-0.0001-K1 | 0.25 | 3 | raw | u | 0.00269363303 | 0.00269363303 | 1 |
| 64-42-bdf2-0.0001-K1 | 0.25 | 3 | raw | v | 0.0013319023 | 0.0013319023 | 1 |
| 64-42-bdf2-0.0001-K1 | 0.25 | 3 | aligned | u | 0.00233892374 | 0.00233892374 | 1 |
| 64-42-bdf2-0.0001-K1 | 0.25 | 3 | aligned | v | 0.00117221637 | 0.00117221638 | 1 |
| 64-42-bdf2-0.0001-K1 | 0.5 | 3 | raw | u | 0.00111978008 | 0.00111978008 | 1 |
| 64-42-bdf2-0.0001-K1 | 0.5 | 3 | raw | v | 0.000543632322 | 0.000543632322 | 1 |
| 64-42-bdf2-0.0001-K1 | 0.5 | 3 | aligned | u | 0.000820192696 | 0.000820192697 | 1 |
| 64-42-bdf2-0.0001-K1 | 0.5 | 3 | aligned | v | 0.000405962058 | 0.000405962058 | 1 |
| 64-42-bdf2-0.0001-K1 | 1 | 3 | raw | u | 0.000641232475 | 0.000641232475 | 1 |
| 64-42-bdf2-0.0001-K1 | 1 | 3 | raw | v | 0.000294161355 | 0.000294161355 | 1 |
| 64-42-bdf2-0.0001-K1 | 1 | 3 | aligned | u | 0.000191160545 | 0.000191160545 | 1 |
| 64-42-bdf2-0.0001-K1 | 1 | 3 | aligned | v | 9.45346502e-05 | 9.45346502e-05 | 1 |
| 64-42-bdf2-0.0001-K1 | 2 | 3 | raw | u | 0.000593581274 | 0.000593581274 | 1 |
| 64-42-bdf2-0.0001-K1 | 2 | 3 | raw | v | 0.000273580454 | 0.000273580454 | 1 |
| 64-42-bdf2-0.0001-K1 | 2 | 3 | aligned | u | 4.55581259e-05 | 4.55581259e-05 | 1 |
| 64-42-bdf2-0.0001-K1 | 2 | 3 | aligned | v | 2.2473915e-05 | 2.2473915e-05 | 1 |
| 64-42-bdf2-0.0001-K1 | 5 | 3 | raw | u | 0.000586990479 | 0.000586990678 | 1.00000034 |
| 64-42-bdf2-0.0001-K1 | 5 | 3 | raw | v | 0.000270376697 | 0.000270376764 | 1.00000025 |
| 64-42-bdf2-0.0001-K1 | 5 | 3 | aligned | u | 1.1062235e-08 | 1.29223656e-08 | 1.16815143 |
| 64-42-bdf2-0.0001-K1 | 5 | 3 | aligned | v | 5.45091634e-09 | 6.36857819e-09 | 1.16835002 |
| 64-42-bdf2-1e-06-K0 | 0.25 | 4 | raw | u | 0.000106934079 | 0.00010693408 | 1 |
| 64-42-bdf2-1e-06-K0 | 0.25 | 4 | raw | v | 5.09348916e-05 | 5.09348918e-05 | 1 |
| 64-42-bdf2-1e-06-K0 | 0.25 | 4 | aligned | u | 4.64738279e-05 | 4.6473828e-05 | 1 |
| 64-42-bdf2-1e-06-K0 | 0.25 | 4 | aligned | v | 2.29319534e-05 | 2.29319535e-05 | 1 |
| 64-42-bdf2-1e-06-K0 | 0.5 | 4 | raw | u | 8.79862908e-05 | 8.79862911e-05 | 1 |
| 64-42-bdf2-1e-06-K0 | 0.5 | 4 | raw | v | 4.27984148e-05 | 4.27984149e-05 | 1 |
| 64-42-bdf2-1e-06-K0 | 0.5 | 4 | aligned | u | 2.31255613e-05 | 2.31255614e-05 | 1 |
| 64-42-bdf2-1e-06-K0 | 0.5 | 4 | aligned | v | 1.13801996e-05 | 1.13801997e-05 | 1 |
| 64-42-bdf2-1e-06-K0 | 1 | 4 | raw | u | 7.34731075e-05 | 7.34731078e-05 | 1 |
| 64-42-bdf2-1e-06-K0 | 1 | 4 | raw | v | 3.56771606e-05 | 3.56771608e-05 | 1 |
| 64-42-bdf2-1e-06-K0 | 1 | 4 | aligned | u | 4.67675989e-06 | 4.67675991e-06 | 1 |
| 64-42-bdf2-1e-06-K0 | 1 | 4 | aligned | v | 2.31151297e-06 | 2.31151298e-06 | 1 |
| 64-42-bdf2-1e-06-K0 | 2 | 4 | raw | u | 7.08555296e-05 | 7.08555298e-05 | 1 |
| 64-42-bdf2-1e-06-K0 | 2 | 4 | raw | v | 3.41187699e-05 | 3.411877e-05 | 1 |
| 64-42-bdf2-1e-06-K0 | 2 | 4 | aligned | u | 6.23982973e-07 | 6.23984496e-07 | 1.00000244 |
| 64-42-bdf2-1e-06-K0 | 2 | 4 | aligned | v | 3.07817771e-07 | 3.07818408e-07 | 1.00000207 |
| 64-42-bdf2-1e-06-K0 | 5 | 4 | raw | u | 7.04845649e-05 | 7.0484632e-05 | 1.00000095 |
| 64-42-bdf2-1e-06-K0 | 5 | 4 | raw | v | 3.3866201e-05 | 3.38662413e-05 | 1.00000119 |
| 64-42-bdf2-1e-06-K0 | 5 | 4 | aligned | u | 5.13523989e-10 | 6.11808033e-10 | 1.19139134 |
| 64-42-bdf2-1e-06-K0 | 5 | 4 | aligned | v | 2.52500243e-10 | 3.01378396e-10 | 1.19357666 |
| 64-42-bdf2-1e-06-K1 | 0.25 | 4 | raw | u | 0.000106934079 | 0.00010693408 | 1 |
| 64-42-bdf2-1e-06-K1 | 0.25 | 4 | raw | v | 5.09348916e-05 | 5.09348918e-05 | 1 |
| 64-42-bdf2-1e-06-K1 | 0.25 | 4 | aligned | u | 4.64738279e-05 | 4.6473828e-05 | 1 |
| 64-42-bdf2-1e-06-K1 | 0.25 | 4 | aligned | v | 2.29319534e-05 | 2.29319535e-05 | 1 |
| 64-42-bdf2-1e-06-K1 | 0.5 | 4 | raw | u | 8.79862908e-05 | 8.79862911e-05 | 1 |
| 64-42-bdf2-1e-06-K1 | 0.5 | 4 | raw | v | 4.27984148e-05 | 4.27984149e-05 | 1 |
| 64-42-bdf2-1e-06-K1 | 0.5 | 4 | aligned | u | 2.31255613e-05 | 2.31255614e-05 | 1 |
| 64-42-bdf2-1e-06-K1 | 0.5 | 4 | aligned | v | 1.13801996e-05 | 1.13801997e-05 | 1 |
| 64-42-bdf2-1e-06-K1 | 1 | 4 | raw | u | 7.34731075e-05 | 7.34731078e-05 | 1 |
| 64-42-bdf2-1e-06-K1 | 1 | 4 | raw | v | 3.56771607e-05 | 3.56771608e-05 | 1 |
| 64-42-bdf2-1e-06-K1 | 1 | 4 | aligned | u | 4.67675011e-06 | 4.67675991e-06 | 1.0000021 |
| 64-42-bdf2-1e-06-K1 | 1 | 4 | aligned | v | 2.31150891e-06 | 2.31151297e-06 | 1.00000176 |
| 64-42-bdf2-1e-06-K1 | 2 | 4 | raw | u | 7.08555296e-05 | 7.08555298e-05 | 1 |
| 64-42-bdf2-1e-06-K1 | 2 | 4 | raw | v | 3.41187699e-05 | 3.411877e-05 | 1 |
| 64-42-bdf2-1e-06-K1 | 2 | 4 | aligned | u | 6.23982986e-07 | 6.23984506e-07 | 1.00000244 |
| 64-42-bdf2-1e-06-K1 | 2 | 4 | aligned | v | 3.07817774e-07 | 3.07818414e-07 | 1.00000208 |
| 64-42-bdf2-1e-06-K1 | 5 | 4 | raw | u | 7.04647701e-05 | 7.04937041e-05 | 1.00041062 |
| 64-42-bdf2-1e-06-K1 | 5 | 4 | raw | v | 3.38816008e-05 | 3.38991446e-05 | 1.0005178 |
| 64-42-bdf2-1e-06-K1 | 5 | 4 | aligned | u | 3.8212373e-08 | 8.11621309e-08 | 2.12397515 |
| 64-42-bdf2-1e-06-K1 | 5 | 4 | aligned | v | 1.88513031e-08 | 4.00402939e-08 | 2.1240067 |
| 64-42-cn-0.0001-K0 | 0.25 | 4 | raw | u | 0.000753986946 | 0.000753986946 | 1 |
| 64-42-cn-0.0001-K0 | 0.25 | 4 | raw | v | 0.000369229305 | 0.000369229305 | 1 |
| 64-42-cn-0.0001-K0 | 0.25 | 4 | aligned | u | 0.000660631818 | 0.000660631818 | 1 |
| 64-42-cn-0.0001-K0 | 0.25 | 4 | aligned | v | 0.000331567467 | 0.000331567467 | 1 |
| 64-42-cn-0.0001-K0 | 0.5 | 4 | raw | u | 0.000329228818 | 0.000329228818 | 1 |
| 64-42-cn-0.0001-K0 | 0.5 | 4 | raw | v | 0.000156633613 | 0.000156633613 | 1 |
| 64-42-cn-0.0001-K0 | 0.5 | 4 | aligned | u | 0.000248537801 | 0.000248537801 | 1 |
| 64-42-cn-0.0001-K0 | 0.5 | 4 | aligned | v | 0.000123243747 | 0.000123243747 | 1 |
| 64-42-cn-0.0001-K0 | 1 | 4 | raw | u | 0.000199895511 | 0.000199895523 | 1.00000006 |
| 64-42-cn-0.0001-K0 | 1 | 4 | raw | v | 9.17094812e-05 | 9.17094835e-05 | 1.00000002 |
| 64-42-cn-0.0001-K0 | 1 | 4 | aligned | u | 5.56149005e-05 | 5.56149083e-05 | 1.00000014 |
| 64-42-cn-0.0001-K0 | 1 | 4 | aligned | v | 2.74953747e-05 | 2.74953781e-05 | 1.00000013 |
| 64-42-cn-0.0001-K0 | 2 | 4 | raw | u | 0.000189103092 | 0.000189126787 | 1.0001253 |
| 64-42-cn-0.0001-K0 | 2 | 4 | raw | v | 8.72640506e-05 | 8.72782686e-05 | 1.00016293 |
| 64-42-cn-0.0001-K0 | 2 | 4 | aligned | u | 2.71522456e-06 | 3.10777841e-06 | 1.14457509 |
| 64-42-cn-0.0001-K0 | 2 | 4 | aligned | v | 1.33944314e-06 | 1.53306016e-06 | 1.14455038 |
| 64-42-cn-0.0001-K0 | 5 | 4 | raw | u | 0.00018914149 | 0.000189141502 | 1.00000006 |
| 64-42-cn-0.0001-K0 | 5 | 4 | raw | v | 8.72254385e-05 | 8.72254423e-05 | 1.00000004 |
| 64-42-cn-0.0001-K0 | 5 | 4 | aligned | u | 1.89400737e-10 | 2.12781857e-10 | 1.12344788 |
| 64-42-cn-0.0001-K0 | 5 | 4 | aligned | v | 9.05932847e-11 | 1.01391577e-10 | 1.11919529 |
| 64-42-cn-0.0001-K1 | 0.25 | 4 | raw | u | 0.000753986946 | 0.000753986946 | 1 |
| 64-42-cn-0.0001-K1 | 0.25 | 4 | raw | v | 0.000369229305 | 0.000369229305 | 1 |
| 64-42-cn-0.0001-K1 | 0.25 | 4 | aligned | u | 0.000660631818 | 0.000660631818 | 1 |
| 64-42-cn-0.0001-K1 | 0.25 | 4 | aligned | v | 0.000331567467 | 0.000331567468 | 1 |
| 64-42-cn-0.0001-K1 | 0.5 | 4 | raw | u | 0.000329228817 | 0.000329228817 | 1 |
| 64-42-cn-0.0001-K1 | 0.5 | 4 | raw | v | 0.000156633613 | 0.000156633613 | 1 |
| 64-42-cn-0.0001-K1 | 0.5 | 4 | aligned | u | 0.0002485378 | 0.0002485378 | 1 |
| 64-42-cn-0.0001-K1 | 0.5 | 4 | aligned | v | 0.000123243747 | 0.000123243747 | 1 |
| 64-42-cn-0.0001-K1 | 1 | 4 | raw | u | 0.000199895516 | 0.000199895516 | 1 |
| 64-42-cn-0.0001-K1 | 1 | 4 | raw | v | 9.17094844e-05 | 9.17094844e-05 | 1 |
| 64-42-cn-0.0001-K1 | 1 | 4 | aligned | u | 5.56149118e-05 | 5.56149118e-05 | 1 |
| 64-42-cn-0.0001-K1 | 1 | 4 | aligned | v | 2.74953813e-05 | 2.74953813e-05 | 1 |
| 64-42-cn-0.0001-K1 | 2 | 4 | raw | u | 0.000189656955 | 0.000189656957 | 1.00000001 |
| 64-42-cn-0.0001-K1 | 2 | 4 | raw | v | 8.7596602e-05 | 8.75966025e-05 | 1.00000001 |
| 64-42-cn-0.0001-K1 | 2 | 4 | aligned | u | 1.18435574e-05 | 1.18435581e-05 | 1.00000006 |
| 64-42-cn-0.0001-K1 | 2 | 4 | aligned | v | 5.8427021e-06 | 5.84270244e-06 | 1.00000006 |
| 64-42-cn-0.0001-K1 | 5 | 4 | raw | u | 0.000189141279 | 0.000189141364 | 1.00000045 |
| 64-42-cn-0.0001-K1 | 5 | 4 | raw | v | 8.72254197e-05 | 8.72254301e-05 | 1.00000012 |
| 64-42-cn-0.0001-K1 | 5 | 4 | aligned | u | 3.05913398e-09 | 4.89254708e-09 | 1.59932422 |
| 64-42-cn-0.0001-K1 | 5 | 4 | aligned | v | 1.51298656e-09 | 2.41323702e-09 | 1.59501551 |
| 64-42-cn-1e-06-K0 | 0.25 | 4 | raw | u | 9.87922238e-05 | 9.87922239e-05 | 1 |
| 64-42-cn-1e-06-K0 | 0.25 | 4 | raw | v | 4.8409991e-05 | 4.8409991e-05 | 1 |
| 64-42-cn-1e-06-K0 | 0.25 | 4 | aligned | u | 4.14662794e-05 | 4.14662794e-05 | 1 |
| 64-42-cn-1e-06-K0 | 0.25 | 4 | aligned | v | 2.07296661e-05 | 2.07296661e-05 | 1 |
| 64-42-cn-1e-06-K0 | 0.5 | 4 | raw | u | 8.07310166e-05 | 8.07310166e-05 | 1 |
| 64-42-cn-1e-06-K0 | 0.5 | 4 | raw | v | 3.97619893e-05 | 3.97619893e-05 | 1 |
| 64-42-cn-1e-06-K0 | 0.5 | 4 | aligned | u | 1.59238439e-05 | 1.59238439e-05 | 1 |
| 64-42-cn-1e-06-K0 | 0.5 | 4 | aligned | v | 7.85255706e-06 | 7.85255708e-06 | 1 |
| 64-42-cn-1e-06-K0 | 1 | 4 | raw | u | 7.10777374e-05 | 7.10777848e-05 | 1.00000067 |
| 64-42-cn-1e-06-K0 | 1 | 4 | raw | v | 3.46734667e-05 | 3.46734954e-05 | 1.00000083 |
| 64-42-cn-1e-06-K0 | 1 | 4 | aligned | u | 2.87861776e-06 | 2.87868848e-06 | 1.00002457 |
| 64-42-cn-1e-06-K0 | 1 | 4 | aligned | v | 1.42244617e-06 | 1.42247962e-06 | 1.00002352 |
| 64-42-cn-1e-06-K0 | 2 | 4 | raw | u | 6.92261988e-05 | 6.92262005e-05 | 1.00000002 |
| 64-42-cn-1e-06-K0 | 2 | 4 | raw | v | 3.3639266e-05 | 3.36392668e-05 | 1.00000002 |
| 64-42-cn-1e-06-K0 | 2 | 4 | aligned | u | 2.06467888e-07 | 2.06470166e-07 | 1.00001103 |
| 64-42-cn-1e-06-K0 | 2 | 4 | aligned | v | 1.0185617e-07 | 1.01857889e-07 | 1.00001688 |
| 64-42-cn-1e-06-K0 | 5 | 4 | raw | u | 6.91439658e-05 | 6.91440088e-05 | 1.00000062 |
| 64-42-cn-1e-06-K0 | 5 | 4 | raw | v | 3.35560571e-05 | 3.35560761e-05 | 1.00000056 |
| 64-42-cn-1e-06-K0 | 5 | 4 | aligned | u | 1.140242e-10 | 1.59479226e-10 | 1.39864368 |
| 64-42-cn-1e-06-K0 | 5 | 4 | aligned | v | 5.37566178e-11 | 7.80765043e-11 | 1.4524073 |
| 64-42-cn-1e-06-K1 | 0.25 | 4 | raw | u | 9.87922238e-05 | 9.87922239e-05 | 1 |
| 64-42-cn-1e-06-K1 | 0.25 | 4 | raw | v | 4.8409991e-05 | 4.8409991e-05 | 1 |
| 64-42-cn-1e-06-K1 | 0.25 | 4 | aligned | u | 4.14662794e-05 | 4.14662794e-05 | 1 |
| 64-42-cn-1e-06-K1 | 0.25 | 4 | aligned | v | 2.07296661e-05 | 2.07296661e-05 | 1 |
| 64-42-cn-1e-06-K1 | 0.5 | 4 | raw | u | 8.07310166e-05 | 8.07310166e-05 | 1 |
| 64-42-cn-1e-06-K1 | 0.5 | 4 | raw | v | 3.97619893e-05 | 3.97619893e-05 | 1 |
| 64-42-cn-1e-06-K1 | 0.5 | 4 | aligned | u | 1.59238439e-05 | 1.59238439e-05 | 1 |
| 64-42-cn-1e-06-K1 | 0.5 | 4 | aligned | v | 7.85255706e-06 | 7.85255708e-06 | 1 |
| 64-42-cn-1e-06-K1 | 1 | 4 | raw | u | 7.1077767e-05 | 7.10777924e-05 | 1.00000036 |
| 64-42-cn-1e-06-K1 | 1 | 4 | raw | v | 3.46734847e-05 | 3.46735001e-05 | 1.00000045 |
| 64-42-cn-1e-06-K1 | 1 | 4 | aligned | u | 2.87865932e-06 | 2.87869518e-06 | 1.00001246 |
| 64-42-cn-1e-06-K1 | 1 | 4 | aligned | v | 1.42246675e-06 | 1.42248314e-06 | 1.00001152 |
| 64-42-cn-1e-06-K1 | 2 | 4 | raw | u | 6.92261998e-05 | 6.92262006e-05 | 1.00000001 |
| 64-42-cn-1e-06-K1 | 2 | 4 | raw | v | 3.36392663e-05 | 3.36392668e-05 | 1.00000001 |
| 64-42-cn-1e-06-K1 | 2 | 4 | aligned | u | 2.06468879e-07 | 2.06470425e-07 | 1.00000749 |
| 64-42-cn-1e-06-K1 | 2 | 4 | aligned | v | 1.01857252e-07 | 1.01858072e-07 | 1.00000805 |
| 64-42-cn-1e-06-K1 | 5 | 4 | raw | u | 6.91425195e-05 | 6.91432906e-05 | 1.00001115 |
| 64-42-cn-1e-06-K1 | 5 | 4 | raw | v | 3.35565006e-05 | 3.35569571e-05 | 1.0000136 |
| 64-42-cn-1e-06-K1 | 5 | 4 | aligned | u | 1.18319793e-09 | 2.3062367e-09 | 1.94915545 |
| 64-42-cn-1e-06-K1 | 5 | 4 | aligned | v | 5.84701099e-10 | 1.13799699e-09 | 1.94628845 |

### S0.7 host flags

| Job | CPU | avx2 | avx512f | avx512dq | avx512vl | fma |
| --- | --- | --- | --- | --- | --- | --- |
| analysis | AMD EPYC 9V45 96-Core Processor | True | True | True | True | True |
| pc-c1-a5-ref-128-42-L2 | AMD EPYC 7763 64-Core Processor | True | False | False | False | True |
| pc-c1-a5-ref-128-42-L3 | AMD EPYC 9V45 96-Core Processor | True | True | True | True | True |
| pc-c1-a5-ref-128-42-L4 | Intel(R) Xeon(R) 6975P-C | True | True | True | True | True |
| pc-c1-a5-ref-64-42-L2 | INTEL(R) XEON(R) PLATINUM 8573C | True | True | True | True | True |
| pc-c1-a5-ref-64-42-L3 | AMD EPYC 7763 64-Core Processor | True | False | False | False | True |
| pc-c1-a5-ref-64-42-L4 | AMD EPYC 9V45 96-Core Processor | True | True | True | True | True |
| pc-c1-a5-ref-64-43-L2 | AMD EPYC 7763 64-Core Processor | True | False | False | False | True |
| pc-c1-a5-ref-64-43-L3 | AMD EPYC 9V74 80-Core Processor | True | True | True | True | True |
| pc-c1-a5-ref-64-43-L4 | Intel(R) Xeon(R) 6975P-C | True | True | True | True | True |
| pc-c1-a5-ref-64-44-L2 | Intel(R) Xeon(R) 6975P-C | True | True | True | True | True |
| pc-c1-a5-ref-64-44-L3 | AMD EPYC 9V74 80-Core Processor | True | True | True | True | True |
| pc-c1-a5-ref-64-44-L4 | AMD EPYC 7763 64-Core Processor | True | False | False | False | True |
| pc-c1-a5-yard-bdf2-1e-4 | AMD EPYC 9V45 96-Core Processor | True | True | True | True | True |
| pc-c1-a5-yard-bdf2-1e-6 | Intel(R) Xeon(R) 6973P-C | True | True | True | True | True |
| pc-c1-a5-yard-cn-1e-4 | AMD EPYC 7763 64-Core Processor | True | False | False | False | True |
| pc-c1-a5-yard-cn-1e-6 | INTEL(R) XEON(R) PLATINUM 8573C | True | True | True | True | True |

### Pre-hook mismatches

| Producing outcome | Previous outcome | Relative-size bin | Count |
| --- | --- | --- | --- |
| accepted | first attempt | ≤ 1e-15 | 0 |
| accepted | first attempt | ≤ 1e-12 | 0 |
| accepted | first attempt | ≤ 1e-6 | 0 |
| accepted | first attempt | > 1e-6 | 0 |
| accepted | accepted | ≤ 1e-15 | 3279 |
| accepted | accepted | ≤ 1e-12 | 0 |
| accepted | accepted | ≤ 1e-6 | 0 |
| accepted | accepted | > 1e-6 | 0 |
| accepted | rejected | ≤ 1e-15 | 65 |
| accepted | rejected | ≤ 1e-12 | 0 |
| accepted | rejected | ≤ 1e-6 | 0 |
| accepted | rejected | > 1e-6 | 0 |
| rejected | first attempt | ≤ 1e-15 | 0 |
| rejected | first attempt | ≤ 1e-12 | 0 |
| rejected | first attempt | ≤ 1e-6 | 0 |
| rejected | first attempt | > 1e-6 | 0 |
| rejected | accepted | ≤ 1e-15 | 0 |
| rejected | accepted | ≤ 1e-12 | 0 |
| rejected | accepted | ≤ 1e-6 | 0 |
| rejected | accepted | > 1e-6 | 0 |
| rejected | rejected | ≤ 1e-15 | 4 |
| rejected | rejected | ≤ 1e-12 | 0 |
| rejected | rejected | ≤ 1e-6 | 0 |
| rejected | rejected | > 1e-6 | 0 |
