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
