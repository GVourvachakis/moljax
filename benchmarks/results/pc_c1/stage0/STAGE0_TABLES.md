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
