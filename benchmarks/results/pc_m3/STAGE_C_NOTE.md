# PC-M3 Stage C

Descriptive replays only. No trajectory was integrated, and no hypothesis was tested.
The sample is the saved Stage A selection. All four arms were replayed on the
laptop CPU (AMD Ryzen 7 5800H). G0 and G1 use the same Schnakenberg model and boundary
refill, but set the ghost rows of the RHS to zero after evaluation. A0 and A1
are the same-session padded references.

Source: `stage_c.json`, `/sample`, `/host` and `/ghost_coupling/attempts`.

## C1. Ghost decoupling

| Arm | Cohort | Rescued or accepted replay | Newton | Krylov | JVPs | P applies | Residuals |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | R_S | 0 / 40 | 5.5 | 330.0 | 352.0 | 357.5 | 23.5 |
| A0 | R_A | 20 / 20 | 2.0 | 60.0 | 64.0 | 65.0 | 6.0 |
| A1 | R_S | 40 / 40 | 4.0 | 188.0 | 196.0 | 200.0 | 10.0 |
| A1 | R_A | 20 / 20 | 2.0 | 47.5 | 49.5 | 50.5 | 6.0 |
| G0 | R_S | 11 / 40 | 8.0 | 450.5 | 481.5 | 489.5 | 26.5 |
| G0 | R_A | 19 / 20 | 3.0 | 61.0 | 67.0 | 69.0 | 8.0 |
| G1 | R_S | 40 / 40 | 4.0 | 150.0 | 158.0 | 162.0 | 10.0 |
| G1 | R_A | 20 / 20 | 2.0 | 46.5 | 51.5 | 54.0 | 6.0 |

Source: `stage_c.json`, `/arms`.

G0 did not pass the accepted-sample replay of attempt 11030 in `schnakenberg_64_periodic_cn_1e-06_D1`. The auxiliary solve did not converge.

Source: `stage_c.json`, `/G0_accepted_sample_failures`.

The work columns are medians of the primary-plus-auxiliary counts per attempt.
A rescue or accepted replay needs two converged finite candidates and error ratio at most one.
The controller's own error norm already ignores padding. An independent interior
calculation agrees exactly on all saved replays. The diagnostic recomputation
of selected residuals does not enter the solver work counters.

Source: `stage_c.json`, `/ghost_coupling/attempts`.

| Solve | Within tolerance / compared | Max interior absolute L2 | Max relative L2 |
| --- | --- | --- | --- |
| primary | 19 / 19 | 5.92545e-10 | 5.72308e-12 |
| auxiliary | 19 / 19 | 2.06084e-09 | 1.99045e-11 |

Source: `stage_c.json`, `/interior_equivalence`.

The equivalence comparison uses both converged arms on the accepted sample. The
comparison threshold is the absolute Newton tolerance, not a relative state
tolerance. Equality of the interior equations does not require the two inexact
solves to terminate at identical iterates.

Source: `stage_c.json`, `/ghost_coupling/equivalence`.

| Arm | Cohort | With ghost share | Median share of ‖M b‖ | p90 | Exhausted corrections |
| --- | --- | --- | --- | --- | --- |
| A0 | R_S | 273 | 0.930541 | 0.999835 | 273 |
| A0 | R_A | 58 | 0.97269 | 0.999355 | 36 |
| A1 | R_S | 157 | 0.956549 | 0.999944 | 136 |
| A1 | R_A | 40 | 0.985687 | 0.999589 | 5 |
| G0 | R_S | 346 | 0 | 0.0015709 | 326 |
| G0 | R_A | 62 | 0 | 1 | 31 |
| G1 | R_S | 149 | 0 | 1 | 112 |
| G1 | R_A | 49 | 0 | 1 | 6 |

Source: `stage_c.json`, `/ghost_rhs_share`.

For A0, the ghost share of the final Newton residual has median 0.000485583 and p90 0.100321 over 309 exhausted or stagnated corrections with finite ratios.
These are ratios of Euclidean norms, not squared-norm fractions.

Source: `stage_c.json`, `/A0_failed_correction_residual_ghost_share`.

## C2. Active-prefix orthogonalisation

The prototype changes only the two projection passes, using static active-prefix
buckets. It keeps the full Givens and triangular-solve storage. No core routine
was changed. Both small non-normal fixtures (real and complex) were checked.

On 80 first-primary cycle comparisons from the 40 saved R_S
systems, 80 have identical iteration counts. The maximum relative
iterate difference among the finite same-count comparisons is 5.9332e-07.
50 of 80 same-count comparisons agree within 1e-12.
The prototype fails the numerical agreement check on the real systems,
despite matching every iteration count. M′ therefore describes only this prototype.

Source: `stage_c.json`, `/cycle_fixture_summary` and `/cycle_fixtures`.

## M′. Fixed-count cycle microbenchmark

Same systems and absolute stopping tolerances as M. Measured calls were warmed
and synchronised. The core and bucketed cycle led in alternating paired
repetitions. These are cycle measurements, not trajectory timings.

| N | m | k | Core median s | Core IQR s | Variant median s | Variant IQR s | Core/variant median | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 64 | 10 | 5 | 0.000871916 | 0.000169443 | 0.000950735 | 0.000168002 | 0.917097 | complete |
| 64 | 20 | 5 | 0.00117449 | 0.000313151 | 0.00105302 | 0.000315195 | 1.11535 | complete |
| 64 | 30 | 5 | 0.00120095 | 0.000299936 | 0.00104116 | 0.000213774 | 1.15348 | complete |
| 64 | 50 | 5 | 0.00168123 | 0.000442854 | 0.00127075 | 0.000303705 | 1.32302 | complete |
| 64 | 80 | 5 | 0.00203515 | 0.000418923 | 0.00134125 | 0.000219394 | 1.51736 | complete |
| 64 | 20 | 20 | 0.00362492 | 0.000688238 | 0.00398694 | 0.000560954 | 0.909199 | complete |
| 64 | 30 | 20 | 0.00414565 | 0.000969042 | 0.00411507 | 0.000552979 | 1.00743 | complete |
| 64 | 50 | 20 | 0.00664779 | 0.00880542 | 0.00502037 | 0.00775785 | 1.32416 | complete |
| 64 | 80 | 20 | 0.0063389 | 0.00110993 | 0.00483324 | 0.00061136 | 1.31152 | complete |
| 128 | 10 | 5 | 0.00429701 | 0.00205452 | 0.00456772 | 0.00304104 | 0.940733 | complete |
| 128 | 20 | 5 | 0.00447661 | 0.00057975 | 0.00419473 | 0.000578335 | 1.0672 | complete |
| 128 | 30 | 5 | 0.00713322 | 0.000912174 | 0.00610617 | 0.00109975 | 1.1682 | complete |
| 128 | 50 | 5 | 0.0122913 | 0.00136332 | 0.00902461 | 0.000716513 | 1.36197 | complete |
| 128 | 80 | 5 | 0.0343667 | 0.00262769 | 0.018051 | 0.000980339 | 1.90386 | complete |
| 128 | 20 | 20 | 0.0162049 | 0.00169072 | 0.0177762 | 0.0013465 | 0.911604 | complete |
| 128 | 30 | 20 | 0.0217389 | 0.00214969 | 0.0197322 | 0.00177107 | 1.10169 | complete |
| 128 | 50 | 20 | 0.0322612 | 0.00299673 | 0.0245023 | 0.0011952 | 1.31666 | complete |
| 128 | 80 | 20 | 0.0918276 | 0.00612767 | 0.0343371 | 0.00201132 | 2.6743 | complete |

Source: `stage_c.json`, `/M_prime`.

The extra ghost diagnostic matched Stage A's traced solve bitwise on the small
replay fixture. The existing Stage A trace and the untraced PC-M2 solve differed
in last-bit rounding on that fixture, with the same convergence and work counts.

Source: `stage_c.json`, `/smoke_trace_verification`.
