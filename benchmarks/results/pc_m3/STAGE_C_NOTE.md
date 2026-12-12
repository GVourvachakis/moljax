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

## C2′/M″. Rounding sensitivity and reusable basis storage

The agreement check repeats the Stage C cycles on the same saved systems. It applies a fixed-seed, componentwise uniform relative perturbation of half-width 1e-15 to the core right-hand side. Seed 20261211. The history is the sequence of projected GMRES residual norms. The metric is the maximum of the pointwise absolute differences divided by the unperturbed core values. Iterate differences use the relative Euclidean norm.

Source: `stage_c_refinement.json`, `/agreement`.

| Cases | Cycle | Identical counts | History passes | Iterate passes | All three |
| --- | --- | ---: | ---: | ---: | ---: |
| Saved cycles | Original | 80/80 | 80/80 | 79/80 | 79/80 |
| Saved cycles | Complete | 80/80 | 80/80 | 79/80 | 79/80 |
| Fixtures | Original | 3/3 | 3/3 | 3/3 | 3/3 |
| Fixtures | Complete | 3/3 | 3/3 | 3/3 | 3/3 |

Source: `stage_c_refinement.json`, `/counts`.

The complete cycle receives a reusable basis. In M″, the jitted caller donates the buffer and passes the resulting buffer to the next cycle. Both projections and the final combination select a bucket by active count. Lanes beyond the active prefix gather the already-written first row and contribute zero. The NaN check poisoned the unused buffer.

The poison check passed 80/80 saved cycles and 3/3 fixtures.

Source: `stage_c_refinement.json`, `/agreement/real_cycles` and `/agreement/fixtures`.

The Stage D gate failed.

Source: `stage_c_refinement.json`, `/stage_d_gate_pass`.

At `schnakenberg_64_periodic_bdf2_1e-06_D1`, attempt 19747, m = 50, the complete cycle had a relative iterate difference of 2.0641e-10 against a limit of 7.7613e-13. Its maximum relative history difference was 8.0389e-05 against a limit of 0.00018988. Both cycles took 50 iterations.

Source: `stage_c_refinement.json`, `/agreement/real_cycles/79`.

### M″ cycle timings

Cells show median ± IQR in milliseconds over 50 synchronised calls. The warm-up checks the actual stopping count and residual before timing. The last six cells compare core at restart 20 with the complete variant at restart 50. At warm-up the donated complete-variant basis was reused in 24/24 cells.

| N | Group | Core m | Complete m | k | Core | Original prototype | Complete | Status |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 64 | M | 10 | 10 | 5 | 0.73242 ± 0.1491 | 0.82736 ± 0.11898 | 0.80387 ± 0.14088 | complete |
| 64 | M | 20 | 20 | 5 | 0.93434 ± 0.15002 | 0.89057 ± 0.15855 | 0.81494 ± 0.064104 | complete |
| 64 | M | 30 | 30 | 5 | 1.0266 ± 0.20809 | 0.88509 ± 0.14409 | 0.83528 ± 0.13893 | complete |
| 64 | M | 50 | 50 | 5 | 1.4574 ± 0.40764 | 1.0672 ± 0.27175 | 0.92388 ± 0.20716 | complete |
| 64 | M | 80 | 80 | 5 | 1.8962 ± 0.74901 | 1.3289 ± 0.47417 | 0.97654 ± 0.20539 | complete |
| 64 | M | 20 | 20 | 20 | 3.2163 ± 0.35828 | 3.607 ± 0.58285 | 3.7839 ± 0.5357 | complete |
| 64 | M | 30 | 30 | 20 | 3.6494 ± 0.20458 | 3.5732 ± 0.47229 | 3.8336 ± 0.54157 | complete |
| 64 | M | 50 | 50 | 20 | 4.8885 ± 0.42602 | 4.0505 ± 0.53101 | 3.8658 ± 0.46668 | complete |
| 64 | M | 80 | 80 | 20 | 5.8036 ± 0.62038 | 4.4725 ± 0.4865 | 4.1641 ± 0.44151 | complete |
| 64 | control_overhead | 20 | 50 | 3 | 0.61033 ± 0.12018 | — | 0.54972 ± 0.066796 | complete |
| 64 | control_overhead | 20 | 50 | 5 | 0.96325 ± 0.22341 | — | 0.87278 ± 0.092978 | complete |
| 64 | control_overhead | 20 | 50 | 20 | 3.24 ± 0.35569 | — | 4.1302 ± 0.59459 | complete |
| 128 | M | 10 | 10 | 5 | 2.9594 ± 0.50534 | 3.1011 ± 0.31364 | 3.155 ± 0.35779 | complete |
| 128 | M | 20 | 20 | 5 | 3.6414 ± 0.27244 | 3.9317 ± 0.62339 | 3.419 ± 0.29732 | complete |
| 128 | M | 30 | 30 | 5 | 5.933 ± 0.58761 | 4.9593 ± 0.79587 | 3.4785 ± 0.27821 | complete |
| 128 | M | 50 | 50 | 5 | 11.043 ± 1.7388 | 8.3164 ± 0.74634 | 3.6471 ± 0.60809 | complete |
| 128 | M | 80 | 80 | 5 | 29.2 ± 2.6539 | 15.444 ± 2.2484 | 3.8382 ± 0.45126 | complete |
| 128 | M | 20 | 20 | 20 | 13.399 ± 1.0803 | 14.648 ± 1.4123 | 15.112 ± 1.4049 | complete |
| 128 | M | 30 | 30 | 20 | 17.654 ± 1.2042 | 16.855 ± 1.3441 | 16.395 ± 1.3436 | complete |
| 128 | M | 50 | 50 | 20 | 27.781 ± 4.8086 | 21.761 ± 2.5595 | 16.749 ± 2.077 | complete |
| 128 | M | 80 | 80 | 20 | 78.364 ± 6.5148 | 28.673 ± 1.4811 | 16.48 ± 1.6412 | complete |
| 128 | control_overhead | 20 | 50 | 3 | 2.4825 ± 0.47866 | — | 2.1486 ± 0.37553 | complete |
| 128 | control_overhead | 20 | 50 | 5 | 3.8006 ± 0.46551 | — | 3.3526 ± 0.36722 | complete |
| 128 | control_overhead | 20 | 50 | 20 | 14.281 ± 1.2329 | — | 16.752 ± 1.3438 | complete |

Source: `stage_c_refinement.json`, `/micro/rows`.

## C‴. Permutation-calibrated agreement and whole-solve timing

Core was compared with the earlier complete variant and the final variant on the same saved cycles and fixtures.
The final variant uses buckets of eight rows capped at m + 1. Its outer GMRES solve allocates the basis after the initial left-preconditioned residual and before the restart loop. The restart cycles share that allocation within the solve.
The reference includes the recorded RHS perturbation and a core run on a permuted system. The permutation seed is recorded below the agreement records.

Source: `stage_c_final.json`, `/agreement/seed`, `/agreement/allocation`, and `/agreement/real_cycles`.

| Variant | Saved cycles passing | Fixtures passing |
|---|---:|---:|
| complete | 80/80 | 3/3 |
| final | 80/80 | 3/3 |

Source: `stage_c_final.json`, `/agreement/real_cycles` and `/agreement/fixtures`.

The Stage D gate passed. NaN-poisoned inactive rows produced the same finite result in 83 of 83 comparisons.

Source: `stage_c_final.json`, `/agreement/gate_pass`, `/agreement/real_cycles`, and `/agreement/fixtures`.

| System group | Systems | Core 20 | Core 50 | Final 20 | Final 50 |
|---|---:|---:|---:|---:|---:|
| gray_scott | 5 | 1.000 | 1.339 | 0.938 | 0.928 |
| hopf | 5 | 1.000 | 1.398 | 0.960 | 0.962 |
| turing | 5 | 1.000 | 1.379 | 0.948 | 0.948 |
| schnakenberg R_A | 5 | 1.000 | 1.027 | 1.098 | 0.897 |
| schnakenberg R_S | 5 | 1.000 | 1.096 | 1.148 | 1.147 |

Each entry is the median of the per-system median wall-time ratios to core with restart 20. Both restart settings use a budget of 50. The four solves were interleaved after warm-up, with 50 synchronised calls per solve and per system. Raw samples, medians and IQRs are in the solve records.

Source: `stage_c_final.json`, `/S/groups`, `/S/rows`, and `/S/repetitions`.

### Comparisons within a factor of two of a limit

| Case | Attempt | m | Core / permuted / complete / final k | s_b^x / s_P^x | s_b^h / s_P^h | Complete / final iterate difference | Complete / final history difference | True relative residual, core / permuted / complete / final |
|---|---:|---:|---|---|---|---|---|---|
| cn_0.0001_D1 | 3759 | 50 | 46 / 46 / 46 / 46 | 1.6749e-10 / 6.571e-11 | 1.9367e-05 / 1.0058e-05 | 0 / 0 | 0 / 0 | 7.702e-07 / 7.702e-07 / 7.702e-07 / 7.702e-07 |
| cn_0.0001_D1 | 3859 | 50 | 43 / 43 / 43 / 43 | 6.6153e-10 / 1.42e-09 | 8.0543e-06 / 7.0737e-06 | 0 / 0 | 0 / 0 | 9.0379e-07 / 9.0379e-07 / 9.0379e-07 / 9.0379e-07 |
| cn_0.0001_D1 | 3907 | 50 | 42 / 42 / 42 / 42 | 5.693e-10 / 1.3763e-09 | 1.6712e-05 / 9.441e-06 | 0 / 0 | 0 / 0 | 8.3368e-07 / 8.3367e-07 / 8.3368e-07 / 8.3368e-07 |
| cn_0.0001_D1 | 4443 | 50 | 46 / 46 / 46 / 46 | 1.2686e-10 / 2.6765e-10 | 2.6524e-05 / 7.1283e-05 | 0 / 0 | 0 / 0 | 7.3647e-07 / 7.3647e-07 / 7.3647e-07 / 7.3647e-07 |
| cn_0.0001_D1 | 5142 | 50 | 41 / 41 / 41 / 41 | 6.6729e-13 / 1.9222e-11 | 1.7886e-05 / 4.2044e-06 | 0 / 0 | 0 / 0 | 9.2105e-07 / 9.2105e-07 / 9.2105e-07 / 9.2105e-07 |
| cn_0.0001_D1 | 6110 | 50 | 48 / 48 / 48 / 48 | 3.8949e-08 / 3.007e-08 | 6.302e-06 / 2.1117e-05 | 0 / 0 | 0 / 0 | 7.2132e-07 / 7.2132e-07 / 7.2132e-07 / 7.2132e-07 |
| cn_0.0001_D1 | 9287 | 50 | 46 / 46 / 46 / 46 | 4.4277e-11 / 3.2535e-11 | 5.6059e-06 / 4.3878e-06 | 0 / 0 | 0 / 0 | 8.6804e-07 / 8.6804e-07 / 8.6804e-07 / 8.6804e-07 |
| cn_0.0001_D1 | 11152 | 50 | 47 / 47 / 47 / 47 | 2.7396e-11 / 8.445e-12 | 1.1348e-05 / 2.8425e-05 | 0 / 0 | 0 / 0 | 6.7035e-07 / 6.7035e-07 / 6.7035e-07 / 6.7035e-07 |
| cn_1e-06_D1 | 6363 | 50 | 49 / 49 / 49 / 49 | 1.4516e-09 / 2.5263e-09 | 0.00056943 / 0.00074519 | 0 / 0 | 0 / 0 | 6.8681e-07 / 6.8682e-07 / 6.8681e-07 / 6.8681e-07 |
| cn_1e-06_D1 | 7693 | 50 | 48 / 48 / 48 / 48 | 1.3435e-12 / 2.2829e-12 | 0.0014265 / 0.001582 | 0 / 0 | 0 / 0 | 6.4522e-07 / 6.4522e-07 / 6.4522e-07 / 6.4522e-07 |
| cn_1e-06_D1 | 7770 | 50 | 47 / 47 / 47 / 47 | 2.1901e-11 / 1.036e-11 | 0.00034813 / 0.00011954 | 0 / 0 | 0 / 0 | 6.6311e-07 / 6.6311e-07 / 6.6311e-07 / 6.6311e-07 |
| cn_1e-06_D1 | 8774 | 50 | 49 / 49 / 49 / 49 | 4.8216e-11 / 3.3326e-11 | 0.0003532 / 0.00015491 | 0 / 0 | 0 / 0 | 7.4274e-07 / 7.4274e-07 / 7.4274e-07 / 7.4274e-07 |
| bdf2_0.0001_D1 | 2008 | 50 | 50 / 50 / 50 / 50 | 2.1746e-13 / 9.6536e-13 | 3.444e-05 / 0.00017773 | 5.2368e-13 / 5.2368e-13 | 2.2564e-05 / 2.2564e-05 | 8.5505e-07 / 8.5505e-07 / 8.5505e-07 / 8.5505e-07 |
| bdf2_0.0001_D1 | 4642 | 20 | 20 / 20 / 20 / 20 | 1.6059e-13 / 1.304e-13 | 4.3643e-13 / 2.0839e-13 | 1.3022e-12 / 1.3022e-12 | 5.5905e-12 / 5.5905e-12 | 0.015771 / 0.015771 / 0.015771 / 0.015771 |
| bdf2_0.0001_D1 | 9116 | 50 | 50 / 50 / 50 / 50 | 2.6248e-10 / 3.2696e-10 | 0.00021346 / 0.00069191 | 1.8755e-10 / 1.8755e-10 | 0.00029245 / 0.00029245 | 7.9052e-07 / 7.9051e-07 / 7.9052e-07 / 7.9052e-07 |
| bdf2_1e-06_D1 | 5903 | 50 | 33 / 33 / 33 / 33 | 4.7565e-11 / 4.8988e-11 | 8.2354e-05 / 0.00013445 | 3.9377e-11 / 3.9377e-11 | 6.4431e-05 / 6.4431e-05 | 9.5635e-07 / 9.5635e-07 / 9.5635e-07 / 9.5635e-07 |
| bdf2_1e-06_D1 | 16300 | 50 | 49 / 49 / 49 / 49 | 9.371e-11 / 1.3669e-10 | 0.00038728 / 0.00044226 | 1.706e-10 / 1.706e-10 | 0.00027062 / 0.00027062 | 8.5847e-07 / 8.5848e-07 / 8.5846e-07 / 8.5846e-07 |
| bdf2_1e-06_D1 | 19747 | 50 | 50 / 50 / 50 / 50 | 7.7613e-14 / 6.8396e-11 | 1.8988e-05 / 0.00010917 | 2.0641e-10 / 2.0641e-10 | 8.0389e-05 / 8.0389e-05 | 9.7686e-07 / 9.7686e-07 / 9.7686e-07 / 9.7686e-07 |
| real_nonnormal | fixture | 16 | 15 / 15 / 15 / 15 | 8.7169e-16 / 9.0258e-17 | 2.309e-13 / 9.998e-14 | 0 / 0 | 0 / 0 | 1.1334e-11 / 1.1334e-11 / 1.1334e-11 / 1.1334e-11 |

Source: `stage_c_final.json`, `/agreement/real_cycles` and `/agreement/fixtures`.
