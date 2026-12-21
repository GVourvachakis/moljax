# PC-C1 Stage 0 summary: the online harness, reproducibility and the reference

## Result
**Stage 0 built and measured; it ran no step-size rule on a trajectory.** Of the five things v0.2 §0 set out to produce:
- **(a) The harness.** The port equals moljax 1.3.2's own adaptive driver in all five registered fields (status, accepted, rejected, final time, endpoint SHA-256), under K0 and K1, in all four 64² seed-42 cells. Byte equality with the frozen PC-M2 streams, the original target, was not attainable: the compile context alone moves the error norm by one ulp.
- **(b) The hooks** passed their unit checks against PC-C0 (S0.2).
- **(c) The reference** was computed and tested. The settled-time differences are translations, so the accuracy metric is the aligned one (R-T). The reference resolves no early target in every (N, seed), so Stage 1's accuracy design is reference-free (R-ref: 0 of 16).
- **(d) The budget.** All 24 baseline runs completed T = 100, in 142–5,271 s each.
- **(e) The L1 shadow** was logged in every instrumented run and is not analysed here.

**The main descriptive finding is about reproducibility.** On this problem, adaptive work is a rounding-sensitive quantity, while early-transient accuracy is not:
- A one-ulp change in dt₀, or a change of host class, gives a macroscopically different accept/reject sequence. JVPs then vary by up to 15.5% within a cell.
- Through t\* = 1, the aligned errors of all realizations against the finest reference agree to max/min ≤ 1.000025.

Source: `gate.json` (`passed`, `cells.*.G2`, `cells.*.G4`); `hooks.json` (`passed`); `budget.json` (`seconds`, `status`); `reference_adequacy.json` (`R-T.metric`, `R-ref.branch`, `yardstick_ranges`); `AMENDMENT_A5.md` §7.

## Provenance
- **Base:** branch `experiment/pc-c1-online-controller` from upstream main `fcdc38c` (moljax 1.3.2). Nothing under `moljax/` changed.
- **Packages on every job:** Python 3.12.3; jax and jaxlib 0.11.2; NumPy 2.5.4; SciPy 1.18.1; CPU; x64.
- **Problem:** periodic Schnakenberg, γ = 1000, T = 100, from (1.0, 0.9) plus 0.01-scaled noise; N ∈ {64, 128}; CN or BDF2; rtol ∈ {1e-4, 1e-6}; dt₀ = 0.01.
- **NK settings:** K0 = `NKParams()` (restart 20); K1 = `NKParams(restart=50)`.
- **Registrations,** each byte for byte before its runs:

| Document | Registered at | SHA-256 |
| --- | --- | --- |
| Protocol v0.2 | `d95d36a` | `399bf492…` |
| A1, attribution | `9e9cc85` | `b5d7e8f7…` |
| A2, driver fidelity | `2ce9455` | `68739494…` |
| A3 revision 1 | `50a5773` | `157328d1…` |
| A4 revision 1 | `b0a2db2` | `0a712365…` |
| A5 revision 1 | `11a8df2` | `78adc041…` |

- **Results:** fidelity at `ae10c85` (run 50713343962); baseline and reference waves at `6badc0d` (run 50727216354); reference adequacy at `4bd874e` (runs 50788290652 and 50797057691).
- Each amendment was registered before the runs it governs, and changed the design only for runs not yet made. Wording errata are in `PROTOCOL_ERRATA.md`.

## 1. Fidelity of the harness (S0.1, A1–A4)
**A1 found the first difference at attempt 2,** in `error_ratio`: 70.35439848715525 against 70.35439848715527. The primary, auxiliary and error-estimate state hashes agreed at all 11 recorded attempts.

**A2 located it in the compile context (D1).** The same `scaled_error_norm` is 70.354398487155265 when evaluated eagerly or under `jit`, and 70.354398487155251 inside a one-iteration `while_loop`: one binary64 ulp.
- **D2:** moljax's own driver gives different runs at the two bases. At `5a6d87b` it has 6,293 accepted and 6,171 rejected; at `fcdc38c`, 6,050 and 5,908.
- The port gave the same run at both bases (6,050 and 5,908), equal in all five fields to the core driver at `fcdc38c`. At `5a6d87b` the core driver differs from the port and matches the original PC-M2 harness (V0) instead.

**A3's rounding threshold failed (G1).** In the BDF2 1e-4 cell, the PC-M2 harness rerun on an EPYC 9V45 differed from its frozen stream (from an EPYC 7763) at attempt 0, a failed iterative solve.
- `error_ratio` and `raw_error_ratio` were 157.4086339639162 against 157.40862922706015: 3.01e-8 relative, above RL's 1e-10.
- The solves' residual norms and digests also differed. RL reported those without testing them.
- So no magnitude threshold separates rounding from a semantic change. A4 withdrew it.

**A4 defined fidelity as equality with moljax 1.3.2's own driver, run in the same job.**
- The port equalled it in all five fields, under K0 and under K1, in all four cells.
- **G2:** the S0.6 repeat was byte-identical. **G4:** each cell's three calls used one executable, by lowered-text SHA-256.

Source: `attribution.json`; `driver_fidelity.json`; `fidelity_spread.json` (A3); `gate.json`; `fidelity_spread_a4.json`.

## 2. Reproducibility of adaptive runs
**Realizations.** Within one executable, dt₀ = 0.01 + k ulps (k = 0, 1, 2) gave three different runs in each of the four 64² seed-42 cells under K0.
- For BDF2 1e-4 under K0, on one Xeon 6975P-C, accepted counts are 8,039, 7,786 and 7,712, and JVPs 4,172,682, 4,089,559 and 3,867,037.
- **The spread across distinct K0 realizations** of the four cells:
  - JVP coefficient of variation 0.4–5.1%, range up to 15.5%;
  - accepted CV 1.0–4.4%;
  - rejected CV 1.9–7.2%.
- All four cross-job repeats of the instrumented K0 runs differed. All four crossed host classes.

**Host classes (observed).**
- The AVX-512 group (EPYC 9V74 and 9V45, Xeon 6975P-C and 8573C) agreed bitwise in 8 of 8 same-program comparisons.
- The EPYC 7763 differed from that group in 14 of 14. One same-model 7763 pair (PC-M2, BDF2 1e-6) agreed.
- In S0.7, the five EPYC 7763 jobs reported `avx512f`, `avx512dq` and `avx512vl` false, and the other twelve true. The mechanism (AVX2 against AVX-512 code generation) is inferred, not tested.

**K1 against K0, seed 42.** K1 cuts the rejected share and the work:

| Cell | 64²: JVP K1/K0 | 64²: rejected share K0 → K1 | 128²: JVP K1/K0 | 128²: rejected share K0 → K1 |
| --- | ---: | --- | ---: | --- |
| CN 1e-4 | 0.346 | 0.494 → 0.415 | 0.147 | 0.494 → 0.342 |
| CN 1e-6 | 0.301 | 0.348 → 0.132 | 0.342 | 0.337 → 0.143 |
| BDF2 1e-4 | 0.133 | 0.500 → 0.376 | 0.129 | 0.492 → 0.308 |
| BDF2 1e-6 | 0.193 | 0.373 → 0.135 | 0.167 | 0.320 → 0.068 |

These are single realizations. Across the 64² realizations, the K1/K0 ratios span 0.131–0.142 (BDF2 1e-4), 0.176–0.193 (BDF2 1e-6), 0.274–0.346 (CN 1e-4) and 0.289–0.348 (CN 1e-6). The #23 docstring gives 0.12–0.29; across these realizations, CN reaches 0.348.

**Pre-hook proposals.** The logged pre-hook dt equals PC-C0's reconstruction in 221,287 of 224,635 rows. All 3,348 others differ by at most 1e-15 relative. By the attempt that produced the value and the one before it, they are 3,279 accepted after accepted, 65 accepted after rejected, and 4 rejected after rejected.

**Early accuracy is not rounding-sensitive.** Across the 31 distinct realizations of the eight 64² seed-42 (cell, NK) pairs:
- the aligned errors against L4 agree to max/min at most 1.000000004 at t\* = 0.25 and 0.5, at most 1.000025 at t\* = 1 (absolute difference at most 7.08e-11), and at most 1.162 at t\* = 2;
- the raw errors agree to at most 1.0006 at every t\*;
- every spread above 1.162 is at t\* = 5 (up to 2.125), where the aligned errors are 5.37e-11 to 8.12e-8.

So the realizations differ in work, while their early errors against L4 agree. These are comparisons of error norms: the distance between two realizations' states was not measured.

Source: `fidelity_spread_a4.json`; `budget.json` (`counts`, `rejected`, `cpu_model`, `cross_job_repeat`); `reference_adequacy.json` (`hosts`, `pre_hook`, `yardstick_ranges`); `AMENDMENT_A5.md` §7.

## 3. The reference and the accuracy design (S0.4, S0.7)
**The original reference fails its own rule.**
- The dt_r against dt_r/2 ETDRK4 difference (L0–L1) settles to a plateau in u of 1.52e-3 (64², 42), 1.09e-2 (64², 43), 8.48e-3 (64², 44) and 1.39e-2 (128², 42).
- At t\* ≤ 2, B's errors are 0.0935–0.989 times that indicator, so v0.2's condition e_ref ≤ e\*/10 admits no useful target.

**The difference is a translation (R-T held).** At t\* = 5 and 10, aligning L0 to L1 by one sub-grid Fourier shift for both fields leaves at most 1.821e-6 of the raw difference, in every (N, seed). The shifts are 0.010755 to 0.197092 grid units.
- **The shift is fixed early.** Between t\* = 0.25 and 5, the shift vector moves by at most 0.32% of its length for any ladder pair, and 0.13% for any B run against L4. So the settled pattern's position is decided in the first quarter time unit.

**The ladder L0–L4 (dt from 5e-4 down to 3.125e-5) is not in its asymptotic regime.**
- The four aligned increments, L0–L1 to L3–L4, fall monotonically at every early t\* in three (N, seed) pairs, in both fields. In (64², 43) they do not: at t\* = 1, L1–L2 is smaller than L2–L3; at t\* = 2, L0–L1 is smaller than L1–L2.
- The shift between the two finest levels converges at observed orders 1.35 (64², 42), 1.66 (64², 43), 2.25 (64², 44) and 1.11 (128², 42), against ETDRK4's classical order 4.
- **A hypothesis, untested:** the rough initial noise and the stiff-order reduction of classical fourth-order exponential Runge–Kutta methods ([Hochbruck and Ostermann 2005](https://doi.org/10.1137/040611434), not read in full). Both act in the initial layer, which is where the shift is fixed.

**R-ref resolved 0 of 16 targets.** At each early t\*, the aligned L3–L4 increment e₃ had to be at most a tenth of the smallest aligned error among that (N, seed)'s wave-2 B runs, in both fields. The ratios e₃/min E_B, for u/v:

| (N, seed) | 0.25 | 0.5 | 1 | 2 |
| --- | ---: | ---: | ---: | ---: |
| 64², 42 | 0.891 / 0.897 | 0.657 / 0.662 | 0.158 / 0.159 | 0.360 / 0.360 |
| 64², 43 | 1.018 / 1.022 | 2.521 / 2.443 | 1.631 / 1.631 | 1.736 / 1.736 |
| 64², 44 | 1.569 / 1.575 | 2.138 / 2.123 | 3.334 / 3.333 | 1.424 / 1.427 |
| 128², 42 | 1.565 / 1.544 | 4.235 / 4.186 | 32.463 / 32.584 | 0.620 / 0.619 |

**Post hoc, not registered; it does not change the branch.**
- Of the 32 field minima, 24 come from rtol 1e-6 runs. The other 8 come from rtol 1e-4 runs, in both fields: CN at (64², 43) for t\* = 0.5, 1 and 2, and BDF2 at (64², 44) for t\* = 2.
- For the rtol 1e-4 runs, e₃ is at most a tenth of the run's own error, in both fields, in 37 of 48 (run, t\*) pairs: all 16 in (64², 42) and in (128², 42), 4 of 8 in (64², 44) and 1 of 8 in (64², 43).
- If L4's error is at most e₃ [informal], B at rtol 1e-6 is within a tenth of B at 1e-4's error in 29 of those 48 pairs, and in none for seed 43.

Source: `reference.json`; `transient_errors.json`; `reference_adequacy.json` (`ladder`, `R-T.checks`, `R-ref.checks`, `wave2_errors`); `AMENDMENT_A5.md` §1.

## 4. Budget
| Runs | Wall time per run |
| --- | --- |
| 64², K0 (12 runs, seeds 42–44) | 680–1,589 s |
| 64², K1 (4 runs, seed 42) | 142–499 s |
| 128², K0 (4 runs, seed 42) | 1,931–5,271 s |
| 128², K1 (4 runs, seed 42) | 434–2,171 s |
| ETDRK4 L4 to T = 6 | 47–79 s (64²); 296 s (128²) |

Wall time is not a controlled measurement here: it spans host models and instrumented runs.

Source: `budget.json` (`seconds`, `cpu_model`); `reference_adequacy.json` (`hosted_ladder_records.*.seconds`).

## 5. What Stage 1 takes from Stage 0
- **The accuracy metric is aligned,** and the accuracy design is reference-free (A5 §5). Errors against L4 can still be reported, flagged run by run where e₃ resolves them.
- **One job holds all arms of a (cell, replicate),** and the CPU model is recorded on every record. Host class is a blocking factor, never pooled across.
- **Replicates perturb the first step by ulps** in one executable. For C_fixed at σ\* = 90, 150 and 250, `dt_max` clips dt₀ (0.00325, 0.00542 and 0.00903), which would erase an upward perturbation. Stage 1 must perturb the step after the clip.
- **Replicates are for work.** Early errors against L4 do not change across realizations, so one realization measures early accuracy against L4. Whether two realizations' early states coincide was not measured.
- **The base stays `fcdc38c`.** Upstream PR #30 (merged on 21 Dec as `c5f180e`) changes `stepping.py`'s adaptive driver. It changes the compiled driver, and so possibly the realizations.

## 6. Claude's errors during Stage 0
1. **A2's R1** required the port and the core driver at `5a6d87b` to give the same run, although D1 showed that the compiled program around the error norm can move it by one ulp.
2. **A3's RL threshold** assumed that rounding could be separated from semantics by magnitude.
3. **A4's first draft** quoted PC-M2's D4 counts as the frozen D1 run's, and missed the CN 1e-6 JVP range (up to 15.5%) through a truncated read.
4. **A5's first draft** reported the range of the minimum B/e_ref ratio as the whole range (0.09–0.78 against 0.0935–0.989), and misworded the settling and K1 sentences.
5. **A5 revision 1** gave two upper bounds by truncation (8.99e-11 and 3.37e-8); rounded up they are 9.00e-11 and 3.38e-8.
6. **This summary's drafts** said the port equalled the core driver at both bases (it did only at `fcdc38c`); put A3's G1 failure in the solver residuals (it was in `error_ratio`); stated early agreement as about 1e-8 relative from one row (it is up to 2.5e-5); attributed every R-ref minimum to the rtol 1e-6 runs (24 of 32); and labelled the ladder L1–L4 where the monotonicity statement describes L0–L4. Revision 2 also rounds every range outward.

Codex's audits caught items 3–6 before or at registration.

## Scope and caveats
- **One problem:** Schnakenberg at γ = 1000. Three seeds at 64², and one seed at 128².
- **Hosted CPU runners only.** The host classes are observed, not controlled.
- **The reference solves the same semi-discrete system:** the RHS identity held to 1.71e-14 relative. It is not a reference for the PDE.
- **The aligned metric** uses one band-limited shift for both fields, fitted in L2 and reported in relative ∞-norm. It removes translation and nothing else.
- **Post hoc analyses and mechanisms** are labelled as such. No statement here is about any step-size rule.
