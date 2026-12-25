# PC-C1 Stage 1 amendment S1-A2: arm E, the error estimate without the auxiliary solve

**Status.** Revision 3, for a pre-registration audit.
- **It amends** protocol v0.4 (SHA-256 `0b255b7b254359f4fc90da5e09717be63c89b4b95ec9da786655da4697ede63a`) as amended by S1-A1 revision 4 (`benchmarks/results/pc_c1/stage1/AMENDMENT_S1A1.md`, registered at `a2879f9`, SHA-256 `fd91b9ec344e12d5b4a9fe2ca7a1936b9316205a770ea6726869e8d6237fa279`), and the wording erratum in `PROTOCOL_ERRATA.md`.
- **No Stage 1 data exist.** The pilot has not run.
- **Everything in v0.4 and S1-A1 stands** unless a section below replaces or extends it.
- **S1-A2 is registered byte for byte** before the pilot launches.
- **The audit follows v0.4's rule:** a blocking conflict stops the work, and a wording-only conflict goes verbatim into `PROTOCOL_ERRATA.md`.

**Why.** S1-A1 §7 reserves a slot for arm E: the estimator design note on `experiment/estimator-screen` (revision 3 at `c4b5622`, with its rounding wording corrected at `6133dd9`), the estimate of its §2 and the logs of its §4, in the harness only.
- **Pavlov answered the note** (email, 25 Dec):
  - E is the arm he had in mind;
  - the unfiltered estimate stays in control, and the filter is only logged;
  - the defect form and a filter at the backward-Euler step are logged too;
  - each arm runs several realizations, with the spread reported next to each result;
  - the early disagreements are reported against the reference.
- **So S1-A1 §7's two-arm fallback is not used.** Revision 1 defined two arms; this revision defines one.
- **The audits.** The audit of revision 1 (study code at `7699f33`) found seven blocking ambiguities, and the audit of revision 2 (study code at `ec9aaf9`) found five. Both sets are resolved here.

| Item | Source | Section |
| --- | --- | --- |
| The arm and its estimate in control | S1-A1 §7; design note §2; Pavlov, 25 Dec | §1.1 |
| The logged estimates: the defect form and two filters | Pavlov, 25 Dec; design note §3.1 | §1.2 |
| A non-finite estimate | Revision 1 audit | §1.3 |
| The control starts | Revision 1 audit | §1.4 |
| Realizations and their spread; control replicates | Pavlov, 25 Dec | §2 |
| Placement, pricing and the allowance | S1-A1 §7; revision 1 audit | §3 |
| Records, the interior residual, zero estimates | Arm E survey; revision 1 audit | §4 |
| The step-ratio diagnostic | Wang & Ruuth (2008); revision 1 audit | §5 |
| Verdicts and robustness | S1-A1 §7 | §6 |
| Descriptive answers, including the early disagreements | Design note §3; Pavlov, 25 Dec | §7 |
| Gates and lowered-text checks | S1-A1 §7, §9 | §8 |
| Tests | S1-A1 §7 | §9 |
| Implementation choices of the Stage 1 code | Fifth increment at `7699f33` | §10 |

## 1. The arm
### 1.1 The estimate in control
- **Arm E (registry name `E`)** replaces the auxiliary backward-Euler solve with an estimate built from the primary solution. Nothing else in the step changes. On every attempt, the primary solve is the only nonlinear solve.
- **BDF2:** e = ω/(1 + ω)·(Y − P).
  - Y is the primary solution.
  - P = (1 + ω)yₙ − ω·yₙ₋₁ is the point `_bdf2_predictor` computes before its Newton-start guard.
  - ω = dt/dt_prev as the driver passes it: dt is the attempted step after the driver's clamps, and dt_prev is the last accepted step, kept on a rejection.
- **CN:** e = Y − (yₙ + h·f(yₙ)). The explicit-Euler point is the one `_newton_start` computes before its guard, even when the guard falls back to yₙ as the Newton start.
- **The BDF2 start-up step** is a CN step and uses the CN estimate.
- **The error ratio** is `scaled_error_norm(e, Y, grid, atol, rtol)`, the driver's interior WRMS norm. The driver's floor of 1e-10 and its test (ratio ≤ 1) apply unchanged.

### 1.2 The logged estimates
None of these enters the controller. Each is recorded as its raw interior WRMS ratio, computed with the same weights as the estimate in control.
- **The defect form, d = yₙ + h·f(Y) − Y.** This is the backward-Euler defect at Y.
  - **The identity [derived; Pavlov, 25 Dec].** With core's residuals (`create_bdf2_residual` and `create_implicit_residual`), let R be the residual at Y. Then exactly, for any Y:
    - BDF2: e = d + R, where R = α₀Y − (1 + ω)yₙ + ω²/(1 + ω)·yₙ₋₁ − h·f(Y);
    - CN: e = d + 2R, where R = Y − yₙ − (h/2)(f(yₙ) + f(Y)).

    So for an exactly solved step, the two forms are the same quantity.
  - **d is computed as e − R (BDF2) or e − 2R (CN),** from the residual already evaluated at the returned Newton iterate. This needs no further model or residual evaluation.
  - **What converged implies [derived].** Core's Newton test is ‖R‖₂ < 1e-8 over the flattened padded residual. The WRMS weights are at least atol, over N interior entries, so:
    - |ratio(e) − ratio(d)| ≤ c·‖R_I‖₂/(atol·√N), with c = 1 (BDF2) or 2 (CN);
    - at 64² (N = 8,192, atol = 0.01·rtol) that is below about 1.2e-4·c at rtol 1e-4, and 1.2e-2·c at rtol 1e-6. At 128² it is half these values.
  - **When Newton accepts the BDF2 start P with no correction,** e is exactly 0 and d = −R(P). So the defect form gives the size of the BDF2 residual there, below the same bound.
- **F_h, the filter at the backward-Euler step:** one application of the FFT diffusion inverse at step h (`precond_dt = h`), with no output scale.
  - **What it tracks [derived; Pavlov, 25 Dec].** Core's current estimate is Y − Y_BE, which to first order is −(I − hJ)⁻¹d. So on diffusion modes, F_h(e) matches the current estimate in magnitude.
- **F_m, the design note's filter:** the same inverse at h/2 for CN (`precond_dt = dt/2`) and at h/α₀ for BDF2 (`precond_dt = dt/alpha0`, α₀ = (1 + 2ω)/(1 + ω)), with no 1/α₀ output scale.
- **Both filters:**
  - act on interior entries and pass ghost entries unchanged;
  - are a diagonal division in Fourier space, with no iteration and no convergence test.
- **Every implicit Stage 1 trajectory program, including the three control systems,** passes an FFT diffusion preconditioner. With an identity preconditioner, the two filtered estimates would equal e (§9 tests this).

### 1.3 A non-finite estimate
- **The convergence flag.** The flag the driver reads folds together:
  - the primary solve's convergence and the finiteness of its state;
  - the finiteness of the interior entries of e;
  - the finiteness of e's raw scaled error ratio.

  moljax folds both solves' convergence and finiteness the same way through `_error_estimate_converged`. The driver's acceptance and robustness decisions use this flag.
- **If the primary state, e's interior entries or e's raw ratio is non-finite,** the controller is passed +∞, never NaN, and the trace keeps the original raw ratio.
- **The retry.** At +∞:
  - the rejection controller uses its minimum factor, 0.2;
  - the failed-solve limiter multiplies by 0.5;
  - the driver's rejection branch halves the result again.

  If the run retries, the unclamped next step is 0.05h, subject to the existing clamps. A `dt_min` or rejection-budget stop may leave no next attempt.
- **The cause** is set by §4.1's precedence.
- **A non-finite logged estimate** (d, F_h or F_m) is recorded and affects nothing.

### 1.4 What stays the same
- **Unchanged from B:**
  - the PI controller, its gains and its safety factor;
  - the estimate order of 2 (`_ERROR_ORDER` for CN and BDF2);
  - the floor and the factor clip 0.2–5;
  - the rejected-step rule and the implicit robustness limiter, which read the primary solve's statistics, with the flag of §1.3;
  - `dt_max`, `dt_min`, the NK settings K0 and K1, and the preconditioner.
- **The starts.** v0.4 §2's replicate rule applies with d = 0.01 on Schnakenberg. On the controls, v0.4 §7's starts apply: 0.05 on Gray–Scott and 0.1 on Hopf and Turing, with replicates as in §2.

E is benchmark code only. Nothing under `moljax/` changes.

## 2. Realizations and their spread
Pavlov asked for several realizations of each arm, with the spread reported next to each result (email, 25 Dec).
- **Schnakenberg is already designed that way.** Each 64² and 128² cell has three realizations, or two after a v0.4 §4 trim. For 64² seed 42 they are the pilot's replicate 0 and 1b's replicates 1 and 2. v0.4 §6's work verdict needs every replicate's ratio beyond 0.85, and the result table shows each r_k.
- **Added next to every work verdict, Schnakenberg and controls alike:**
  - min and max of r_k;
  - B's own spread over the replicates, max JVP(B)/min JVP(B).
- **Which B, and undefined cases:**
  - r_k uses the B of the arm's own part. B's spread is computed per part ID, over the replicates of that part, and is shown with the arms of that part.
  - A run counts only if it is complete. r_k is defined when both runs are complete and JVP(B) > 0.
  - A spread, a minimum or a maximum needs at least two defined values, and the B spread needs min JVP(B) > 0. Otherwise it is "not assessed". The number of defined values is always shown.
- **Reference ratios at every replicate (descriptive).**
  - The reference depends on the seed, not on dt₀. So S1-A1 §2.2's reference ratio E_A/E_B is computed at replicates 1 and 2 as well, at the same targets.
  - Its min and max over the replicates are shown next to the replicate-0 accuracy verdict.
  - The verdict itself stays at replicate 0.
  - The registered programs already record the snapshots at every replicate, so none changes.
  - **64² seed 42.** Its replicates 1 and 2 run in 1b, but its ladder and point job run in the pilot, and no artifact passes between waves. So 1b also runs the `ladder-64-42` reference job (0.22 runner-hours at its pilot price) and one descriptive point job for (64², 42). That point job computes these ratios only. Replicate 0 and its verdict come from the pilot's committed results.
- **Control replicates.** v0.4 §7 ran the controls at replicate 0 only.
  - Replicates 1 and 2 run too, with every arm. Each (control, method, replicate) is its own job, with its own B. There are six control jobs per replicate, and no job holds two replicates.
  - Replicate k starts from d_c − k binary64 steps, where d_c is the control's start in §1.4.
  - S1-A1 §4's verdict stays at replicate 0. Next to it are reported:
    - r at all three replicates, with their min and max;
    - the descriptive E_A/E_B at T at replicates 1 and 2;
    - the flag "replicates disagree" where the work-loss test (r > 1/0.85) gives a different answer at replicate 1 or 2 than at replicate 0. The flag needs r defined at replicate 0 and at one other replicate at least. Otherwise it is "not assessed".

## 3. Placement, pricing and the allowance
### 3.1 The jobs
- **E joins:**
  - the eight 64² seed-42 cells in the pilot;
  - in 1b, the retained 64² and 128² cells and every control job, under §3.3.
- **The order inside a job or part:** v0.4's order (B, the fidelity run, B′, H1, M, C400, C250, C150, C90), then E. A slow E run can therefore never cut a registered arm.
- **The placement.** First form all registered parts. Then place exactly one E run for each retained (problem, N, seed where it applies, method, rtol, NK, replicate) slot:
  1. take the least expensive of that slot's registered parts, by projected wall time, breaking an exact tie by ascending part ID;
  2. append E there if the part stays at or below 270 minutes;
  3. otherwise E gets a new part: B, the fidelity run where the slot has it, B′ where the slot has it, and E.

### 3.2 Pricing
- **In Stage 0-based projections,** E is priced at B, as v0.4 prices H1 and M.
- **In 1b's projection for Schnakenberg,** E is the Stage 0 B price times the matching 64² pilot E/B wall-time ratio, under v0.4 §4's censoring rule.
- **On the control jobs,** E is priced at its control's B price under v0.4 §4.
- **Repeated companion runs** in a part formed only for E count under §3.3.

### 3.3 The projections and the allowance
The fifth-increment planner at `7699f33` reproduces the two-arm figures of revision 1 from the committed Stage 0 inputs. The one-arm figures below are derived from its projection.

**The pilot** [projection]:
- the trajectory jobs total 23.59 runner-hours, and 25.05 with E. With the unchanged ladders and pre-check, the total is 27.32;
- no job crosses 270 minutes. The largest is BDF2 1e-4 K0 at 235.7;
- in CN 1e-4 K1, E joins part a, which rises from 153.9 to 160.8 minutes.

**1b at Stage 0 prices** [projection]:
- E adds about 29.4 runner-hours: 10.96 at 64², 15.31 at 128² and 3.10 on the controls' replicate 0;
- the 128² CN 1e-4 K0 parts with E project at 266.6 and 263.5 minutes;
- the control replicates 1 and 2 add about 24.8 runner-hours, E included. The largest control job is 143.2 minutes;
- the added ladder job is 0.22 runner-hours. The allowance is then about 54.4 of 100, and nothing is trimmed;
- v0.4 §4's projection from the pilot replaces these figures.

**The S1-A2 allowance.**
- **What it covers:** all of E's 1b runs, the control replicates 1 and 2 (every arm), the companion runs of any part formed only for E, and 1b's `ladder-64-42` job. They are totalled against 100 runner-hours.
- **v0.4's 250 runner-hour ceiling stays** for everything else, and does not count these runs.
- **If the allowance would be exceeded,** runs are dropped in this order:
  1. E at 128² replicate 2;
  2. E at seeds 43 and 44, replicate 2;
  3. E at seed 44;
  4. the control replicate 2, every arm.
- **If it is still exceeded,** E and the control replicates do not run in 1b, and the report says so. No registered run is trimmed for them.
- **The pilot has no ceiling.** Georgios approves its plan and cost before launch (§11).

## 4. The records
### 4.1 The attempt record
E's attempt records keep v0.4's schema, with these changes.
- **`auxiliary` is null.** Auxiliary JVPs are zero by construction.
- **`cause`.** On an accepted attempt it is null. On a rejected attempt it is the first match:
  1. O-terminal, if the driver's status is not RUNNING;
  2. S, if the primary did not converge;
  3. N, if the converged primary state is finite and e's interior entries or raw ratio are non-finite;
  4. E, if the converged primary state and e's interior entries and ratio are finite and the ratio exceeds 1;
  5. O otherwise.
- **An `estimate` block replaces the `shadow` block,** with these fields:
  - `ratio_e`, `ratio_d`, `ratio_fh` and `ratio_fm`: raw, before the floor, with non-finite values written as the observer writes them;
  - `zero_estimate`: true when e's raw ratio is exactly 0;
  - `estimate_nonfinite`: for e;
  - `start_fallback`: whether the Newton start fell back to yₙ;
  - `omega`: dt/dt_prev for BDF2, and null for CN;
  - `e_int_norm` and `d_int_norm`: the unscaled 2-norms of e and d over interior entries;
  - `r_int` and `r_int_prev`: see §4.2.
- **The proposal trace** is v0.4's. E has no hook, so `pre_hook` equals `hook`.
- **Every attempt keeps `h` and `h_prev`,** as the Stage 0 streams do. §5 needs them for every BDF2 run of every arm.

### 4.2 The interior residual
- **Why it is recorded.** The design note compares the CN estimate with 2ω times the previous step's final Newton residual norm. That bound holds under its stated normal-J and spectral assumptions. Here the comparison is descriptive.
- **Why interior.** moljax's `final_res_norm` is the flattened 2-norm over the padded state, ghost rows included. On periodic Schnakenberg at 64², Pavlov measured the stored ghost values drifting by about 4,566 per time unit (email, 20 Dec). The estimates use interior entries only (design note §3.4).
- **`r_int`:** the 2-norm of the primary's final residual over the interior entries of every field. E carries it alongside the full norm, from the residual already evaluated at the returned Newton iterate. The same residual vector gives d (§1.2).
- **`r_int_prev`:** the `r_int` of the last accepted attempt, null before the first acceptance.
- **Both methods record both.** `final_res_norm` stays in the primary record.
- **These instruments exist only in E's program.** The registered programs stay on their current builder path (§8).

### 4.3 Zero estimates
- **A zero estimate** is an attempt whose e has a raw ratio of exactly 0. For BDF2, this happens when the unguarded point P passes the start guard and Newton accepts P with no correction (design note §3.3).
- **Counted per run:** over all attempts, and over accepted attempts.
- **The step factor after a zero estimate** is timed by acceptance. For each accepted zero estimate that is not the run's last acceptance, take the next accepted attempt's controller proposal divided by that attempt's h. This is the proposal after the controller's `dt_min` and `dt_max` clip and before the implicit limiter. Intervening rejections are counted and reported.
- **Reported:**
  - the count of these factors, how many are below 1, and their minimum;
  - `ratio_d` at the accepted zero estimates (§7.3).

## 5. The step-ratio diagnostic (every BDF2 run)
- **Why.** moljax's BDF2 is the variable-step formula with ratio ω = dt/dt_prev. Wang & Ruuth (J. Comput. Math. 26 (2008) 838–855, doi:10.4208/jcm.v26.n6.p838), Theorem 3.2, give its zero-stability condition exactly: products of λ₀ = ω²/(1 + 2ω) over consecutive steps, and their partial sums, must stay bounded.
  - A uniform bound ω ≤ ρ < 1+√2 suffices (their Corollary 3.1, after Grigorieff 1983).
  - The factor clip allows ω = 5.
  - Today, B rarely accepts a step at ω = 5, because most such attempts fail on the auxiliary solve. E removes that solve, so runs of large ratios may appear.
- **Computed for every BDF2 run of every arm, after start-up,** from `h` and `h_prev` of the accepted attempts:
  - the count and share of accepted steps with ω ≥ 1+√2, and the longest run of consecutive such steps;
  - the largest product of λ₀ over any run of consecutive accepted steps (the maximum subarray sum of log λ₀), with its length and start time.
- **Edge cases:**
  - for a run with no accepted BDF2-stage step: a zero count and longest run, and null share, maximum product, window length and start time;
  - for equal maximal products: the earliest start, then the shortest window.
- **The baseline** [measured, post hoc, exploratory; reproduced in the revision 1 audit]. On the 20 BDF2 Stage 0 streams:
  - 4,026 of 159,559 accepted steps have ω ≥ 1+√2, between 0.033% and 4.44% per stream;
  - such steps never come more than two in a row;
  - the largest product is 1.64–5.17 per stream, over runs of one or two steps.
- **It is descriptive and decides nothing.** Wang & Ruuth quote Grigorieff's qualification about pathological step-size variations, and report test sequences that exceeded the bounds without visible instability. S1-A1 §2.3's accuracy verdict is the arbiter.
- **CN** is a one-step method and has no such condition.

## 6. Verdicts
### 6.1 Accuracy and work
- **E is an arm** for S1-A1 §2.3's accuracy verdict and v0.4 §6's work verdict, per (cell, NK), on the same points, rules and thresholds.
- **S1-A1 §2.2's unverified assumption** names every arm, so it covers E.
- **The result table** gains E's rows, with §2's spread columns.

### 6.2 Where the rule binds
E changes the estimate from the first attempt. So for E:
- t_bind = 0;
- no point is pre-bind;
- the flag "not bound in the accuracy window" never applies;
- bind counts do not apply.

### 6.3 The controls
- S1-A1 §4's verdict applies for arm ∈ {H1, M, E}, at replicate 0, with §2's replicate columns.
- E has no bind count and is never inert, so the NO LOSS (inert) step never applies to E.
- Condition 3 is computed for E as for H1 and M.

### 6.4 Robustness
For every instrumented run, beside v0.4 §6's counts:
- **S_P:** when the primary failed to converge or returned a non-finite state;
- **S_A:** otherwise, where an auxiliary solve exists, when it failed to converge or returned a non-finite state;
- **N:** for E (§1.3).

Each rejection keeps the observer's cause label, including O-terminal. The tables show S_P for E and B side by side. They are descriptive.

### 6.5 E's summary
Per NK, E **holds up** when all three hold:
1. **Accuracy:** no retained cell (64² or 128²) has FAIL, and in every retained 64² cell where E is a Saving, its accuracy verdict is PASS-R or PASS-M.
2. **Work:** in every retained cell, E's work verdict is Saving or Within noise (not Cost, not Unassessable), and it is a Saving in at least one cell.
3. **Controls:** E's condition 3 is met or partly met.

"Retained" means after v0.4 §4's trims and §3.3's. The report states, per NK, one of three outcomes:
- **holds up;**
- **does not hold up,** naming the condition that fails on completed evidence. This is reported as a negative result;
- **not assessed,** where §3.3 omitted E, or where missing runs alone prevent a condition from being decided. This is not a negative result.

## 7. Descriptive answers
**The populations.** For each ratio of two quantities:
- report the defined and missing counts, the median and the 25th and 75th percentiles;
- use rows with a finite, non-negative numerator and a finite, positive denominator;
- for a comparison at 1, use attempts where both raw ratios are finite, and report unavailable pairs separately.

Each item is split at t = 1 into the early window and the settled phase, per run and pooled per cell.

### 7.1 The filters
- The distributions of `ratio_fh/ratio_e` and `ratio_fm/ratio_e`.
- The attempts where `ratio_e` > 1 ≥ `ratio_fh`, and where `ratio_fh` > 1 ≥ `ratio_e`.

### 7.2 The early disagreements, against the reference
The design note found 165 (BDF2) and 177 (CN) accepted attempts, all before t = 0.93, where the new estimate would have rejected a step that the current one accepted. Pavlov asked that they be reported against the reference. This amendment reads that as follows. Per E run, before t = 1:
- the cause-E rejections, and how many of them have `ratio_fh` ≤ 1 (in-run, F_h stands for the current estimate on diffusion modes);
- the B run's own cause-E rejections in the same job;
- on Schnakenberg, next to these, E's reference ratios E_E/E_B at t\* = 0.25, 0.5 and 1, where they are available: the replicate-0 verdict points, and the replicate 1 and 2 values of §2;
- on the controls, which have no t\* references, E_E/E_B at T.

### 7.3 The defect form
- The distribution of `ratio_d/ratio_e`.
- The largest |`ratio_e` − `ratio_d`| relative to its bound c·`r_int`/(atol·√N) of §1.2.
- **At accepted zero estimates:**
  - the distribution of `ratio_d`;
  - the step factor that core's PI rule (`pid_controller_dt` at `fcdc38c`, order 2) would give with the floored `ratio_d` in place of the floored `ratio_e`, and the controller's stored previous ratio. This is the factor after its clip to [0.2, 5] and before any clip of dt;
  - how many of those factors are below 5;
  - separately, that proposal after the `dt_min` and `dt_max` clip, divided by h, for comparison with §4.3.

### 7.4 The CN residual term
After the first acceptance, the distribution of 2·(h/h_prev)·`r_int_prev`/`e_int_norm`.

### 7.5 The ghost picture
The distribution of `final_res_norm/r_int` for E's primary solves, by method. It bears on the open ghost question and decides nothing.

## 8. Gates and lowered-text checks
- **G-F** is unchanged. A part formed for E in the pilot carries the fidelity run, so G-F is assessed for it. The pilot projection forms none.
- **G-E.** E's program has no Stage 0 reference. Under S1-A1 §9, the key is the problem-qualified cell key plus the run, and all recorded hashes for a key across jobs and waves must be equal.
- **The registered programs are unchanged.**
  - At E's code commit, before the pilot, the lowered texts of the 56 registered 64² seed-42 programs are hashed, one program at a time, through a lowering-only entry. The same package stack, backend and Python-scalar typing are used in each checkout. No trajectory is executed.
  - The 8 B programs must equal the Stage 0 references (v0.4 §3).
  - The other 48 must equal those of the study head without E.
  - A difference is blocking, and the pilot does not launch.
- **E's laptop hashes** for the eight 64² seed-42 cells are recorded at the code commit. The pilot report says whether the hosted hashes equal them. A difference is reported, not a gate.

## 9. Tests
In `tests/`, on fork CI, before the pilot:
1. **The BDF2 formula on synthetic states,** at ω = 1 (e = ½(Y − 2yₙ + yₙ₋₁)) and at ω ≠ 1.
2. **The CN formula** with the unguarded explicit-Euler point, including a case where the guard falls back to yₙ for the Newton start and the estimate still uses the unguarded point.
3. **A zero estimate** when the unguarded BDF2 point P passes the start guard and Newton accepts P with no correction:
   - e is exactly 0;
   - the ratio is floored at 1e-10 for the controller;
   - `zero_estimate` is true;
   - d equals −R(P).
4. **The identity of §1.2** on a small nonlinear system with core's residual builders, at ω ∈ {0.5, 1, 2.5} and for CN: d computed as e − cR equals yₙ + h·f(Y) − Y to rounding, at a converged Y and at an unconverged Y.
5. **The filters on one nonzero periodic grid mode.**
   - Let κ² be the negative of its discrete Laplacian eigenvalue: 4 sin²(k_x Δx/2)/Δx² + 4 sin²(k_y Δy/2)/Δy².
   - F_h divides by 1 + Dκ²h.
   - F_m divides by 1 + Dκ²h/2 for CN and by 1 + Dκ²h/α₀ for BDF2, with no 1/α₀ output scale.
   - Ghost entries are unchanged.
   - With an identity preconditioner, both equal e.
6. **No auxiliary solve:** in E's program the backward-Euler step is never called, auxiliary JVPs are zero, and `auxiliary` is null.
7. **A non-finite e,** with a finite converged primary, for an interior entry and for a finite-entry case with a non-finite ratio:
   - the attempt is rejected with cause N;
   - the flag is folded to false;
   - the controller receives +∞;
   - the next step is 0.05h before clamps.

   A non-finite logged estimate leaves acceptance unchanged.
8. **The interior residual:**
   - perturbing ghost entries of the residual leaves `r_int` unchanged;
   - with a zero ghost residual, `r_int` equals `final_res_norm`;
   - `r_int_prev` carries the last accepted attempt's value, and is null before the first acceptance.
9. **The step-ratio diagnostic on synthetic ratios:**
   - a single ω = 5 gives 25/11;
   - two consecutive give (25/11)² over a window of 2;
   - ω = 5 then 1.125 gives 25/11 over a window of 1;
   - a constant ω = 1 gives 1/3;
   - the count and longest run at or above 1+√2;
   - start-up steps excluded;
   - the empty sequence and the tie rule of §5.
10. **Zero-estimate timing** on a synthetic trace with a rejection between a zero-estimate acceptance and the next acceptance: the counts per attempt and per acceptance, and the factor taken from the next accepted attempt's clipped proposal.
11. **The cause precedence of §4.1,** with null on acceptance.
12. **The placement rule of §3.1:**
    - E is appended after the registered arms;
    - exactly one E per slot;
    - E goes to the least expensive part, with a tie broken by ascending part ID;
    - E gets its own part when it does not fit;
    - the pilot's CN 1e-4 K1 split is unchanged, with E in part a.
13. **The control replicates:**
    - the three starts are distinct and at or below d_c;
    - the first attempted step equals the requested one in a short run;
    - each (control, method, replicate) is one job with its own B;
    - the replicate columns of §2 are filled.
14. **The S1-A2 allowance of §3.3:** the trim order, the registered runs untouched, and the drop when the allowance is still exceeded.
15. **The verdicts on synthetic inputs:**
    - E's control verdict never takes the inert step;
    - the "replicates disagree" flag, including an undefined r;
    - the spreads with a missing or zero JVP(B);
    - "not assessed" where E is omitted;
    - E's summary of §6.5 with each condition failing in turn.

The check of §8 (registered programs unchanged) runs at the code commit. Its record is committed.

## 10. Implementation choices registered here
The Stage 1 code's fifth increment (`7699f33`) chose these where v0.4 and S1-A1 are silent. The audit checks the code against this text.
1. **The launch record.**
   - It names the wave, `STUDY_COMMIT` and `PLAN_SHA256`. For 1b it also names `PILOT_COMMIT` and `PILOT_MANIFEST_SHA256`.
   - A wave is launched by a commit of the record to `run/pc-c1-stage1`, and the workflow is triggered by that record alone.
   - The planning job checks out the study commit and verifies the hashes before any experimental job can start.
   - A test regenerates the committed pilot plan from the committed Stage 0 inputs.
   - For 1b, the workflow verifies the pilot's committed manifest and hashes the canonical JSON of its sealed 1b projection.
   - The earlier trigger on changes to the workflow file is retired.
2. **Reference jobs** (the ladder and the control references): a compute step limited to 300 minutes, inside a 350-minute job. S1-A1 §9's HOLD and its one rerun apply.
3. **The control references in 1b's projection:** 1.59474 runner-hours, from the highest measured 64² L4 step rate and the 1.75 level multiplier, budgeted outward as 1.60.
4. **Floating-point sums** that feed a committed plan, a hash or a threshold comparison use `math.fsum`, so the plan's bytes do not depend on the Python version.

## 11. Order, stops and outputs
This extends S1-A1 §9.

**Order:**
1. Register S1-A2.
2. **E's code and tests** (§9), as benchmark code, at a new commit on `experiment/pc-c1-online-controller`. Fork CI is dispatched on it.
3. **The check of §8,** and E's laptop hashes, recorded.
4. **The pilot plan with E,** its projection and its cost. Georgios approves the plan and cost. Then the launch record (§10.1).
5. **The pilot,** its analysis, the report, HOLD.
6. **1b by v0.4 §4,** with E and the control replicates under §3.3. Then the analysis, the report and HOLD. §6.5 is computed in 1b's combine job.
7. **The Stage 1 summary.**

**STOP adds:**
- an E definition that differs from §1;
- the check of §8 failing.

**Outputs add:**
- `estimator_arm.json`: E's records (§4), robustness (§6.4), the summary (§6.5) and the descriptive answers (§7);
- `step_ratio.json`: §5 for every BDF2 run;
- `realizations.json`: §2's spread columns and replicate reference ratios;
- E's rows and the spread columns in `STAGE1_TABLES.md`.

These JSON files join the publish lists and checksum manifests. E's runs join the existing point and combine jobs of S1-A1 §9. 1b's graph gains the `ladder-64-42` reference job and the descriptive (64², 42) point job of §2, and the control jobs of replicates 1 and 2 join the controls job. The graph is otherwise unchanged.

## 12. What S1-A2 does not change
- **From v0.4 and S1-A1:**
  - the base, the packages, the cells, the Schnakenberg replicates, the hooks and their parameters;
  - the registered arms and their programs;
  - the references and the reference ladder;
  - every verdict rule and threshold (τ, 0.85, 270, 280, 300, 320, 355);
  - the gates of existing programs;
  - the analysis job graph, except the additions of §11.
- **v0.4's 250 runner-hour ceiling for 1b,** which does not count the runs under §3.3's allowance.
- **The host-class rule** of v0.4 §9.
