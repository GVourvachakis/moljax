# PC-C1 Stage 1 amendment S1-A1: Pavlov's four conditions

**Status.** Revision 4, after two pre-registration audits. It amends protocol v0.4 (`benchmarks/results/pc_c1/stage1/PC_C1_STAGE1_PROTOCOL.md`, registered at `4614726`, SHA-256 `0b255b7b254359f4fc90da5e09717be63c89b4b95ec9da786655da4697ede63a`).
- No Stage 1 data exist. The pilot has not run, and the workflow commit is not pushed.
- Everything in v0.4 stands unless a section below replaces or extends it.
- S1-A1 is registered byte for byte before any run it governs.
- The audit follows v0.4's rule: a **blocking conflict** stops the work, and a **wording-only conflict** goes verbatim into `PROTOCOL_ERRATA.md`.

**What revisions 2–4 change.**
- **Revision 1** (SHA-256 `d770f64f…`, 18,461 bytes) was audited against the code at `76ce34b` and the Stage 0 data.
- **Revision 2** (SHA-256 `a7d81aa0…`, 28,544 bytes) answered that audit. It was not audited or registered.
- **Revision 3** (SHA-256 `0fb6e1e9…`, 28,752 bytes) added two decisions. Its audit held it on four findings and proposed wording corrections.
- **Revision 4** answers them, in the rows marked (revision 4).

| Section | Audit finding | Change |
| --- | --- | --- |
| §8 | The AUC table did not reproduce. Revision 1 scored an undefined quantity (no correction before the attempt) at the bottom of each scale, which mixed that indicator into the BDF2 values. CN had at most 4 such pairs and is unchanged | The recomputed table, the population and tie rules, and a revised rationale. The decision stands |
| §1.3 | Several e₇ values exist per target once each snapshot has its own time | Grid-time e₇ for the Stage 0 rule; own-time values for the per-point tally. The Stage 0 artifacts expire on 20 Jan 2027, so a verified copy is allowed |
| §2.3 | Zero valid points met two verdicts; non-finite errors were undefined | A full precedence, with non-finite inputs invalid |
| §3 | Time convention, equal-time snapshots and the no-bind case were open; three caps act at time zero | All fixed, with t_bind = 0 where the cap sets dt₀ |
| §4 | One endpoint could meet NO LOSS and LOSS; one valid field and an incomplete pair had no outcome | A full precedence; condition 3 met, partly met, not met or not assessed |
| §5.1 | An unassessable cell left the median undefined; C\* = none had no outcome | Unassessable caps are ineligible; C\* = none is defined; 1b-ii is descriptive, with a deadline filter |
| §5.2 | An empty or one-replicate set made the rule vacuous; the 128² ratio crossed jobs and host classes | The decision uses 64² only, with the direct paired ratio. Where M and C\* ran in different halves of a split job, that ratio crosses jobs: the one declared exception to v0.4 §9's within-job rule (§10) |
| §7 | — (wording) | The estimator note is cited at `c4b5622`, with its rounding wording corrected at `6133dd9` |
| §9 | G-F cannot pass in jobs with no fidelity run; G-E needs a reference rule for new programs; the analysis lacked dependencies and failure rules | G-F scoped to jobs with the fidelity run; G-E as equality across a program's jobs; dependencies, reruns and the analysis job's length fixed |
| §§1–4, 6, 10 | Wording | The audit's replacements, adopted |
| §5 (revision 3) | — (Georgios's decision) | The 128² run of C\* is deferred: no 1b-ii job runs in Stage 1. Its plan is still reported |
| §7 (revision 3) | — | If Pavlov has not answered when S1-A2 is drafted, S1-A2 may run both filter variants of arm E |
| §9 (revision 4) | G-E's key omitted the problem, so it could compare different control programs | The key is the problem-qualified cell key plus the run, across both waves. The Stage 0 references apply only to the eight Schnakenberg B programs |
| §§4, 5.2 (revision 4) | A zero JVP denominator left the work ratio, and q_k, undefined | A control pair with JVP(B) = 0 is WORK NOT ASSESSED; q_k with JVP(C\*) = 0 is missing |
| §5.1 (revision 4) | The deferred 128² plan's price had two readings | The deferred plan lists C\* and its cells only. Host, jobs, price and deadlines belong to the amendment that runs it |
| §§1.1, 9 (revision 4) | The analysis split depended on an unspecified projection; 1b had no hand-off for the pilot's ladder states | A fixed job graph: one analysis job per judged (N, seed), plus a combine job. Each wave runs its own ladder jobs, and no reference state passes between waves |
| §§2.2, 5.1, 5.2, 8 (revision 4) | Wording | The audit's corrections: §2.2's overclaim deleted; "every retained 64² cell"; the unassessable test first in §5.2; §8's rate rounded outward and its population named |

**Why.** On 22 Dec, Pavlov said he would consider a step-size rule in moljax's core under four conditions:
1. it is an option, and the default gives the same numbers as before;
2. the comparison is at matched accuracy against a reference solution;
3. the three controls show no loss;
4. if a fixed `dt_max` gives the same gain as the memory rule, he prefers the per-model setting, with a paragraph in the documentation.

v0.4 does not meet them as written.

| Condition | v0.4 | S1-A1 | Section |
| --- | --- | --- | --- |
| 2, a reference | Reference-free. B′ is B at rtol/100, and Newton's absolute stopping test keeps it from being a reference by construction (v0.4 §5.3) | A finer ETDRK4 ladder, R-ref2. A reference test at every point it resolves, and the B′ guard elsewhere, labelled | §1, §2 |
| — (where rules act) | Bind counts only | The first-bind time, and pre-bind points flagged | §3 |
| 3, the controls | Reported, with no verdict | A reference at T, and a registered verdict | §4 |
| 4, cap against memory | C_fixed at 64² only, with no decision between it and M | The best 64² cap and a same-gain rule at 64². The 128² run is deferred | §5 |
| 1, the default | Not addressed (a later PR) | The test plan for any later core PR, fixed now | §6 |
| The estimator arm | — | A slot, filled by a later amendment | §7 |
| A convergence-based cap | — | Considered and not admitted | §8 |

## 1. Step 0: the reference ladder R-ref2 (condition 2)
### 1.1 The levels
- **The integrator.** The single ETDRK4 step of `benchmarks/pc_c1_reference.py`, from the same initial condition as B. S0.4a's RHS identity check runs at the start of every job, and S0.4c's instability trigger applies.
- **The levels:**
  - L4 = 3.125e-5, recomputed in the same job;
  - L5 = 1.5625e-5;
  - L6 = 7.8125e-6;
  - L7 = 3.90625e-6;
  - L8 = 1.953125e-6.

  Each is uniform on [0, 2]. Every t\* ∈ {0.25, 0.5, 1, 2} is a grid time of every level.
- **A graded diagnostic, L8g.** The step is L8/16 on [0, 1/64], then L8 up to 2. It tests the initial-layer hypothesis of Stage 0 §3. It is descriptive only and decides nothing.
- **The jobs.** One job per (N, seed), run in the wave that needs it. No reference state passes between waves.
  - **The pilot** runs all four: (64², 42), (64², 43), (64², 44) and (128², 42). It judges (64², 42), and the pre-check (§1.3) uses all four.
  - **1b** runs its own ladder job for each (N, seed) it judges at replicate 0: (64², 43), (64², 44) unless v0.4 §4 drops seed 44, and (128², 42). At Stage 0's L4 rates, that adds about 2.0 runner-hours to 1b's total, compilation excluded.
- **Saved:** each level's state at each t\*, as artifacts.
- **The projected cost.** A job takes 3,128,000 steps to t = 2, L8g included (L8 1,024,000; L8g 1,144,000).
  - At Stage 0's L4 rates (47.5–78.5 s to T = 6 at 64², 295.6 s at 128², across host models): 12.9–21.3 min at 64² and 80.3 min at 128².
  - At the audit's laptop L8 rate: 16.3 min at 64² and 85.0 min at 128².
  - Compilation, the gate check and the analysis-job marches are extra.

### 1.2 The reference at a snapshot's own time
A run's snapshot for target t\* is the end of its first accepted step at or past t\* (v0.4 §5.2), at time t.
- **The march.** Each level is marched from its saved state at t\* across the sorted snapshot times of that target, in one pass. Each snapshot gets a partial step from the last grid state before it, as S0.4c and A5 §2 did. No run is carried.
- **The increments:** e_k(t) = `compare(target = L_{k+1}(t), candidate = L_k(t))`, aligned, per field, for k = 4…7.
- **The errors:** E_X(t) = `compare(target = L8(t), candidate = X(t))`, aligned, per field, for every instrumented run X.
- **Which runs.** Every instrumented Schnakenberg run of a replicate-0 job covered by §1.1. §4 covers the controls.
- **When.** The march runs in the point jobs of §9, after the ladder jobs and the runs they serve have uploaded.
- **Non-finite values.** A non-finite e_k or E_X makes its point invalid for the reference test (§2.1).

### 1.3 The pre-check on Stage 0's B runs
It runs in the pilot's pre-check job (§9).
- **The input:** §1.2 applied to every wave-2 B snapshot with t\* ≤ 2: 24 runs, 96 snapshot states (Stage 0 results at `6badc0d`, run 50727216354).
- **Two uses of e₇, kept apart:**
  - **The Stage 0 R-ref rule** is replicated with grid-time values: e₇(t\*) against the smallest own-time B error at that (N, seed, t\*, field), with L8 in place of L4.
  - **The per-point tally** uses each B snapshot's own time for both sides of §2.1.
- **Reported per (N, seed, t\*, field):**
  - e₄ to e₇ at the grid time, and the ratio e₆/e₇;
  - `compare(target = L8, candidate = L8g)` at the grid time;
  - the smallest B error, and B's errors at rtol 1e-4;
  - whether the Stage 0 R-ref rule holds with L8;
  - how many B snapshots pass the per-point condition of §2.1.
- **The expectation [informal].** The two Stage 0 R-ref ratios at (128², 42), t\* = 1 are 32.463 and 32.584. The larger would need about a 326-fold reduction. Four halvings at the observed shift orders (1.105–2.251) would give about 21- to 513-fold reduction, if those orders persisted. So 128² is expected to stay partly unresolved.
- **The pre-check produces labels, not stops.** The accuracy rule of §2 does not branch on it.
- **The inputs expire.** The wave-2 B artifacts expire on 20 Jan 2027, 04:22–05:47 UTC. The Stage 0 L4 artifacts (run 50797057691) expire the same day, 12:08–12:13 UTC.
  - After that, the pre-check may read a copy whose SHA-256 values match a manifest recorded from the originals before they expired.
  - With neither the originals nor a verified copy, the pre-check is skipped and the report says so.

## 2. The accuracy verdict
This replaces v0.4 §5.3's verdict. §5.1, §5.2 and §5.3's distances stand: they define the B′ guard. §§1–2 extend v0.4 §§1 and 5.1 to allow the reference ladder and its diagnostic.

### 2.1 Reference-valid points
A point is (arm A, target t\*, field) at replicate 0. It is **reference-valid** when:
- A and B (from the same job, or the same half of a split job) each have a snapshot at t\*;
- every e_k and E used below is finite;
- at both snapshot times, e₅ > e₆ > e₇ and e₆ ≥ 2e₇;
- at both snapshot times, e₇ ≤ E_B/10, where E_B is B's error at B's own snapshot time.

Under geometric decrease with ratio at least 2, L8's own error is at most e₇ **[informal]**.

### 2.2 The reference test
At a reference-valid point, A **passes** if E_A ≤ τ(t\*)·E_B, where:
- τ = 1.21 for t\* ∈ {0.25, 0.5, 1};
- τ = 1.38 for t\* = 2.

**The following assumptions motivate the registered tolerance τ for the aligned metric [informal].**
- **Reference error.** L8's error ε is at most e₇ ≤ b/10, where b is B's measured error. Each measured error lies within ε of the true one, so B's true error is at most 1.1b.
- **Realization spread.** If A's true error is at most s times B's, then A's measured error is at most 1.1·s·b + 0.1·b. So τ = 1.1s + 0.1.
- **s from Stage 0 §2.** Across 31 realizations, the aligned errors against L4 agreed to max/min ≤ 1.000025 through t\* = 1, and ≤ 1.162 at t\* = 2.
- **So,** rounded upward: 1.1 × 1.000025 + 0.1 = 1.2000275, giving 1.21; and 1.1 × 1.162 + 0.1 = 1.3782, giving 1.38.
- The aligned metric has no proved triangle inequality, because each pair is aligned with its own shift (v0.4 §5.3). This derivation treats it as a norm.

**Assumption [unverified]:** the spread measured at 64² seed 42 also holds for seeds 43 and 44, for 128², and for every arm.

**Reported per point:** E_A/E_B (the reference ratio), and the B′ guard's d_A/m.

### 2.3 The verdict per (cell, NK, arm)
Each point uses one test:
- the reference test where the point is reference-valid;
- otherwise v0.4's guard (d_A ≤ 2m) where the point is valid under v0.4;
- otherwise the point is invalid.

The verdict is the first that applies, in this order:
1. **FAIL:** any valid point fails its test.
2. **PASS-R:** all eight points are reference-valid, and all pass. This is the verdict that meets condition 2.
3. **PASS-B′:** all eight points are valid under the guard only, and all pass. This is v0.4's PASS. It does not meet condition 2.
4. **PASS-M:** all eight points are valid, at least one under each test, and all pass.
5. **NOT ASSESSED:** no point is valid.
6. **INCONCLUSIVE:** one to seven points are valid, and all of them pass.

Every verdict carries its count of reference-valid points (0–8). At a reference-valid point the guard is still computed and reported, but it does not decide.

**128² rtol 1e-6 cells** have no B′ (v0.4 §2), so only the reference test applies there. §2.3 replaces the accuracy verdict in those cells too.

**In v0.4 §6's result table,** "saves work without an accuracy loss" means Saving and PASS-R, PASS-M or PASS-B′, and the table shows which. e_A/e_B is labelled the B′ diagnostic, and E_A/E_B the reference ratio.

## 3. Where the rules bind
- **The first-bind time.** For every instrumented arm run, t_bind is the time of the first non-terminal attempt that binds, under v0.4 §6's definitions:
  - H1 and M: a strict decrease;
  - C_fixed: the at-cap count, which cannot separate a cap that bound from a proposal that landed on it.

  An attempt's proposal is made at t + h when the attempt is accepted, and at t when it is rejected. t_bind is that proposal time.
- **The cap at time zero.** At replicate 0, C90, C150 and C250 start at their cap. Replicates 1 and 2 start one and two binary64 steps below it. In all three replicates the cap sets dt₀, so for these arms t_bind = 0 and no point is pre-bind.
- **No bind.** If no attempt binds, t_bind is recorded as none.
- **Pre-bind points.** A point is pre-bind if the arm's snapshot time for that target is at or before t_bind, or if t_bind is none. A snapshot at t_bind ends a step taken before the bound proposal, so it is pre-bind. There the arm differs from B only by its rounding realization **[informal]**.
  - A FAIL at a pre-bind point is reported as a design warning: τ or the guard is too tight there. It is not attributed to the rule.
  - The verdict is shown with the warning.
- **Not bound in the accuracy window.** If t_bind is none or later than the arm's t\* = 2 snapshot, the verdict is flagged "not bound in the accuracy window".
- **After settling.** The aligned distance between A and B at T is reported, not judged. In Stage 0, the largest recorded ‖u(5) − u(T)‖, over both fields, was 1.1173e-5 (A5 §1).

## 4. The controls: a registered verdict (condition 3)
This extends v0.4 §7. The controls run in 1b, as v0.4 has it.
- **The references.**
  - ETDRK4 levels L2, L3 and L4 (1.25e-4, 6.25e-5 and 3.125e-5), each to its control's T, from the control's own initial state, on the control's semi-discrete system.
  - The endpoint state of each level is saved.
  - S0.4a's RHS identity check applies to each control's system.
  - **The projected cost of L2–L4** (64² Schnakenberg step rates transferred to the control references; the reaction kernels can change them): Gray–Scott under 0.4 min, Hopf 11.5–19.1 min, Turing 46.2–76.3 min. That adds 0.96–1.60 runner-hours to 1b's total.
- **Endpoint validity, per field:** e₂ ≥ 2e₃ and e₃ ≤ E_B/10 at T, with e_k = `compare(L_{k+1}, L_k)` and E_X = `compare(L4, X)`, all aligned and finite.
- **The tests:**
  - **Work:** r = JVP(A)/JVP(B), defined when JVP(B) > 0. There is a work loss if r > 1/0.85.
  - **Accuracy, per reference-valid field:** a failure if E_A > 1.21·E_B. τ = 1.21 is §2.2's rounded early threshold; the formula with s = 1 exactly gives 1.20.
  - **Inert:** a bind count of zero. The arm is then identical to B up to compile-context rounding.
- **The verdict per (control, method, arm),** for arm ∈ {H1, M}, is the first that applies:
  1. **INCOMPLETE:** A or B did not complete (v0.4 §6). A reference level that did not complete makes the fields it serves not reference-valid (§9); it does not make the verdict INCOMPLETE.
  2. **WORK NOT ASSESSED:** both runs completed, but r is undefined because JVP(B) = 0.
  3. **LOSS:** a work loss.
  4. **NO LOSS (inert):** the arm is inert. Its accuracy is not judged. If a reference-valid field has E_A > 1.21·E_B, that is reported as a design warning.
  5. **LOSS:** an accuracy failure in a reference-valid field.
  6. **NO LOSS:** both fields are reference-valid and pass.
  7. **NO WORK LOSS, ACCURACY NOT ASSESSED:** otherwise, meaning that at least one field is not reference-valid and no valid field fails.
- **Condition 3, per arm, over its six (control, method) verdicts,** is the first that applies:
  1. **not met:** any LOSS;
  2. **not assessed:** any INCOMPLETE or WORK NOT ASSESSED;
  3. **partly met:** any NO WORK LOSS, ACCURACY NOT ASSESSED;
  4. **met:** otherwise, meaning all six are NO LOSS or NO LOSS (inert).
- **τ here assumes** the controls' realization spread is no larger than Schnakenberg's early one **[unverified]**.
- **C_fixed does not run on the controls.** A per-model `dt_max` applies only to its own model.

## 5. Fixed cap against the memory rule (condition 4)
### 5.1 The cap, and the deferred run at 128²
- **The choice of C\*.** After 1b's 64² results, choose C\* separately for each NK. A cap σ\* ∈ {90, 150, 250, 400} is **eligible** if, in every 64² cell retained after v0.4 §4's trims:
  - its work verdict is Saving or Within noise (not Cost, not Unassessable);
  - its accuracy verdict is not FAIL;

  and it is a Saving in at least one cell.
- **Among eligible caps,** C\* is the one with the smallest median r over all its 64² ratios (methods, rtol, seeds and replicates). Every one of those ratios exists, by eligibility. On a tie, take the larger σ\*.
  - The median is a selection statistic over within-job ratios. It pools host classes, and it is not reported as a result. The host class of each ratio is listed.
- **C\* = none** if no cap is eligible. Then 1b-ii does not run and §5.2 does not apply for that NK. The report gives each cap's reasons: Cost, Unassessable, FAIL, or no Saving.
- **1b-ii is deferred.** No 128² job for C\* runs in Stage 1, and 1b keeps v0.4's 250 runner-hour ceiling.
  - **The analysis reports** C\* for each NK, and the 128² cells it would cover: seed 42, the four (method, rtol) cells, replicates 0–2.
  - **It prices nothing.** The amendment that runs it sets its host, its jobs and comparators, its price and its deadlines.
  - **For information:** on hosted runners, the audit priced this plan at 15–66 runner-hours per NK, depending on σ\*, against about 181–234 for 1b before trims. At σ\* = 90 and 150, some of its runs would exceed the run deadline.
  - **A later amendment may run it,** for example on a GPU host, where one job could hold {B, M, C\*} at 128² and give a within-job ratio.

### 5.2 The same-gain rule
- **The cells:** the 64² (seed, method, rtol) cells of each NK, for seeds 42, 43 and 44 (12 per NK, fewer if v0.4 §4 drops seed 44).
- **The comparison cells:** those where M or C\* is a Saving with an accuracy verdict other than FAIL.
- **The paired ratio:** q_k = JVP(M)/JVP(C\*), for the same (seed, method, rtol, NK, replicate).
  - It exists only if both runs are complete and JVP(C\*) > 0. Otherwise it is missing.
  - Where M and C\* ran in different halves of a split job, q_k is still this direct ratio. The cell is flagged, and both host classes are listed. This is the one exception to v0.4 §9's within-job rule.
- **Per cell,** over the replicates the cell has (three, or two after a v0.4 §4 trim), the first that applies:
  1. **unassessable:** the cell has fewer than two replicates, or any q_k is missing;
  2. **M better:** every q_k is ≤ 0.85;
  3. **C\* better:** every q_k is ≥ 1/0.85;
  4. **same gain:** otherwise.
- **Per NK, M is preferred over the per-model setting only if all three hold:**
  - M is better in a strict majority of the comparison cells, with unassessable cells counted in the total;
  - C\* is better in none;
  - M's accuracy verdict is PASS-R or PASS-M in each cell where it is better.

  Otherwise the recommendation is the per-model setting: C\* as a documented `dt_max` with a paragraph, as Pavlov prefers.
- **No comparison cells:** condition 4 is "not assessable" for that NK, and there is no recommendation either way.
- **The 128² C\* comparison:** deferred (§5.1). v0.4's 128² matrix of B, H1 and M still runs in 1b.
- **H1** is compared with C\* by the same rule, and reported.

## 6. Condition 1, for any later core PR
This is fixed now and not run in Stage 1.
- **The design.** The option is resolved at trace time, through static, hashable configuration. Its default is off, so the default lowers to the same program.
- **The tests,** on upstream main at the PR's base:
  - the lowered-text SHA-256 of the default compiled adaptive driver is unchanged, for BE, CN, BDF2 and the explicit methods, on moljax's adaptive test cases and the four 64² seed-42 Schnakenberg cells;
  - with the option off, runs are bitwise equal (status, accepted, rejected, final time, endpoint SHA-256), in the same job, on the same cases and the three controls;
  - the full test suite passes.
- **Why both.** D1 showed that compile context alone can move the error norm by one ulp. So the default lowering and the five same-job outputs are tested separately.

## 7. Arm E: a slot
- **The definition.** The estimator design note on `experiment/estimator-screen` (revision 3 at `c4b5622`, its rounding wording corrected at `6133dd9`): the estimate of its §2 and the logs of its §4, in the harness only.
- **Activation.** Only by a later amendment, S1-A2.
  - Pavlov's answer fixes whether the filter is in control or only logged.
  - If he has not answered when S1-A2 is drafted, S1-A2 may define two arms instead: one with the unfiltered estimate in control and one with the filtered estimate in control, each logging the other.
- **S1-A2 also fixes:**
  - **E's tests:**
    - the formula on synthetic states;
    - a zero BDF2 estimate when the Newton start is accepted;
    - CN's unguarded explicit-Euler point;
  - its lowered-text references;
  - its pricing;
  - where it runs:
    - if S1-A2 is registered before the pilot launches, as an eighth arm (or eighth and ninth, under the two-arm fallback) in the pilot and in 1b, at 64² and 128², and on the controls;
    - otherwise, as a separate wave with its own pilot (the eight 64² seed-42 combinations, replicate 0), under the same gates.
- **E is judged** against B by §2 and v0.4 §6, and on the controls by §4.

## 8. A convergence-based cap: considered, not admitted
- **The candidate,** after Gustafsson and Söderlind (SIAM J. Sci. Comput. 18 (1997) 23–40): cap the next step by a set-point on a measured convergence quantity q, as h_G = (q_ref/q)^(1/p)·h. Their method controls the Newton iteration's convergence. Their regime, where convergence and not accuracy holds the step back, matches Stage 0's settled phase.
- **The check** on the 41 Stage 0 streams **[measured, post hoc, exploratory]**:
  - **Population.** Each scored attempt is paired with the last accepted attempt before it. `bdf2_startup` attempts are not scored, but one may be the predecessor. A failure is a rejection with cause S.
  - **Deciles** are formed over all scored attempts' log h. Equal h values share a decile.
  - **Within each decile,** the AUC uses average ranks over the pairs where the quantity is defined: the predecessor ran a correction, and for the contraction, it has two Newton residuals with a positive first. Deciles are averaged with weight min(failures, non-failures) among those pairs.
  - **The quantities,** from the predecessor: its first-correction GMRES relative residual (G), its first Newton contraction (N), and its first-correction Krylov count (K).

| Method | rtol | NK | Pairs | No correction before | AUC, log h | G | N | K | K at budget |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BDF2 | 1e-4 | K0 | 102,332 | 81,809 | 0.955 | 0.679 | 0.540 | 0.478 | 70.97% |
| BDF2 | 1e-4 | K1 | 5,794 | 2,922 | 0.972 | 0.666 | 0.539 | 0.547 | 35.62% |
| BDF2 | 1e-6 | K0 | 134,340 | 79,843 | 0.973 | 0.696 | 0.566 | 0.505 | 24.96% |
| BDF2 | 1e-6 | K1 | 21,932 | 3,579 | 0.992 | 0.551 | 0.422 | 0.530 | 6.15% |
| CN | 1e-4 | K0 | 90,400 | 4 | 0.986 | 0.311 | 0.470 | 0.228 | 43.66% |
| CN | 1e-4 | K1 | 7,159 | 0 | 0.973 | 0.563 | 0.514 | 0.516 | 73.08% |
| CN | 1e-6 | K0 | 114,103 | 0 | 0.994 | 0.359 | 0.431 | 0.253 | 30.94% |
| CN | 1e-6 | K1 | 23,090 | 0 | 0.994 | 0.291 | 0.321 | 0.499 | 25.81% |

  - An AUC below 0.5 associates a larger diagnostic with fewer failures within these step-size bins.
  - **Among scored BDF2 pairs,** the cause-S failure rate was 50–52% after a predecessor with no correction, and 3–44% after one with a correction, rounded outward. This is the absence of a measurement, not a convergence quantity, and no rule here uses it.
- **Decision: not admitted,** for four reasons:
  1. **N, the quantity the cited method controls,** adds no consistent signal beyond log h: 0.42–0.57 for BDF2, 0.32–0.52 for CN.
  2. **G adds a modest signal, in opposite directions:** 0.55–0.70 for BDF2, and 0.29–0.36 in three of the four CN cells (0.56 in CN 1e-4 K1). No single set-point rule follows from it.
  3. **The quantity is undefined in 16–80% of scored BDF2 pairs,** because the preceding accepted attempt ran no correction. It is missing where the BDF2 controller acts most.
  4. **A set-point needs tuning,** which v0.4 §0 excludes. log h alone ranks failure at AUC 0.955–0.994.

  All of it is post hoc on the same 41 streams. A convergence-based cap would need its own pre-registered study.

## 9. Order, stops, gates and outputs
This extends v0.4 §8.

**Order:**
1. Register S1-A1.
2. **Code and tests.**
   - **The code:**
     - the ladder job, with the levels, L8g and the saves;
     - the march with partial steps;
     - the control references;
     - the verdict functions of §2.3, §4 and §5.2;
     - t_bind;
     - the C\* choice, and the deferred 128² cell list;
     - the gate scopes and the analysis job graph below.
   - **The tests:**
     - the partial step lands on its time;
     - identical levels give e_k = 0;
     - the verdict precedence of §2.3 on synthetic inputs, each verdict reached, and zero valid points giving NOT ASSESSED;
     - the control precedence of §4 and the condition 3 outcomes, including an inert arm with a failing field;
     - the same-gain rule on synthetic ratios, including an empty comparison set, a missing ratio and JVP(C\*) = 0;
     - a control pair with JVP(B) = 0 giving WORK NOT ASSESSED;
     - the G-E key keeping the three controls apart;
     - t_bind on synthetic traces: accepted and rejected proposals, a snapshot at t_bind, no bind, and a cap that sets dt₀;
     - eligibility and ties in the C\* choice, including C\* = none.
   - Fork CI is dispatched on the commit.
3. **The pilot workflow.** The four ladder jobs run beside the pilot jobs. The analysis jobs below compute v0.4 §5–6, §1.3 and §2–3. Report, then HOLD.
4. **1b,** with its own ladder jobs (§1.1) and the control references. Then the analysis jobs, the report and HOLD.
5. **The C\* choice and the same-gain rule (§5),** with the deferred 128² cell list.
6. **The Stage 1 summary.**

**The gates:**
- **G-F applies to jobs that carry the fidelity run** (the pilot's), as v0.4 §3 sets them. 1b jobs carry none. G-F is not assessed for them and does not gate their analysis.
- **G-E:**
  - **The key** is the planner's problem-qualified cell key (problem, N, seed where the problem has one, method, rtol, NK), plus the run (the arm, or B′).
  - **The eight 64² seed-42 Schnakenberg B programs** keep their Stage 0 references (v0.4 §3), and the runner checks them as v0.4 has it. No other program has a reference.
  - **For every key,** all recorded hashes across its jobs, in the pilot and in 1b, must be equal. The runner records each hash, and the analysis compares them. Any inequality is a G-E failure.
- **Reference jobs** (the ladder and the control references) have no G-E or G-F. Their gates are the RHS identity check and the instability trigger.

**The analysis jobs:** a fixed graph in each wave, independent of any projection.
- **One point job per (N, seed) that the wave judges at replicate 0:** (64², 42) in the pilot, and the (N, seed) of 1b's ladder jobs in 1b.
  - It depends on that (N, seed)'s trajectory jobs and its ladder job, and verifies the SHA-256 manifests of both.
  - It marches the ladder (§1.2), and writes the point tests and t_bind of its runs as a sealed partial output.
- **In the pilot, one pre-check job (§1.3).** It depends on the four ladder jobs, and verifies the Stage 0 inputs against the committed manifest. It decides nothing.
- **In 1b, one controls job (§4).** It depends on the control trajectory jobs and the control reference jobs.
- **One combine job,** after the others.
  - It verifies their sealed outputs.
  - It computes v0.4 §5–6, the verdicts of §2.3 and §3, and, in 1b, condition 3 (§4) and §5.
  - In 1b, it reads the pilot's results from the experiment branch, where the pilot's publish step committed them, and verifies them against their committed checksums. No artifact passes between waves.
- **Each analysis job's timeout is 355 minutes.** A timeout or a missing output HOLDs the wave. One rerun of that job is allowed, since it depends on no new run.
- v0.4's deadlines for trajectory jobs are unchanged: 270 minutes for splitting, no new run after 280, 300 per run, 320 for compute in one job, and 355 for the job.

**STOP adds:**
- a failed RHS identity check in any reference job;
- the instability trigger in a reference job, or in a partial step of the march.

**HOLD adds:**
- **A ladder or control-reference job that times out or leaves no artifact.** One rerun of that job is allowed: it depends on no arm result.
  - If the rerun also fails, the points and control endpoints it serves are not reference-valid.
  - It is reported either way.

**Outputs add:**
- `reference_r2.json`: the levels, the increments and the pre-check;
- `accuracy_r2.json`: the point tests, t_bind and the verdicts;
- `controls_verdict.json`;
- `cap_vs_memory.json`: eligibility, C\*, q_k, the same-gain outcome, and the deferred 128² cell list;
- the saved reference states, as artifacts with v0.4's 90-day retention.

## 10. What S1-A1 does not change
- the base, packages, cells, arms, replicates, hooks and their parameters (v0.4 §1–2);
- the pilot's matrix, job-length rule and gates (v0.4 §3), except the ladder jobs beside it, G-F's scope and G-E's key and rule (§9);
- 1b's matrix, projection and trims (v0.4 §4), except that the control references and 1b's ladder jobs join 1b's total;
- the work metric and its verdict (v0.4 §6);
- the host-class rule (v0.4 §9), except the direct paired ratio of §5.2.

§§1–2 extend v0.4 §§1 and 5.1 to allow the reference ladder and its diagnostic. §2.3 replaces the accuracy verdict, including in the 128² rtol 1e-6 cells that have no B′.
