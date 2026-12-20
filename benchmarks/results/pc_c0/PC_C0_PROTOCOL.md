# PC-C0 protocol v0.2: offline screen of failure-aware step control on the PC-M2 attempt streams

Written on 20 Dec 2026 by Claude. v0.1 and v0.2 amend v0 after Codex's two pre-registration checks, before any PC-C0 quantity was computed (section 11). It is committed byte for byte before the first computation. Thresholds and predictions do not change after any data are seen. A deviation is reported verbatim, as a deviation.

## 0. Questions
PC-P1 closed the preconditioner track with a registered negative. The 20 Dec literature review moves the work into the integrator: the error estimator's auxiliary solve, and what the controller does after a solver failure. PC-C0 answers five questions from the frozen attempt records, with no new solves:

- **Q1 (estimator ceiling, L1).** How many S-rejections does the auxiliary solve cause by itself? Rejecting on an auxiliary failure is a deliberate guard in core (section 1). So this is a ceiling for a replacement estimate, not a count of steps that could simply be accepted.
- **Q2 (failure cycle, L2).** Do the S-rejections follow the cycle that moljax's controller predicts (section 4, P2)?
- **Q3 (stiffness limit, L3).** Does the reaction radius predict S beyond h alone? If not, the stiffness limit reduces to a fixed cap, which is the existing `PIDParams.dt_max`.
- **Q4 (solver load, L4, and work).** Does the previous step's Krylov load add information? How much work do S-attempts consume?
- **Q5 (rules).** Under an outcome model validated out of trajectory, which failure-aware rules would reduce the work per unit simulated time? This is an upper bound for screening. Only an online run (PC-C1) can confirm a rule.

## 1. Prior-evidence check (a standing step from this phase on)
Before a lever is registered, this section lists the earlier tests that touched it.

- **Söderlind filters and a post-rejection growth cap.** Phase D, D1 (fork `experiment/controller-filters`, 17959c3) implemented opt-in digital filters (PI34, PI42, H312PID) with `max_factor_after_reject`.
  - D3's H2 was not assessable as frozen.
  - Post hoc, on the adaptive-ETD problems, the filters roughly halved step-ratio roughness without reducing work.
  - That was not CN/BDF2 with Newton–Krylov, so L5 is not registered here as a work lever. Roughness is reported descriptively only.
- **Reaction-stability limiter.** The Phase D assessment proposed h ≤ c/max ρ(J_R) and dropped it without a test. Testing it here is not a re-test.
- **The baseline controller.** It includes our merged estimator-order correction (PR #8): order 2 for CN and BDF2, and `growth_factor` capped at 1.
- **dt_max** (PC-M2 H4, descriptive). The comparison was 1.0 against 4.0. Both are far above the S band, so it did not test a cap below the band.
- **PC-M3 Stage A** tested Newton–Krylov settings and a sparse-LU oracle. **PC-P1** tested reaction-aware preconditioners and deflated restarting. Neither changed the estimator or the step controller.
- **The estimate-validity guard (Pavlov, 0e7f223, 17 Sep 2026).** `_error_estimate_converged` rejects a step whenever any solve feeding the error estimate is unconverged or non-finite.
  - Its documented counterexample is u' = −2u²(u − 1/2), u0 = 1, dt = 1, with one Newton iteration. CN converged to 0.5 and BE failed at 0.5. Their difference was zero, and the step was accepted with y = 0.5 against the reference 0.6510085678.
  - So L1 cannot simply stop rejecting on an auxiliary failure, as the 20 Dec literature review suggested. It must replace the estimate's ingredients and keep the guard on the new ones.

**Conclusion.** L1–L4 have never been tested. L5 has a neutral post-hoc result on another integrator family.

## 2. Data (frozen)
- **Streams.** The PC-M2 attempt streams of GitHub Actions run 47703751061 (artifacts `pc-m2-trajectory-{case}`, file `attempts.jsonl.gz`). The 64² streams are the same files that PC-P0 and PC-P1 used. G0 checks every stream against these SHA-256 values, taken from the frozen manifests:

| Resolution | Method | rtol | `attempts.jsonl.gz` SHA-256 |
| --- | --- | --- | --- |
| 64² | BDF2 | 1e-4 | `fb5e8db3759d958bbff41c6b9db6d958b35cc3aafefd02c355a03da422dc4a39` |
| 64² | BDF2 | 1e-6 | `dca6a89032ea18ca0666f6e62f1cef071089f3c98a80af63b931d19d52f5c818` |
| 64² | CN | 1e-4 | `9f9bcda0e150106ceb74ae6972f195725621c0f20431e6d19ddee161aa2aa8fe` |
| 64² | CN | 1e-6 | `e4f98dfddb50574d86e9f4604ed33c1242dc21c395048c38cf9388c534d4a8c7` |
| 128² | BDF2 | 1e-4 | `978c36ddb6e99601c5a16423395e9a14a35510e741f0613838588b0f5c71ffc7` |
| 128² | BDF2 | 1e-6 | `8456b26efb69555c0c2c778441e253e4516f68c8b580ad3e0b925f200376cd5b` |
| 128² | CN | 1e-4 | `0c9ef8eba3e1988e3826cb3953ab09db4e4015e8b2b8c8c065acf8dfa3f948cb` |
| 128² | CN | 1e-6 | `3613b133b666fa53ea4baf0b7fa90d86f95bd202a9a3c1157f23bfef9fa1e9c9` |

- **Cases and expected counts** (`benchmarks/results/pc_p1/population_h.json`):

| Case | Attempts | S |
| --- | ---: | ---: |
| schnakenberg_64_periodic_bdf2_0.0001_D1 | 15,290 | 7,631 |
| schnakenberg_64_periodic_bdf2_1e-06_D1 | 20,802 | 7,765 |
| schnakenberg_64_periodic_cn_0.0001_D1 | 12,464 | 6,167 |
| schnakenberg_64_periodic_cn_1e-06_D1 | 16,121 | 5,340 |
| pooled | 64,677 | 26,903 |

- **Provenance.** The streams were produced at 5a6d87b (fork `run/pc-m2`, 6 Dec). Claude checked it against bb07377 on 20 Dec:
  - `dt_policy.py` is byte-identical;
  - `stepping.py` differs only in input validation, an IMEX threshold and a first-step clip to [dt_min, dt_max]. The clip is inactive here (dt0 = 0.01 ≤ dt_max = 1.0);
  - `newton_krylov.py` differs only in docstrings.

  So the controller and the accept and reject path that produced the streams are those of bb07377. PC-C0 and the G0b references are pinned to bb07377.
- **Horizon.** A row's `t` is the attempt's start time. Each trajectory's end is the `final_time` in its metadata (`pc_m2_worker.py`).
- **Settings (PC-M2).**
  - Problem: 64² periodic Schnakenberg, γ = 1000, D_v = 40, FFT diffusion preconditioner.
  - NKParams defaults: restart 20; budget 50, run as at most 3 cycles (≤ 60 iterations); GMRES tolerance 1e-6; at most 10 Newton iterations; Newton tolerance 1e-8.
  - PIDParams defaults: safety 0.9, kI 0.7, kP 0.4, factors in [0.2, 5]; dt0 0.01; atol = 0.01·rtol; dt_max 1.0; max_rejections_per_step 10.
  - Core: 5a6d87b, which on this path is functionally identical to bb07377 (above).
- **Held-out resolution (descriptive only).** The four 128² streams are used only for P7.
- **Replicates.** The two `_rep` streams (CN, rtol 1e-4, at 64² and 128²) are byte-identical to their primaries. Codex checked this on 20 Dec with SHA-256 and `cmp`. They confirm same-host determinism and are not used further.
  - Host-to-host variability is not measured here. Earlier runs across machines and JAX versions differed by up to 25% in attempts for CN and 9% for BDF2. This is stated beside G2 as context; G2's tolerances are unchanged.
- **Not in the records:** Newton residuals per iteration, GMRES residual histories, predictor values, and any error estimate at an untried h.

## 3. Definitions
- **Attempt classes.** A row with `accepted = true` is A; its stored `cause` is JSON null. Rejected rows carry S, E, O or O-terminal in `cause`. G0 compares the recomputed raw cause, null included, before the A label is applied.
- **S-cause classes**, for S only:
  - S_aux: primary converged, and the auxiliary is not converged or not finite;
  - S_pri: primary not converged, auxiliary converged and finite;
  - S_both: everything else.
- **S-episode.** A maximal run of consecutive rejected attempts whose first attempt is S. Its anchor h_f is the h of that first attempt.
  - **Gap g:** the number of accepted attempts between one S-episode and the next. E-episodes in between are counted separately.
  - **Ratio r** = h_f(next) / h_f(previous).
- **ρ_last.** ρ = h_rho / h of the most recent accepted attempt with a smaller id. It is the reaction radius of the mean 2×2 reaction block at that attempt's start state, so it lags by one accepted step. Codex confirmed this definition against `pc_m2_observer.py` on 20 Dec. It also confirmed `h_prev`: the last accepted step size, seeded with the initial step before the first acceptance and retained across rejections.
- **σ̂** = θ_aux·h·ρ_last, with θ_aux = 1 (the auxiliary is backward Euler for both CN and BDF2).
- **Krylov load.** From the most recent accepted attempt:
  - K_prev = max(primary, auxiliary) of `first_krylov_iterations` / 60;
  - exhausted_prev = either solve's `krylov_budget_exhausted`.
- **Work.** JVPs per attempt = `primary.jvps + auxiliary.jvps`, the NFE-type metric of the paper. Residual evaluations are reported separately. Wall time is not used.

## 4. Registered predictions (Claude)
**P1 (S causes).**
- Pooled S_aux / S lies in [0.52, 0.80], step A's Wilson interval for 27/40.
- S_pri / S ≤ 0.05.
- S_aux / S is larger in each CN case than in the BDF2 case at the same rtol. The rationale is θ_aux/θ_pri:
  - it is 2 for CN and for the BDF2 start-up step, whose primary is CN;
  - for later BDF2 steps it is α0 = (1 + 2ω)/(1 + ω), with ω = h/h_prev. That is 1.5 at constant step and always below 2.

**P2 (the failure cycle)** [informal derivation from bb07377's controller].
- **The cut.** An S-rejection with error ratio e ≤ 1, with the step clamps inactive, multiplies h by 0.9 · 0.5 · 0.5 = 0.225: `handle_rejected_step`, then the shrink in `implicit_robustness_dt`, then the driver's halving in `reject_step`.
- **The regrowth.** If the next attempt is accepted with a small error ratio, the PI factor saturates at 5, so the next attempt is 1.125 h_f.
- **The cycle.** With the clamps inactive, the PI growth saturated at 5, and h\* < h_f ≤ h\*/0.225 for a sharp solver limit h\*, an S is followed by an A, and the next S anchor is 1.125 h_f. The alternation stops when the anchor leaves that interval: the retry at 0.225 h_f then fails too.
- **What is known.** The S share at rtol 1e-4 (0.495 and 0.499) agrees with alternation, but the episode structure has not been measured.
- **Predicted:**
  - at rtol 1e-4, pooled over CN and BDF2, at least 0.80 of S-episodes have g = 1, and the median r is in [1.0, 1.25];
  - for each method, the fraction with g = 1 is lower at rtol 1e-6 than at 1e-4.

**P3 (stiffness quantity).**
- Pooled AUC(σ̂) ≤ AUC(h) + 0.005, so ρ_last adds no discrimination. Both AUCs are computed over the same attempts: those after the start-up prefix (section 6).
- The per-case h_50 (P(S) = 0.5 in a per-case logistic fit in log h) varies by at most a factor 2 across the four cases.

**P4 (Krylov load).** Adding K_prev, exhausted_prev and log(h/h_prev) to M1 (section 6) improves pooled LOTO log-loss by less than 2% relative.

**P5 (work).**
- S-attempts hold at least 0.50 of pooled JVPs.
- The auxiliary solves of S_aux attempts hold at least 0.15 of pooled JVPs.

**P6 (rules, conditional on G1 and G2).**
- (a) M(0.7, 5, 1.2) has a lower W_c than H1 in every case.
- (b) Within C_fixed, the lowest pooled W is at σ* = 400.
- (c) At least one arm passes the screen.

**P7 (resolution, descriptive, only if 128² streams exist).** For each method and rtol, h_50 at 128² is within a factor 1.5 of h_50 at 64².

A failed prediction is reported as failed. Nothing is refitted to rescue it.

## 5. Gates
- **G0 (integrity).**
  - Every stream's SHA-256 equals section 2's table.
  - Per-case attempt and S counts equal the table in section 2 exactly.
  - Recomputing the cause from the record fields with the PC-M2 rule reproduces `cause` on every record.
  - Ids are consecutive.
  - t is non-decreasing over accepted attempts.
  - Failure → STOP.
- **G0b (controller).**
  - **Unit check.** The NumPy controller equals the composition of bb07377's `pid_controller_dt`, `handle_rejected_step` and `implicit_robustness_dt`, on 10,000 seeded random inputs to within 4ε relative. The composition:
    - is taken in `propose_dt`'s order;
    - is followed by the driver's reject halving with its dt_min floor;
    - rebuilds the robustness flag from both solves' convergence and finiteness, as `_error_estimate_converged` does.
  - **Replay check.** Replaying each logged trajectory through it reproduces the next logged h on at least 99.5% of attempts (relative difference ≤ 1e-12), excluding the final step's clamp to `final_time`. The inputs are the logged h, the error ratio, the accept flag, and both solves' convergence and finiteness flags. Every mismatch class is reported by stage.
  - Below 99.5% → STOP and report.
- **G1 (outcome model, leave-one-trajectory-out).** For the selected model, on each of the four held-out cases:
  - AUC ≥ 0.95;
  - over decile bins of predicted P(S) with at least 100 attempts, max |observed − predicted| ≤ 0.10.
- **G2 (simulator).** The simulated baseline (100 replications, seeds 0–99) reproduces each logged trajectory within:
  - S share ±0.05 absolute;
  - attempts per unit simulated time ±20%;
  - JVPs per unit simulated time ±20%.

  For context only: across hosts, CN attempt counts have differed by up to 25% (section 2).
- **If G1 or G2 fails:** no arm's numbers are evidence. P1–P5 are still reported, and the decision follows section 8's "replay not valid" branch.

## 6. Models
**Outcome model.** Logistic regression for P(S | features), fitted by maximum likelihood on standardized features with an L2 penalty of 1e-6 (SciPy L-BFGS). The family:
- M0: log h and the stage indicator (cn or bdf2; the `bdf2_startup` rows lie in the excluded prefix);
- M1: M0 + log ρ_last;
- M2: M1 + K_prev + exhausted_prev + log(h/h_prev).

**Selection.** The simplest model whose pooled LOTO log-loss is within 1% of the best.

**Fitting excludes the start-up prefix:** every attempt up to and including the first acceptance is excluded and counted. Every `bdf2_startup` row lies in that prefix, so the stage indicators are cn and bdf2 only.

**Error model.**
- C_i = error_ratio_i / h_i², from accepted and E-rejected attempts with a finite error ratio. The exponent 2 is moljax's `compute_error_order` for CN and BDF2.
- C(t) is the step function of the most recent such attempt with t_i ≤ t. The predicted error ratio is C(t)·h², and E means C(t)·h² > 1.
- **G-err (reported, not gating):** the median |log(C_{i+1}/C_i)| over consecutive accepted attempts. It is flagged if it exceeds log 2.

**Cost and record model.**
- For a simulated attempt of outcome A, E or S, draw one whole logged record of the same case, stage and outcome, from the same bin of 20 equal log-h bins over the case's range. The draw supplies:
  - JVPs and residual evaluations;
  - `first_krylov_iterations` and the exhausted flags of both solves;
  - for S, the error ratio passed to `handle_rejected_step`.
- An empty bin uses the nearest non-empty bin, and each such draw is counted. An arm with more than 5% of its draws extrapolated is flagged "cost extrapolated".

**Simulator.**
- **Run.**
  - **The prefix.** Each replication first replays the logged prefix, up to and including the first accepted attempt, identically in every arm, with its work and controller state. Model-based decisions start after that acceptance.
  - **The horizon.** Advance to the trajectory's `final_time`, clamping the last attempt to it.
  - A replication that reaches 2× the logged attempt count stops and is flagged.
  - A run of 10 consecutive rejections is counted as a terminal event, and the replication continues.
- **Each attempt:**
  - the features come from ρ(t) (the logged step function), the last simulated accepted record (K_prev, exhausted_prev) and the last accepted h (h_prev);
  - S is drawn from the selected model;
  - otherwise the error model decides between E and A;
  - the arm's controller then proposes the next h (B's, or G's with its own growth clamp), and the arm's caps apply: h_next = max(dt_min, min(proposal, caps)).
- **O.** O and O-terminal are not modelled; their logged counts are reported.
- **Common random numbers.** Replication r uses the same seeds in every arm, with separate streams for outcomes and record draws. Vectorizing over replications is allowed. A test must show it equal to a per-replication reference on a small case.
- **Order and runtime estimate.** The order is G0, G0b, the descriptive results and the model fits, G1, then the runtime estimate (one arm, one case, 10 replications), then G2 and the arms. If the estimated full run exceeds 2 hours, STOP and report the estimate.

## 7. Arms
B is the baseline: moljax's controller as in PC-M2. No arm except G(10) ever raises h above B's proposal at the same simulated point. G(10) changes the PI growth clamp itself, so it is exempt from that bound and from the error-ratio bound in section 8.

- **H1, the CVODE-style hold** (SUNDIALS CVODE: no change in step size or order on the step after a failure). On the first accepted attempt after any rejection, the next proposal is at most that attempt's h. One step only.
- **M(β, N_hold, η_post), failure memory.**
  - An S at h_f arms the memory.
  - While it is armed, every proposal is capped at β·h_f. A proposal made after an accepted attempt is also capped at η_post times that attempt's h.
  - It disarms after N_hold accepted attempts. A new S re-arms it with its own h_f.
  - Grid: β ∈ {0.25, 0.5, 0.7, 0.9}, N_hold ∈ {1, 5, 20}, η_post ∈ {1.0, 1.2, 1.5}. That is 36 arms; the default is (0.7, 5, 1.2).
- **G(η_max).** The growth cap 5 becomes η_max ∈ {2, 10}: 2 arms.
- **C_fixed(σ\*).** h ≤ σ\*/(27.7·γ·θ_aux), with γ = 1000 and θ_aux = 1.
  - σ\* ∈ {90, 150, 250, 400}, giving caps of 3.249e-3, 5.415e-3, 9.025e-3 and 1.444e-2: 4 arms.
  - This is `PIDParams.dt_max`; no core change.
  - **In replay,** the cap applies to every proposal after the common logged prefix. A real `dt_max` would also clip the first step (PC-C1).
- **C_ρ(σ\*).** h ≤ σ\*/(c_ρ·θ_aux·ρ_last), with c_ρ = the pooled median of 27.7γ/ρ over accepted attempts (recorded). Same σ\* grid: 4 arms.
- **K(f_K).** If the last accepted attempt had K_prev ≥ f_K or exhausted_prev, then η ≤ 1 for the next attempt. f_K ∈ {0.33, 0.5, 0.8}: 3 arms.
- **Combinations** (4):
  - M(0.7, 5, 1.2) + C_fixed(150);
  - M(0.7, 5, 1.2) + K(0.5);
  - H1 + C_fixed(150);
  - M(0.7, 5, 1.2) + G(2).
- **Total:** 55 arms, including B.
- **L1, the estimator, is not replayable.** Only P1's ceiling is measured.

## 8. Screen and decision
**W.** W_c is the arm's JVPs per unit simulated time on case c, divided by B's, as a mean over replications. The pooled W is the total JVPs over the total, summed over the four cases. Each replication's ratio is paired with B's in the same replication, and the 5th–95th percentiles of the paired ratios are reported.

**An arm passes if all of these hold:**
1. pooled W ≤ 0.75;
2. W_c ≤ 1.05 in every case;
3. pooled simulated S ≤ 0.5 × B's;
4. the 95th percentile of the pooled paired ratio is ≤ 1.0;
5. it carries no cost-extrapolation or attempt-cap flag.

**Shortlist for PC-C1.**
- From each family (M, C_fixed, C_ρ, K, G, combinations), the passing arm with the lowest pooled W.
- Of those, at most 3 by pooled W.
- H1, as the literature control, and B.

**No arm passes.** A registered negative for failure-aware control under replay. PC-C1 is not run for controller rules, and the next step is the L1 design note.

**Replay not valid (G1 or G2 fails).** If Georgios chooses to go on, PC-C1 runs the literature defaults (H1, M(0.7, 5, 1.2) and C_fixed(150)) with no screening claim.

**Accuracy** cannot be judged offline. For every arm except G(10), h is at most B's at the same point, so the error-model value C(t)·h² is at most B's there. On S outcomes the controller's error ratio is the sampled record's, so this bound does not apply to it. PC-C1 measures global error against a reference.

## 9. Outputs (branch `experiment/pc-c0-controller-replay`, cut from `experiment/pc-p0-krylov-flags`)
- `benchmarks/pc_c0_replay.py`, `tests/test_pc_c0_replay.py`.
- In `benchmarks/results/pc_c0/`:
  - this protocol;
  - `descriptive.json` (gates G0, G0b and G-err; P1–P5 and P7; stream hashes);
  - `outcome_model.json` (the fits, LOTO metrics, calibration bins, the selection, G1);
  - `replay.json` (G2, every arm: W_c, pooled W, its band, S, E, attempts, flags; the shortlist);
  - `arms.csv.gz` (per arm, case and replication);
  - `PC_C0_REPORT_TABLES.md`, tables only and no interpretation.
- **Tests:**
  - the S-cause partition is exhaustive and exclusive;
  - episode segmentation on a synthetic stream;
  - the controller unit check (G0b);
  - an identity arm reproduces B bit for bit with the same seeds;
  - **the analytic cycle:**
    - **the setup:** a deterministic outcome (S if and only if h > h\*), a start with h\* < h_f ≤ h\*/0.225, the step clamps inactive, a constant C small enough that the PI factor saturates at 5, and a failure error ratio ≤ 1;
    - **the expected result:** the simulated baseline alternates S and A with r = 1.125, until h_f exceeds h\*/0.225;
  - the vectorized simulator against the per-replication reference;
  - LOTO folds hold out exactly one case.

## 10. Pitfalls, stated in advance
1. **Censoring.** Outcomes are observed only where moljax's controller tried. The outcome model carries every counterfactual, and G1 tests it out of trajectory.
2. **Trajectory dependence.** The logged state at time t stands in for the state a rule would visit at t. Schnakenberg trajectories already differ by up to 25% in attempts across hosts, so only the statistics are assumed to carry over.
3. **The estimator is not replayable.** Core computed the Newton initial guesses, including the BDF2 predictor (`_bdf2_predictor`), but the attempt records do not store them.
4. **Cost range.** Record draws stay inside the observed h range, and extrapolation is flagged.
5. **Optimism.** As in replay evaluation of bandit policies, the screen is an upper bound. PC-C1 is the confirmation.
6. **Common random numbers** sharpen the paired comparisons but do not remove model bias. That is G2's job.

## 11. Amendments (20 Dec, before registration)
Neither v0 nor v0.1 was committed, and no PC-C0 quantity had been computed.

**v0 → v0.1.** Codex's first check found items 1–9 and the two execution points. Claude verified each against the code and added item 10.
1. **§2 provenance.** The streams come from 5a6d87b. The pinning to bb07377 is now stated and justified.
2. **§3.** A is derived from `accepted`; the stored `cause` is null.
3. **§4 P1 rationale.** The start-up ratio is 2, and BDF2's α0 is variable. The prediction itself is unchanged.
4. **§§4, 5, 9.** The 0.225 cut needs the clamps inactive. G0b composes the helpers with the driver's reject halving and floor, and the robustness flag includes finiteness.
5. **§6.** The start-up prefix is replayed identically in every arm, and the start-up indicator is dropped from fitting.
6. **§§2, 6.** The horizon is `final_time` from the metadata.
7. **§§7, 8.** G(10) is exempt from the same-point bounds.
8. **§7.** C_fixed applies after the common logged start.
9. **§10.** Core computed the predictors but did not save them.
10. **§§0, 1 (Claude).** Core's estimate-validity guard, and what it means for L1.
11. **Execution.** The runtime estimate comes after the model fits. The 128² primaries are used for P7, and `_rep` is descriptive only.

**v0.1 → v0.2** (Codex's second check, 20 Dec; Claude verified each, and added items 18 and 19):
12. **§1.** Stage A's sparse-LU oracle and PC-P1's deflated restarting are now named.
13. **§1.** The guard's counterexample: CN converged, BE failed, and the difference was zero.
14. **§2.** The replicates are byte-identical to their primaries, so they only confirm determinism. The cross-host spread is stated as context.
15. **§4 P2.** The alternation holds only while the anchor stays in (h\*, h\*/0.225].
16. **§5 G0b.** The replay check states both solves' convergence and finiteness flags.
17. **§8.** The same-point bound refers to C(t)·h², not to the sampled S error ratio.
18. **§§2, 4, 5 (Claude).** The eight stream SHA-256 values are now pinned for G0, and P3's two AUCs share one attempt set.
19. **§§6, 7 (Claude).** The simulator names G's own growth clamp. M's caps are now stated as rules on every proposal while armed.

Predictions P1–P7, gates G0–G2, the arms, the screen and every threshold are those of v0.

## References
Identity of each was verified through OpenAlex on 20 Dec.
- **Read in full** by the 20 Dec literature review:
  - Gresho, Griffiths and Silvester, SIAM J. Sci. Comput. 30 (2008), [doi:10.1137/070688018](https://doi.org/10.1137/070688018), pp. 2018–2033;
  - Hosea and Shampine, Appl. Numer. Math. 20 (1996), [doi:10.1016/0168-9274(95)00115-8](https://doi.org/10.1016/0168-9274%2895%2900115-8);
  - Einkemmer, Appl. Numer. Math. 132 (2018), [doi:10.1016/j.apnum.2018.06.002](https://doi.org/10.1016/j.apnum.2018.06.002), through §4.
- **Not read in full:**
  - Söderlind and Wang, J. Comput. Appl. Math. 185 (2006), [doi:10.1016/j.cam.2005.03.008](https://doi.org/10.1016/j.cam.2005.03.008);
  - Söderlind, ACM TOMS 29 (2003), [doi:10.1145/641876.641877](https://doi.org/10.1145/641876.641877);
  - Gustafsson, ACM TOMS 20 (1994), [doi:10.1145/198429.198437](https://doi.org/10.1145/198429.198437);
  - Hochbruck, Lubich and Selhofer, SIAM J. Sci. Comput. 19 (1998), [doi:10.1137/S1064827595295337](https://doi.org/10.1137/S1064827595295337);
  - Kraaijevanger and Schneid, Numer. Math. 59 (1991), [doi:10.1007/BF01385774](https://doi.org/10.1007/BF01385774).
- **Software documentation:** SUNDIALS CVODE, [Mathematical Considerations](https://sundials.readthedocs.io/en/latest/cvode/Mathematics_link.html). It states that no change in step size or order is made after a failure, that η_cf = 0.25, and that η_max is 10. Checked on 20 Dec.
