# PC-M2 protocol: solver-level relevance of linear-solver improvements, and validity of matrix-free spectral predictors

Registered before any registered PC-M2 measurement. The only prior data are PC-M1 (benchmarks/results/pc_mf/) and the unregistered N = 8 smoke and reconnaissance probes.

## Questions
- **Q1.** In moljax's adaptive CN and BDF2 integration, with the FFT diffusion preconditioner and the default Newton–Krylov settings, what share of the work is linear-solver work, and why are steps rejected?
- **Q2.** How much of the total work could an improved linear solver remove? This is estimated by accounting along the observed step sequence, together with exact-solve replays.
- **Q3.** Do the remainder bound δ̂\_FFT and the field of values of the left-preconditioned Newton operator predict the Krylov work that a Newton system actually needs?

## Fixed design
- **Cases.** Systems, parameters, initial conditions and final times are those of PC-M1: Brusselator Hopf, Brusselator Turing, Schnakenberg (γ = 1000) and Gray–Scott, periodic at N = 64 and 128, plus Brusselator Turing with Neumann (DCT) boundaries at N = 64. That makes 9 cases.
- **Integrators.** moljax adaptive_integrate with CN and BDF2, rtol 1e-4 and 1e-6, atol = 0.01·rtol, initial step 0.01, and the PIDParams defaults otherwise. Further settings:
  - max_steps = save_every = 2,000,000;
  - max_rejections_per_step = 10.
- **dt_max.** D1: 1.0 (5.0 for Gray–Scott). D4: 4.0 (20.0 for Gray–Scott).
- **Linear solver.** The FFT diffusion preconditioner (DCT for Neumann), as in PC-M1, with the NKParams defaults:
  - GMRES: relative tolerance 1e-6 on the left-preconditioned residual, restart 20, and a budget of 50 iterations executed as at most 3 cycles (≤ 60 iterations).
  - Newton: at most 10 iterations, absolute tolerance 1e-8 on the unweighted 2-norm of the residual.
  - Line search: up to eight candidates, starting at damping 1 and ending at 1/128 if all eight are tried.
  - moljax core is not changed. The study pins the source hashes of the core modules it instruments.
- **Trajectories.** 9 cases × 2 integrators × 2 tolerances × 2 dt_max = 72, plus 6 replicates (see Execution).
- **Complete trajectory.** One whose core status is SUCCESS at the planned final time. Records from an incomplete trajectory, including its O-terminal attempt, are reported descriptively and enter no hypothesis.

## Records per attempt
- **Attempt:** t, h, integrator stage (CN, BDF2 start-up, BDF2), accepted, terminal status, error ratio.
- **For each of the two solves** (primary and auxiliary):
  - converged and finite; Newton iterations; Krylov iterations;
  - residual evaluations, including the initial residual and every line-search candidate;
  - JVPs, including the initial and per-cycle residual products;
  - preconditioner applies; GMRES cycles;
  - corrections whose budget was exhausted, meaning the exit residual is above the tolerance after the last cycle;
  - line-search candidates; final residual norm.
- **Every accepted attempt:** h·ρ(J̄) at its start state.

## Rejection causes
Each rejection gets exactly one cause, tested in this order:
1. **O-terminal:** the attempt ends the run, for example a non-finite primary candidate.
2. **S:** the primary or auxiliary solve did not converge, or the auxiliary candidate is non-finite.
3. **E:** both solves converged with finite candidates, and the error ratio is finite and greater than 1.
4. **O:** any other rejection, for example a non-finite error ratio.

## Work model
- **Representative linearisation.** For each case, use the accepted attempt with the lowest ID in the R_A reservoir of its D1, CN, rtol 1e-4 trajectory. It is frozen once and used in both sessions.
- **Unit costs** per (system, N, basis), at that linearisation: one residual evaluation, one JVP, one preconditioner apply.
  - Measured on the laptop as medians over 50 calls after warm-up.
  - Two sessions at least 30 minutes apart, with the operations in a seeded random interleaved order.
  - The unit cost is the mean of the two session medians.
- **Work quantities.**
  - W_i = Σ counts × unit costs, for attempt i; W = Σ_i W_i over all attempts of a complete trajectory.
  - K_i is the cost of attempt i's JVPs and preconditioner applies inside GMRES.
  - s = Σ_i K_i / W.
- **Gate G-cost.** On the laptop, for each of
  - Turing periodic N = 64, CN, rtol 1e-4, D1;
  - Schnakenberg periodic N = 64, CN, rtol 1e-4, D1;

  make one warm baseline run and one observed run. The baseline uses no work-count observer and no host callbacks. It records the accepted times and step sizes in device-side scalar buffers and keeps sparse state history, and its measured wall time includes that scalar recording. The observed run must reproduce the baseline's full scalar trace and final state bitwise. Its counts then give the predicted W, which must lie within 25% of the unobserved run's measured wall time.
  - Runner counts are not used for G-cost.
  - If G-cost fails: report raw counts by operation, and report W, s, C, H1, H2's share of W in rejected attempts, the cost parts of H4 and the replicate comparison of s as not assessable. A count share does not substitute for a cost share.

## Exact-solve replay
- **Reservoirs per trajectory** (Algorithm R, fixed seeds recorded), each holding up to 100 attempts:
  - R_S, drawn from all S-rejections;
  - R_A, drawn from all accepted attempts.

  Each saved attempt keeps its start state, the previous state for BDF2, h, and the stage.
- **Replay.** The same Newton rules, with the GMRES correction replaced by an exact sparse-LU solve of the padded Newton matrix, reassembled at each Newton iterate. Both solves are replayed, and the error ratio is recomputed from the replayed candidates.
- **Rescue.** An R_S attempt is rescued if both replayed solves converge with finite candidates and the replayed error ratio is ≤ 1.
  - An observed LU failure counts as a non-rescue.
  - A missing replay artifact counts as missing; the trajectory's C is then incomplete.
- **Ceiling estimate.** Let f_S be the rescued fraction of R_S, and let S be the set of S-rejected attempts. Then

  C = [Σ_i K_i + f_S · Σ\_{i∈S} (W_i − K_i)] / W.

  - If the trajectory has no S-rejection, f_S is not applicable and C = s.
  - C is an accounting estimate along the observed step sequence, not a bound for the whole trajectory.
- **R_A replays** are descriptive: they report the difference in Newton iterations between LU and GMRES.

## Predictors (N = 64 and D1 only)
- **Eligible attempts.** Attempts in R_A whose primary solve took at least one Newton correction.
- **Sample.** From each N = 64, D1 trajectory:
  - the eligible attempt with the largest h·ρ(J̄);
  - then the lower median, by h·ρ(J̄), of the remaining eligible attempts.

  Ties are broken by attempt ID. This targets 20 trajectories × 2 = 40 Newton systems, each taken at the first Newton iterate of the attempt's primary solve. A trajectory with fewer than two eligible attempts contributes what it has.
- **Operator.** The full padded, left-preconditioned Newton operator P⁻¹A used by core. The same operator serves every predictor and the target.
- **δ̂ predictor.**
  - δ̂ = γh · max_j √m_j · ‖J_j‖₂, where m_j counts the padded rows mapped to site j and J_j is the pointwise reaction block, with core's BDF2 scaling.
  - k_δ = ⌈ln(1e-6)/ln δ̂⌉ for 0 < δ̂ < 1, and k_δ = 1 for δ̂ = 0.
  - Otherwise, or if δ̂ is non-finite, the predictor abstains.
- **Field-of-values predictor.**
  - moljax numerical_range with 32 angles, 2 restarts and 80 iterations gives a disk with centre c and radius r; let q = r/|c|.
  - k_F = ⌈ln(1e-6/2)/ln q⌉ for 0 < q < 1, and k_F = 1 for q = 0. The constant 2 is a heuristic estimate, not a certificate.
  - The predictor abstains if the supports are inconsistent or uncorroborated, the origin is enclosed, c = 0, q is non-finite, or q ≥ 1.
- **Target.** Unrestarted left-preconditioned GMRES iterations to relative 1e-6 on the same system.
  - It is censored at 400.
  - A zero right-hand side is recorded separately and excluded.
  - A non-finite result, or a failed independent true-residual check below 400, is target-defective and excluded.
- **PR #18 matrix-free estimate.** Reported descriptively (window, abstention, cost). It enters no hypothesis.

## Hypotheses (thresholds fixed here)
- **H1 (ceiling at D1):**
  - C < 0.15 in all 28 D1 configurations of Hopf, Gray–Scott, Turing periodic and Turing DCT;
  - C ≥ 0.25 in at least 4 of the 8 D1 Schnakenberg configurations.
- **H2 (rejection causes, descriptive):**
  - For each configuration: the fractions of O-terminal, S, E and O over its rejected attempts (not applicable if there are none), and the share of W in rejected attempts.
  - The decision uses Schnakenberg's D1 counts, pooled by summing over its 8 configurations.
- **H3 (predictor validity):**
  - **Sample.** A missing required trajectory or selected probe leaves H3 incomplete. Once those inputs are accounted for, the H3 sample is the set of systems with a valid or censored target that remain after the eligibility and target exclusions. H3 is assessable only if that set has at least 36 systems.
  - **Criterion.** For each predictor, Spearman ρ ≥ 0.7 between its count and the target over the sample.
  - **Ranking.**
    - An abstention ranks as tied above every count.
    - A censored target ranks as tied at the top.
    - Ties take average ranks.
    - If either ranking is constant, that predictor is not assessable.
  - **Coverage.** A predictor is assessable only if it abstains on at most 10 systems of the sample.
  - **Secondary.** The field-of-values predictor is "worth its cost" only if its ρ exceeds δ̂'s by at least 0.10. "The cheap bound suffices" is said only if δ̂ is assessable, meets ρ ≥ 0.7, and the field-of-values predictor is not worth its cost.
- **H4 (dt_max, descriptive):** D4 against D1, for each configuration:
  - the h·ρ(J̄) distribution over all accepted attempts;
  - accepted and rejected attempts; the causes;
  - W, s and C.
- **H5 (descriptive):**
  - Newton iterations per solve;
  - the share of corrections with exhausted budgets;
  - line-search use: the candidate counts, and the fraction of Newton corrections that tested more than one candidate;
  - the RMS final residual per entry;
  - for each predictor, the ratio k/target, over finite predictions and positive, uncensored targets.

## Decision
- **If H1 holds:** further linear-solver or preconditioner development is not worthwhile at the default settings, except possibly for Schnakenberg. This is reported as the validated negative result.
- **Next study.** From Schnakenberg's pooled D1 rejection fractions:
  - S > 0.5: the Newton and linear-solver settings on Schnakenberg are nominated from the pooled rejection counts. C is reported where assessable, as a fixed-sequence accounting estimate and not as a bound on a new trajectory. If C is unavailable, that is stated, and the count-based nomination stands;
  - E > 0.5: the CN/BDF2 error estimate and controller, starting with a design note to the moljax author;
  - otherwise: both questions stay open, and both fractions are reported.
- **If H3 holds** for the field-of-values predictor: the spectral decision procedure is supported as predictive on this sample. The "cheap bound suffices" statement is made only under the H3 secondary rule.
- **If H3 fails, or is not assessable:** this is reported as such.

## Execution
- **Runners.** Each trajectory runs in one GitHub-hosted job of at most 6 hours, with no mid-trajectory resume.
  - A trajectory that is missing or incomplete is reported as such, and every hypothesis that needs it is reported as incomplete.
  - Replays and predictor probes may run in separate jobs, from the saved attempts.
- **Replicates.** CN, rtol 1e-4, D1 for the five N = 64 cases, plus Schnakenberg periodic N = 128, each run once more in a different job.
  - A configuration is host-variable if, between the two runs, any of these exceeds 0.10:
    - a relative difference in accepted or rejected counts, with denominator max(1, primary count);
    - an absolute difference in a cause fraction or in s.
  - Comparisons that are unavailable are reported as such.
  - The designated primary job enters the hypotheses, whichever job finishes first.
- **Summary.**
  - The hosted summary contains every timing-independent quantity, and the laptop reproduces it byte for byte.
  - The laptop then finalizes the cost-dependent quantities from the unit-cost sessions: W, s, C, H1, H2's share of W in rejected attempts, the cost parts of H4, and the replicate comparison of s.
- **Laptop.** Under the laptop rules, the registered laptop activities are the unit-cost sessions and G-cost. The capped N = 64 probe and the offline summary reproduction are permitted laptop activities outside the registered measurement.
- **Scope.** CPU only; counts are primary. No change to moljax core.

## Registration notes

- E1–E5 were applied to the v2 text supplied in the conversation. The named source file was not present in the workspace.
- No factual-value corrections, further wording clarifications or additional Markdown escapes were made.
