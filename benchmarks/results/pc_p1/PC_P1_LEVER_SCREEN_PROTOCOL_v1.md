# PC-P1 lever screen: protocol v1 (amended 19 Dec 2026, before any lever measurement)

**Purpose.** On the frozen Newton systems of PC-P0 step B, test the levers the diagnostics point to. The baseline is core's FFT diffusion preconditioner with restarted GMRES. The levers are:
- a reaction-aware preconditioner, which targets σ;
- deflated restarting, which targets the near-origin Ritz cluster.

The predictions and the decision thresholds below were fixed in v0 before any lever was run. v1 changes only the gates and how the budget is counted (see "Amendment").

**Evidence this rests on** (`benchmarks/results/pc_p0/attribution/attribution.json`):
- **The stiffness number.** On 105 systems, everything scales with σ = θ·h·max_p ‖r′_p‖₂, the reaction Jacobian the preconditioner leaves out:
  - ‖C‖/σ has a median of 0.9988;
  - max_p ‖r′_p‖/γ has a median of 27.7.
- **The interior field of values.** W(B) is a fixed shape scaled by σ. On the 51 first-Newton systems with σ > 300, max|boundary| of W(B) divided by σ is 0.151–0.157.
- **Iterations.** Unrestarted GMRES iterations grow by about 9.8 per e-fold of σ (pooled least squares, σ > 100, n = 90). On the failing systems (R_S), 61 of 71 need more than 50 iterations even without restarts, and 43 of 71 need more than 60, which is core's allowance at restart 20.
- **Ghost rows.** They do not change the unrestarted counts: the median of A − B is 0.
- **A near-origin cluster.** For σ > 300, 79 of 82 systems have exactly 10 Ritz values of B with negative real part.

## Amendment (v0 → v1)
Made after v0's gates stopped the run and before any lever arm ran. No PR1, PR2 or deflated (k > 0) solve has been measured. P-C1 to P-C3 and the thresholds of the decision rule are unchanged.

1. **G-DR0's history test (Claude's specification error).**
   - **What happened.** v0 required the DR(k = 0) residual history to agree with core S20's to 1e-10 relative. On the first gate system (CN, rtol 1e-4, attempt 9287, primary, Newton iteration 1) it agreed to 2.95e-10.
   - **What did match.** Iterations (60), products (64), cycles (3) and both flags were identical. Measured in units of ‖b‖, the history differences were at most 3.6ε in iterations 1–17, rose to 283ε by the end of cycle 1 (both runs started from the identical vector b), and peaked at 1,160ε in cycle 2.
   - **Why the test was wrong.** Two floating-point implementations of the same algorithm can agree on a decreasing residual history only in absolute terms, on the scale ε(‖b‖ + ‖A‖·‖x‖), not to a fixed relative tolerance. This system has ‖A‖ ≥ ‖C‖ = 1,013. v0's unit test passed at 1e-10 only because its matrices had ‖A‖ ≈ 2.
   - **The fix.** v1 tests the history on that absolute scale and keeps exact equality of every decision field. v0's stopping record passes v1's history test for any Â and X, because its largest difference (1,160ε) is below 10⁴ε.
2. **Budget accounting.**
   - **The problem.** v0 defined S20 by core's budget, but core runs ceil(50/20) = 3 cycles, so up to 60 Arnoldi products (core's own docstring). v0 gave DR 50 products including its true-residual checks, so DR had at most 46 Arnoldi products. The arms were not on one footing.
   - **The fix.** In v1, "within budget" means converged after at most 50 Arnoldi (Krylov) products, for every solver. True-residual products are recorded but not charged, because core does not charge them.
   - **S20's own run.** S20 is still run to core's own end, 60 products. Its converged flag at that point is reported as a descriptive item.
3. **The harm criterion.** "Converges" is read as "within budget" on both sides.
4. **First-Newton systems.** "Newton-iteration-1" includes the three BDF2 predictor systems. That is how v0's registered counts of 59 (σ > 100) and 51 (σ > 300) were formed.
5. **New gate G-DRc.** DR's least-squares residual estimate must match its true residual at every cycle end. This checks the deflated restart on the real systems, which k = 0 cannot exercise.

## Systems
- **Which.** All 105 systems in step B's `/systems`. Rebuild each as step B did, with step B's operator-identity gate.
- **Strata:**
  - cohort: R_S has 71 systems, R_A has 34;
  - role: primary or auxiliary;
  - first Newton system (iteration 1, or the BDF2 predictor system) or later;
  - σ, recorded from step B.

## Preconditioners
All are left preconditioners. They act on the interior. On the ghost rows each acts as core's wrapper does: identity, times s.
- **P0:** M = s·P_D⁻¹, core's FFT diffusion preconditioner at core's dt.
- **PR1:** M = s·P_R⁻¹·P_D⁻¹.
- **PR2:** M = s·P_D⁻¹·P_R⁻¹.

**Definitions:**
- P_D is core's preconditioner operator at dt = θh, unchanged.
- P_R = blockdiag over interior points p of (I − θh·r′(x_p)):
  - x is the system's Newton iterate;
  - r′ is the Schnakenberg reaction Jacobian already tested in step B;
  - each 2×2 block is inverted exactly.
- s = 1/α₀ for BDF2 primary systems, and 1 otherwise.
- θ is 1/2 for the CN primary, 1/α₀ for the BDF2 primary, and 1 for the BE auxiliary.

## Solvers
Every solver uses the left-preconditioned relative residual. The tolerance is `krylov_tol` = 1e-6 relative to ‖M b‖, and every solve starts at x₀ = 0.

**The budget:** at most 50 Arnoldi products for every solver. True-residual products are recorded and not charged.
- **S20:** restart 20, using core's counted `_gmres_solve` with `max_krylov_iters` = 50. Core runs up to 3 cycles (60 Arnoldi products). "Within budget" means converged with at most 50 iterations.
- **S50:** restart 50 with a budget of 50.
- **SU:** unrestarted, with a cap of 400.
- **DR:** GMRES-DR(m = 20, k = 10) with a budget of 50 Arnoldi products, harmonic Ritz vectors and CGS2 (Morgan 2002). A true-residual check runs at every cycle end.
  - **The k = 0 form.** It is run with core's cycle rule (3 cycles of 20) and must reproduce S20 (G-DR0).

**Combinations:**
- S20, S50 and SU run with each of P0, PR1 and PR2, on A and on B. On B, the right-hand side is the interior part.
- DR runs with each of P0, PR1 and PR2, on A only.

**Diagnostics:**
- Ritz values of B_M: 100 CGS2 Arnoldi steps from step B's seed, on all systems.
- W(B_M) for PR1 and PR2: `numerical_range` with 32 angles, 2 restarts and 80 iterations, using step B's verdict rules, on the 59 first-Newton systems with σ > 100.

## Gates
**G-identity:** as in step B.

**G-base:** under P0, the SU iterations on A and on B equal step B's `headroom_A` and `headroom_B` iterations on all 105 systems. Any mismatch: STOP.

**G-DR0** (amended).
- **Systems.** DR with k = 0 runs under core's cycle rule on the first five systems of each core S20 outcome, converged or not after core's run, in step B's system order.
- **(a) Exact equality** with core S20, on each system:
  - Krylov iterations;
  - Arnoldi products;
  - true-residual products;
  - cycles;
  - the converged flag;
  - the budget-exhausted flag.
- **The rounding-tie exception.** An iteration count may differ by one if the core estimate at the threshold crossing is within 1e-8 relative of the threshold. The system is then recorded as a tie and replaced by the next system with the same outcome.
- **(b) History agreement.** Both histories are normalized by ‖b‖, and they must agree within

  max_k |h_core,k − h_DR0,k| ≤ 10⁴·ε·(1 + Â·X).
  - ε = 2.22e-16, NumPy's `finfo(float).eps`.
  - Â = max_j ‖A v_j‖ over DR0's Arnoldi vectors, that is, the norm of each new vector before orthogonalization.
  - X = the largest ‖x‖/‖b‖ at the cycle ends.
- **What is recorded per system:** the ratio max_k |Δh_k| / (ε(1 + Â·X)), and v0's relative metric.
- **The basis** [informal]. Two backward-stable implementations differ by perturbations of order ε‖A‖ in the Hessenberg entries, and of order ε(‖b‖ + ‖A‖‖x‖) in each restart residual. To first order, a least-squares residual estimate moves by ‖δH‖·‖y‖.
- **The factor 10⁴ is Claude's pick.**
  - Propagation across restarts has no clean bound.
  - The one real record has a largest difference of 1,160ε.
  - On synthetic ghost-structured operators with an injected per-product error of 1–4ε, the ratio stayed at or below 0.06.
  - A restart bug of 1e-5 relative exceeds the tolerance by a factor of 5,800 or more on those operators.
- **Any failure: STOP.**

**G-DRc** (new).
- **The test.** For every DR solve, at every cycle end:

  | ‖b − A x‖ − |g_last| | / ‖b‖ ≤ 1000·ε·(1 + Â·X).
  - |g_last| is the solver's least-squares estimate at the cycle's last iteration.
  - Â and X are as in G-DR0, taken over that solve.
- **The basis** [informal]. In exact arithmetic the deflated restart keeps an Arnoldi-like relation A·W_k = W_{k+1}·H̄ (Morgan 2002), so the estimate equals the true residual. A broken restart shows as a gap.
- **What is recorded:** the largest ratio per solve.
- **The factor 1000.** Here a solver is compared with itself at the same iterate. On benign non-normal fixtures the ratio was at most 0.31, and a restart projection scaled by 1.01 gave about 10¹⁰.
- **The restart construction.** It orthogonalizes the explicitly computed true residual against the kept harmonic Ritz vectors, then projects A·Y onto that basis. Morgan builds the basis from the least-squares residual in the small space instead. The two are equal in exact arithmetic, and agreed to the iteration on benign fixtures. They part only when ε‖A‖‖x‖ is not small compared with ‖r‖, which is the case G-DRc detects.
- **On a failure.** If any DR solve fails, the DR levers are *not assessed*: they are neither recommended nor counted as negative. Everything else stands.

## Predictions (Claude, registered in v0 before any lever ran; unchanged)
**P-C1 (σ-scaling removed).** For at least one of PR1 and PR2, the least-squares slope of SU iterations on A against ln σ is ≤ 4 per e-fold, over the systems with σ > 100. The baseline slope on the same systems is about 9.8.

**P-C2 (σ-scaling of the geometry removed).** For the same preconditioner, the median of max|boundary W(B_M)|/σ is ≤ 0.02, over the first-Newton systems with σ > 300. The baseline median is 0.15.

**P-C3 (the cluster persists).** Under PR1 and PR2, at least 70 of the 82 systems with σ > 300 still have at least one Ritz value of B_M with negative real part.
- **The basis** [informal]: on modes whose Jacobian block has negative determinant, P_D and P_R have positive determinants.
- **Why it is registered:** if P-C3 holds, the remaining iterations point to deflation, not to a better preconditioner.

## Decision rule (thresholds as registered in v0; counting per the amendment)
A lever L is recommended for a trajectory study (PC-P2, hosted, in the WP3 form) when all three conditions hold on A:
1. **It rescues the failing systems.** At least 64 of the 71 R_S systems (90%) converge within budget:
   - under S20, for the preconditioners;
   - under DR with P0, for deflation;
   - under DR with PR1 or PR2, for the combination.
2. **It does no harm.** No R_A system that is within budget under P0·S20 fails to be within budget under L.
3. **It does not slow the accepted systems.** The median SU iterations on R_A under L are at most the P0 median + 2. This condition applies only to preconditioner levers.

DR levers are assessed only if G-DRc holds on every DR solve.

If no lever meets the rule, the outcome is a registered negative result: in these forms, neither reaction-aware preconditioning nor GMRES-DR(20, 10) removes the budget failures. Restart = budget (#23) then remains the recommended setting.

## Descriptive, not gated
- **Restarted counts with and without ghost rows:** S20 and S50 on A against B, under P0. These link the result to PC-M3 stages C and D, where ghost decoupling helped at 64² only.
- **S20 at core's own allowance.** How many systems converge within core's 60 Arnoldi products, per preconditioner and cohort.
- **The P0 Ritz values against step B's arrays:** equal, or the largest difference.
- **DR's retained counts per cycle.**
- **Apply cost:** the laptop median milliseconds of one application of P0, PR1 and PR2, over 50 applications after warm-up. Laptop timing is not evidence.
- **The step-size population.** For every attempt of the four PC-M2 trajectories, from the frozen streams (no solves):
  - the S-rejection rate in 10 log-spaced h bins;
  - the AUC of h for S-rejected against all other attempts.

## Outputs
`benchmarks/results/pc_p1/` holds:
- `levers.json`: provenance with the correct script SHA-256 and this protocol's SHA-256, the gates, the per-system records and the costs;
- `levers_solves.csv.gz`: one row per (system, preconditioner, solver, operator);
- `levers_ritz.npz`;
- `population_h.json`;
- `v0_gate_stop/dr0-000.json`: v0's stopping record, verbatim.

v0 (`PC_P1_LEVER_SCREEN_PROTOCOL.md`, SHA-256 `8253fc2550b9614dac8ff88ce56bafb58f43cac5f363a89da4583c7001766ef1`) stays committed, unchanged.

## References (identity verified through OpenAlex; none read in full)
- Morgan, "GMRES with deflated restarting", SIAM J. Sci. Comput. 24 (2002), [doi:10.1137/S1064827599364659](https://doi.org/10.1137/S1064827599364659).
- Parks, de Sturler, Mackey, Johnson and Maiti, "Recycling Krylov subspaces for sequences of linear systems", SIAM J. Sci. Comput. 28 (2006), [doi:10.1137/040607277](https://doi.org/10.1137/040607277).
- Knoll and Keyes, "Jacobian-free Newton–Krylov methods: a survey of approaches and applications", J. Comput. Phys. 193 (2004), [doi:10.1016/j.jcp.2003.08.010](https://doi.org/10.1016/j.jcp.2003.08.010).
- Mousseau, Knoll and Rider, "Physics-based preconditioning and the Newton–Krylov method for non-equilibrium radiation diffusion", J. Comput. Phys. 160 (2000), [doi:10.1006/jcph.2000.6488](https://doi.org/10.1006/jcph.2000.6488).
- Campbell, Ipsen, Kelley and Meyer, "GMRES and the minimal polynomial", BIT 36 (1996), [doi:10.1007/BF01733786](https://doi.org/10.1007/BF01733786).
- Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM (2002), [doi:10.1137/1.9780898718027](https://doi.org/10.1137/1.9780898718027): the backward-error scale used in G-DR0 and G-DRc.
