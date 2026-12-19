# PC-P1 lever screen: protocol v0 (registered 19 Dec 2026)

**Purpose.** On the frozen Newton systems of PC-P0 step B, test the levers the diagnostics point to. The baseline is core's FFT diffusion preconditioner with restarted GMRES. The levers are:
- a reaction-aware preconditioner, which targets σ;
- deflated restarting, which targets the near-origin Ritz cluster.

The predictions and the decision rule below are fixed before any lever is run.

**Evidence this rests on** (`benchmarks/results/pc_p0/attribution/attribution.json`):
- **The stiffness number.** On 105 systems, everything scales with σ = θ·h·max_p ‖r′_p‖₂, the reaction Jacobian the preconditioner leaves out:
  - ‖C‖/σ has a median of 0.9988;
  - max_p ‖r′_p‖/γ has a median of 27.7.
- **The interior field of values.** W(B) is a fixed shape scaled by σ. On the 51 Newton-iteration-1 systems with σ > 300, max|boundary| of W(B) divided by σ is 0.151–0.157.
- **Iterations.** Unrestarted GMRES iterations grow by about 9.8 per e-fold of σ (pooled least squares, σ > 100, n = 90). On the failing systems (R_S), 61 of 71 need more than 50 iterations even without restarts.
- **Ghost rows.** They do not change the unrestarted counts: the median of A − B is 0.
- **A near-origin cluster.** For σ > 300, 79 of 82 systems have exactly 10 Ritz values of B with negative real part.

## Systems
- **Which.** All 105 systems in step B's `/systems`. Rebuild each as step B did, with step B's operator-identity gate.
- **Strata:**
  - cohort: R_S has 71 systems, R_A has 34;
  - role: primary or auxiliary;
  - Newton iteration: 1 or later;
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
- **S20:** restart 20 with a budget of 50, using core's counted `_gmres_solve` (the default).
- **S50:** restart 50 with a budget of 50.
- **SU:** unrestarted, with a cap of 400.
- **DR:** GMRES-DR(m = 20, k = 10) with a budget of 50 products (Morgan 2002, harmonic Ritz vectors, CGS2). With k = 0 it must reduce to S20.

**Combinations:**
- S20, S50 and SU run with each of P0, PR1 and PR2, on A and on B. On B, the right-hand side is the interior part.
- DR runs with each of P0, PR1 and PR2, on A only.

**Diagnostics:**
- Ritz values of B_M: 100 CGS2 Arnoldi steps from step B's seed, on all systems.
- W(B_M) for PR1 and PR2: `numerical_range` with 32 angles, 2 restarts and 80 iterations, using step B's verdict rules, on the 59 Newton-iteration-1 systems with σ > 100.

## Gates
- **G-identity:** as in step B.
- **G-base:** under P0, the SU iterations on A and on B equal step B's `headroom_A` and `headroom_B` iterations on all 105 systems. Any mismatch: STOP.
- **G-DR0:** DR with k = 0 reproduces S20's converged flag and iteration count on at least 10 systems that include both outcomes. Its residual history agrees to 1e-10 relative.

## Predictions (Claude, registered before the run)
**P-C1 (σ-scaling removed).** For at least one of PR1 and PR2, the least-squares slope of SU iterations on A against ln σ is ≤ 4 per e-fold, over the systems with σ > 100. The baseline slope on the same systems is about 9.8.

**P-C2 (σ-scaling of the geometry removed).** For the same preconditioner, the median of max|boundary W(B_M)|/σ is ≤ 0.02, over the Newton-iteration-1 systems with σ > 300. The baseline median is 0.15.

**P-C3 (the cluster persists).** Under PR1 and PR2, at least 70 of the 82 systems with σ > 300 still have at least one Ritz value of B_M with negative real part.
- **The basis** [informal]: on modes whose Jacobian block has negative determinant, P_D and P_R have positive determinants.
- **Why it is registered:** if P-C3 holds, the remaining iterations point to deflation, not to a better preconditioner.

## Decision rule (registered)
A lever L is recommended for a trajectory study (PC-P2, hosted, in the WP3 form) when all three conditions hold on A:
1. **It rescues the failing systems.** At least 64 of the 71 R_S systems (90%) converge within budget 50:
   - under S20, for the preconditioners;
   - under DR with P0, for deflation;
   - under DR with PR1 or PR2, for the combination.
2. **It does no harm.** No R_A system that converges under P0·S20 fails under L.
3. **It does not slow the accepted systems.** The median SU iterations on R_A under L are at most the P0 median + 2. This condition applies only to preconditioner levers.

If no lever meets the rule, the outcome is a registered negative result: in these forms, neither reaction-aware preconditioning nor GMRES-DR(20, 10) removes the budget failures. Restart = budget (#23) then remains the recommended setting.

## Descriptive, not gated
- **Restarted counts with and without ghost rows:** S20 and S50 on A against B, under P0. These link the result to PC-M3 stages C and D, where ghost decoupling helped at 64² only.
- **Apply cost:** the laptop median milliseconds of one application of P0, PR1 and PR2, over 50 applications after warm-up. Laptop timing is not evidence.
- **The step-size population.** For every attempt of the four PC-M2 trajectories, from the frozen streams (no solves):
  - the S-rejection rate in 10 log-spaced h bins;
  - the AUC of h for S-rejected against all other attempts.

## Outputs
`benchmarks/results/pc_p1/` holds:
- `levers.json`: provenance with the correct script SHA-256, gates, per-system records and costs;
- `levers_solves.csv.gz`: one row per (system, preconditioner, solver, operator);
- `levers_ritz.npz`;
- `population_h.json`.

## References (identity verified through OpenAlex; none read in full)
- Morgan, "GMRES with deflated restarting", SIAM J. Sci. Comput. 24 (2002), [doi:10.1137/S1064827599364659](https://doi.org/10.1137/S1064827599364659).
- Parks, de Sturler, Mackey, Johnson and Maiti, "Recycling Krylov subspaces for sequences of linear systems", SIAM J. Sci. Comput. 28 (2006), [doi:10.1137/040607277](https://doi.org/10.1137/040607277).
- Knoll and Keyes, "Jacobian-free Newton–Krylov methods: a survey of approaches and applications", J. Comput. Phys. 193 (2004), [doi:10.1016/j.jcp.2003.08.010](https://doi.org/10.1016/j.jcp.2003.08.010).
- Mousseau, Knoll and Rider, "Physics-based preconditioning and the Newton–Krylov method for non-equilibrium radiation diffusion", J. Comput. Phys. 160 (2000), [doi:10.1006/jcph.2000.6488](https://doi.org/10.1006/jcph.2000.6488).
- Campbell, Ipsen, Kelley and Meyer, "GMRES and the minimal polynomial", BIT 36 (1996), [doi:10.1007/BF01733786](https://doi.org/10.1007/BF01733786).
