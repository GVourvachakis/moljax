# Ghost rows at the Newton level: a replay of the 40 sampled attempts (protocol v2)

**Status.** Version 2, registered before any run. Version 1 was not registered: its audit found seven blocking points, and all are resolved here.
- A wording conflict found before the run goes verbatim into `PROTOCOL_ERRATA.md`.
- A conflict in an input, a computation, a gate or an output stops the work.

## 1. Question
Pavlov asked for this replay as the last number he needs before deciding on a ghost-row correction in core, which would come in a separate release (email, 25 Dec 2026). He also asked for one more arm, in which `MOLModel.rhs` returns zero on the ghost rows. He prefers that arm to a mask in the solver, if it gives the same result.

**What is already known.**
- **The linear solve** (`experiment/ghost-matched-interior`, protocol v1): on the 105 frozen systems, the ghost rows cost little when GMRES can converge, and much when the Krylov budget runs out.
- **Pavlov's trajectory measurement** (email, 20 Dec): at 64², the stored ghost values grow roughly linearly, about 4,566 per time unit. A mask on the residual's ghost rows lowered CN's solver-failure rejections from 6,240 to 4,621, against a noise band of 5,583 to 6,240 for the unchanged library.
- **Not measured alone:** the ghost rows' effect through the Newton test and the line search. This replay measures it.

**What core does** (moljax `c5f180e`; `newton_krylov.py` is unchanged since `fcdc38c`):
- **`MOLModel.rhs`** applies the boundary conditions to its input, which refills the ghost entries from the interior. It then returns the linear plus nonlinear parts over the padded arrays. The reaction is therefore evaluated at the refilled ghost entries.
- **The implicit residuals** (BE, CN, BDF2) are formed over the padded state.
  - A ghost row of the BE residual reads Y_G − y_G − h·F_G(Y), and CN and BDF2 are analogous.
  - F_G depends on the interior only, through the refill. So the ghost block of the Newton matrix is the identity (α₀ times it for BDF2), coupled to the interior through F_G.
  - The interior rows do not depend on the stored ghost values. This was gate G-S of the ghost-matched study.
- **Newton converges** when ‖R‖₂ < 1e-8 over the flattened padded residual. The line search compares the same norm.
- **Under Pavlov's arm,** F_G = 0. The ghost row becomes Y_G − y_G for BE and CN, and α₀Y_G − (1 + ω)y_G + ω²/(1 + ω)·y_G,prev for BDF2, with no coupling.

## 2. Attempts and host
- **The attempts** are the 40 sampled attempts of the PC-P0 attribution study, from the four 64² trajectories (CN and BDF2, rtol 1e-4 and 1e-6).
  - They are loaded by the existing loaders (`benchmarks/pc_p0_krylov_flags.py`, `benchmarks/pc_p1_levers.py`) from the saved attempt states: the start state, the previous state and step for BDF2, h and the stage.
  - Each attempt is replayed whole, as core's adaptive driver forms it: the method's primary solve, the auxiliary backward-Euler solve, and the error ratio from their difference.
- **The core.** The experiment branch carries benchmark code only.
  - G-L loads the recording code and core from `6cbc061`.
  - G-S, the arms N0–N3 and the two T = 2 runs import core from a separate, verified `c5f180e` tree, unchanged. The loaded core's file hashes are checked against that commit.
  - The arms live in benchmark code.
- **The host** is the laptop CPU (AMD Ryzen 7 5800H). No wall time is reported. The study includes trajectory runs, so it uses the timed-or-long-work admission tier: at least 6 GiB available, at most 256 MiB of swap, one process, a 1,536 MiB memory limit and no swap.
- **The package versions** are recorded and compared with the ghost-matched study's provenance.

## 3. Gates
- **G-L, loading.** At `6cbc061`, with the recorded A0 settings (`max_krylov_iters=50`, `restart=20`):
  - the Stage A digest and the saved input and replay identifiers must match;
  - N0 is run. For each of the 71 archived first-iteration systems (31 primary, 40 auxiliary), the right-hand side of the first correction is compared with the one rebuilt from the stored first iterate by the recording commit's residual. The archive stores iterates, not right-hand sides, so the comparator is a reconstruction;
  - the relative 2-norm distance must be at most 1e-12, with exact equality where the reference is zero.

  If any fails, STOP.
  - **Listed, not gated:** the nine primary solves with no first correction (three predictor-only records, and six with no frozen system), and the archived against the rerun Newton outcomes of all 80 solves.
- **G-S, structure,** at `c5f180e`. The generator is NumPy `default_rng(20261225)`, and the solves are ordered by (case, attempt, role).
  - **N0:** at each solve's Newton start, the ghost entries are perturbed by a Gaussian vector scaled to the 2-norm of the full start state. The interior residual must change by at most 1e-13 relative in the 2-norm, with exact equality where the reference norm is zero.
  - **N3:** at the Newton start, and at that start plus an interior Gaussian perturbation of 1% of its interior 2-norm, the ghost residual must equal the formula of §1. The 2-norm of the discrepancy must be at most 16·ε₆₄ times the sum of the 2-norms of the formula's ghost terms, with exact equality where that sum is zero.
  - The observed discrepancies are recorded.

  If any fails, STOP.

## 4. Arms, settings and reference
**The arms.** All use core's FFT diffusion preconditioner and core's Newton–Krylov loop, except where stated.

| Arm | Residual | Newton test and line search | Linear solve |
| --- | --- | --- | --- |
| N0 | core's, padded | core's: padded 2-norm < 1e-8 | core's |
| N1 | core's, padded | interior 2-norm < 1e-8 | core's |
| N2 | core's, with ghost entries set to zero before it is differentiated | interior 2-norm < 1e-8 | core's, on the masked Jacobian and right-hand side |
| N3 | with `rhs` returning zero on ghost rows (Pavlov's arm) | core's: padded 2-norm < 1e-8 | core's |

- **N1** isolates the Newton test and the line search. At a common Newton iterate, it uses N0's residual, Jacobian action and linear-solver settings. Its iterates may differ once the changed test or line search acts.
- **In N2,** the ghost rows of both the Jacobian and the right-hand side are zero. From the zero initial correction, the ghost entries of every correction stay zero. A mask of the right-hand side alone was measured at the linear level in the ghost-matched study (its arm S2) and is not repeated.
- **In N3,** the stored ghost entries of yₙ₋₁ are set to those of yₙ before the attempt, and the interior is unchanged.
  - An exactly solved run that used N3 throughout, with aligned ghost history, keeps its stored ghost values, up to rounding and solver tolerance. With aligned history, the ghost residual is zero at the Newton start, as in such a run.
  - By G-S, the interior equations do not change.

**The settings,** for every arm:
- **K0:** core's defaults, `max_krylov_iters=50` and `restart=20`. Core rounds the budget up to whole cycles, so K0 allows 60 Arnoldi iterations. This is the recorded setting;
- **K1:** `max_krylov_iters=50` and `restart=50`.

**The reference.** For each of the 80 solves there is one reference Y\*, shared by all arms and both settings:
- **the equations and the start:** N0's interior residual, from the interior of N0's Newton start;
- **the solver:** core's Newton loop with an interior target of 1e-12 and core's Newton-iteration and line-search limits. GMRES has restart and budget 1,000, relative tolerance 1e-12, and the FFT preconditioner restricted to the interior.

**When accuracy is assessed.** The target of 1e-12 lies below what float64 can reach at 64². An exploratory check on this problem stopped between about 3e-12 and 8e-11 once Newton had converged, growing with h. So the loop is expected to end at its iteration limit or its stagnation exit, and core's `converged` flag is not used for the reference.
- The interior residual reached is recorded.
- Accuracy is "not assessed" for a solve whose value is not finite or not below 1e-9. That is ten times tighter than core's test. Relative to the smallest WRMS weight, atol, a residual of 1e-9 is at most 1.1e-5 in the WRMS norm at rtol 1e-4, and 1.1e-3 at rtol 1e-6.

## 5. Measurements
**Per attempt, arm and setting:**
- **for each solve (primary and auxiliary):**
  - converged;
  - Newton iterations;
  - Arnoldi iterations;
  - JVPs, which also count the initial product and the true-residual product of every GMRES cycle;
  - line-search candidates evaluated;
  - the stagnation exit;
  - the final padded and interior residual norms;
  - the largest stored ghost value of the returned state;
  - the interior error against Y\*, in the integrator's WRMS norm with the attempt's atol and rtol;
- **for the attempt:**
  - accepted or rejected, as core's driver decides (both solves converged with finite states, and an error ratio ≤ 1);
  - the error ratio;
  - the total JVPs.

**Summaries,** per group (method × rtol × recorded outcome) and over all 40:
- the number of accepted attempts per arm and setting;
- the paired differences against N0 in JVPs per attempt, and in Newton and Arnoldi iterations per solve (median and range);
- every attempt whose outcome differs from N0's, listed;
- the interior WRMS error of the returned states (median and maximum).

**The ghost-growth check (descriptive).** Two short runs of the PC-C1 Stage 0 B setup (64², seed 42, CN, rtol 1e-4, K0) to T = 2: core, and core with Pavlov's `rhs` wrapper. Reported:
- the largest stored ghost value over both fields, observed on the padded accepted state at the first accepted endpoint at or beyond t = 0.5 and 1, with its actual time, and at the clipped endpoint T = 2. No step is clipped to reach 0.5 or 1, and both runs use the same observation path. A target that is not reached is recorded as unavailable, with the run's status;
- attempts, acceptances and solver-failure rejections;
- the aligned interior distance between the two runs at T = 2.

No threshold or recommendation is registered. The decision on a core correction is Pavlov's.

## 6. Outputs
On a branch `experiment/ghost-newton-replay`, cut from the head of `experiment/ghost-matched-interior`:
- `benchmarks/results/ghost_newton/ghost_newton.json`;
- `benchmarks/results/ghost_newton/GHOST_NEWTON.md`, tables only, generated from the JSON;
- the provenance: the commit, the script SHA-256, this protocol's SHA-256, the package versions and the CPU model.

No host names, user names or absolute paths are recorded.

## 7. Order
1. Register this protocol byte for byte.
2. Write the script, with a smoke test on a small synthetic padded system. It checks G-S, each arm's residual and norm, and the N3 ghost formula. Fork CI runs by `workflow_dispatch`.
3. The laptop run: admission, then G-L and G-S, then the arms, then the ghost-growth check.
4. The results commit, then the report.
