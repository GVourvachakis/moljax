# PC-M5 protocol, draft v0.1: a mean-field preconditioner in the adaptive driver

**Status.** Draft for a pre-registration audit. Nothing here is registered, and no registered run exists.

## 1. Question
In moljax's adaptive CN and BDF2 driver, does a mean-field preconditioner remove the solver failures on stiff Schnakenberg, and cut the total work, at unchanged accuracy and without a loss on the controls?

**Why PC-M1 does not answer this.** PC-M1 closed as a registered negative, and that result stands. It measured iterations per solve, unrestarted, with a cap of 400, against a ratio of 0.6 at forced steps. The driver's cost depends on something else: whether a solve fits a budget of 50–60 iterations. A solve that misses the budget costs the whole attempt and halves the step. PC-M1 did not measure the driver.

**What is already known (exploratory, seen before this draft).** Core's own driver at `fcdc38c`, seed 42, T = 100, with only the preconditioner object replaced; the reaction block was a constant 2×2 matrix, the spatial mean of the reaction Jacobian on the settled pattern. K0 is restart 20, K1 is restart 50. The FFT counts are the recorded Stage 0 streams; at 64² K0 they are ranges over three realizations.

| Cell | FFT K0: attempts / JVPs | FFT K1: attempts / JVPs | Mean-field K1: attempts / JVPs | Mean-field K1: solver failures |
| --- | --- | --- | --- | --- |
| 64² CN 1e-4 | 10,823–11,697 / 3.99–4.39 M | 2,613 / 1,205,197 | 681 / 43,471 | 0 |
| 64² BDF2 1e-4 | 15,409–16,088 / 3.86–4.18 M | 2,193 / 546,908 | 687 / 37,620 | 0 |
| 64² CN 1e-6 | 15,887–16,934 / 4.28–4.37 M | 7,745 / 1,314,116 | 5,930 / 109,286 | 0 |
| 64² BDF2 1e-6 | 20,767–20,856 / 4.07–4.12 M | 7,709 / 726,437 | 5,939 / 111,980 | 0 |

- **With K0,** the mean-field runs had 197 (CN 1e-4), 1 (BDF2 1e-4), 521 (CN 1e-6) and 1 (BDF2 1e-6) solver failures. The CN 1e-6 failures lie mostly at h = 1, the `dt_max`.
- **At 128², BDF2 1e-4, K0,** there were 428 failures, all of one kind: at h near 1, Newton reached a residual of about 1.1e-8 and could not pass the absolute tolerance 1e-8. That is the rounding floor of the residual, which grows with h and with the grid. With `newton_tol` = 1e-7 and K1, the same cell took 662 attempts and 34,802 JVPs with 1 failure, and CN 1e-4 took 653 attempts and 42,286 JVPs with 1 failure. FFT K1 at the default tolerance took 346,124 and 648,086 JVPs.
- **The block matters.** The constant block came from the settled pattern, so these runs used knowledge of the later state. The state-dependent form of §2 was tried only in an interior-only harness, to t = 5 at rtol 1e-4: no solver failures, and 25,759 (CN) and 24,063 (BDF2) Krylov iterations against 268,282 and 213,418. A constant block from the homogeneous steady state did badly: BDF2 1e-4 had used 1,000 attempts by t = 9.9 when it was stopped. The Jacobian at the mean of the settled state took 687 attempts and 42,895 JVPs.
- **Accuracy.** In the same harness, the FFT and mean-field runs of CN and BDF2 at rtol 1e-4 gave errors within 1% of each other against a fine ETDRK4 solution, at t = 0.25, 0.5, 1, 2 and 5.

## 2. Arms
All use core's controller, error estimate, Newton loop and GMRES. Only the preconditioner and the listed settings change.

| Arm | Preconditioner | NK setting |
| --- | --- | --- |
| F1 | core's FFT diffusion inverse | K1, the documented setting for this model |
| M0 | mean-field | K0, core's default |
| M1 | mean-field | K1 |
| P1 | mean-field, with the Jacobian at the mean state | K1 |

- **Mean-field.** For each Fourier mode k, the 2×2 inverse of I − c·(λ_k·D + J̄), with c the solve's implicit step. J̄ is the spatial mean of the pointwise reaction Jacobian at yₙ, computed once per attempt and used for both solves.
- **P1** replaces J̄ by the reaction Jacobian at the spatial mean of yₙ. This is the form already in `benchmarks/rd_steppers.py` for the fixed-step CN benchmark.
- **The guard** of PC-M1 A1.2 applies: a mode whose block has σ_min < 1e-10·max(1, ‖block‖₂) uses the diffusion block. Fallbacks are counted.
- **Ghost entries** of the residual pass through unchanged, as in core's FFT preconditioner.
- **Core's `PrecondContext` has no state,** so the arms build the block in benchmark code, in the instrumented driver. Nothing under `moljax/` changes.
- **F0** (FFT, K0) is not rerun. Its recorded streams are quoted.

## 3. Cells
- **Confirmatory, 64²:** Schnakenberg, seeds 43 and 44, CN and BDF2, rtol 1e-4 and 1e-6, `newton_tol` 1e-8. Arms F1, M0, M1, P1.
- **Confirmatory, 128²:** seed 43, CN and BDF2, rtol 1e-4 and 1e-6. Arms F1 and M1, each at `newton_tol` 1e-8 and 1e-7.
- **Accuracy at 128²:** seed 42, whose reference exists. Arms F1 and M1 at `newton_tol` 1e-7. Part of this cell has been seen (§1), and it is labelled so.
- **Controls, 64²:** Gray–Scott, Brusselator Hopf and Turing, as defined for Stage 1 (S1-A1 §4), seed 42, CN and BDF2, both tolerances. Arms FFT K0, M0.
- Seed 42 at 64² is not rerun for a verdict.

## 4. Measurements
- **Per attempt:** the Stage 0 record, unchanged (cause, JVPs, Newton and Krylov counts, budget exhaustion, final residual norms), plus the guard's fallbacks.
- **Per solver failure:** one label, from its worst unconverged solve (the larger final residual).
  - "Floor": the final residual is at most 10 times `newton_tol`.
  - "Budget": it is larger, and at least one correction exhausted its Krylov budget.
  - "Other": the rest.
- **Accuracy:** the transient error of v0.4 §5, at its registered times, against the seed's reference.
- **Time:** wall time per run on the same runner job for the arms of a cell, in a randomized order, and the median apply time of each preconditioner over 50 synchronized calls after warm-up.

## 5. Verdicts
Each is decided over its confirmatory cells. A run that does not reach T = 100 fails its cell.

1. **Failures.** In every cell of verdict 2, "budget" failures are at most 1% of M1's attempts.
2. **Work.** JVPs(M1) ≤ 0.5·JVPs(F1) in every cell: at `newton_tol` 1e-8 on 64², and at 1e-7 for both arms on 128². The 128² runs at 1e-8 are descriptive, because that tolerance is known to lie at the rounding floor there (§1).
3. **Accuracy.** M1's error is at most 1.1 times F1's at every registered time, in every 64² confirmatory cell and in the 128² seed-42 cells.
4. **Controls.** M0's JVPs are at most 1.05 times FFT K0's, and its time at most 1.15 times, in every control cell.

**Decision.**
- 1–4 hold: a design note to the maintainer proposes a state-aware mean-field option.
- 1–3 hold and 4 fails: the note proposes a per-model option.
- Otherwise: a negative result, reported as such.
- P1 against M1, and M0 against M1, are descriptive.

**Not claimed.** Nothing about systems whose reaction Jacobian varies strongly at the resolved scales with weak diffusion. PC-M1 found no benefit on Hopf at forced h·ρ(J̄) ≥ 1.

## 6. Cost
The FFT K1 runs set the cost. Price every cell from Stage 0's seconds per JVP and the runs above, before launch. The ceiling is 12 runner-hours on free hosted runners. If the price exceeds it, drop the 128² rtol 1e-6 cells, then P1.

## 7. Order
Audit, registration, implementation with tests, a plan with prices, then a HOLD for launch approval. The study runs beside the Stage 1 pilot and does not change it.
