# PC-N1: Newton and Krylov tolerances that follow the step tolerance

**Status.** A protocol to be registered before any of its runs. PC-E1's, PC-M5's and PC-M6's outcomes stand.

## 1. Question
Core solves every implicit step to `newton_tol` = 1e-8 in an unweighted 2-norm, with `krylov_tol` = 1e-6 for every correction. Neither number knows the step tolerance. If both follow it, do CN and BDF2 need less work for the same error, without new failures?

## 2. The change
F is the residual of the implicit step, Y the current Newton iterate, and ‖·‖_w core's `scaled_error_norm` with the controller's `atol` and `rtol` and with Y as the scale.

1. **Newton stops** when ‖F(Y)‖_w ≤ κ. The same test decides whether the start is accepted without a correction.
2. **GMRES solves correction k** to the relative tolerance η_k = 0.1·κ/‖F_k‖_w, clipped to [1e-6, 0.1]. As in core, it applies to the left-preconditioned residual.

Everything else is core's: the start, the line search, the limits of 10 corrections and 50 iterations, and the controller. The test uses the residual that the line search has already evaluated, so it costs no evaluation.

**Why this norm.** It is the norm in which the step is accepted or rejected, and it does not depend on the grid size.

**Why κ = 1e-3.** CN does not damp stiff errors. What Newton leaves in one step enters the estimate E of the next ones. With κ = 1e-2 that was large enough to hold the step back (§7).

## 3. Arms and cells
All arms use estimate E in control, unfiltered. The filtered value is logged.

| Arm | Newton test | GMRES tolerance | Newton start |
| --- | --- | --- | --- |
| P | core: 2-norm < 1e-8 | core: 1e-6 | core's |
| **N** | ‖F‖_w ≤ κ = 1e-3 | rule 2 | core's |
| N2 | ‖F‖_w ≤ κ = 1e-2 | rule 2 | core's |
| W | ‖F‖_w ≤ κ = 1e-3 | Eisenstat–Walker, below | core's |
| Y, CN only | ‖F‖_w ≤ κ = 1e-3 | rule 2 | yₙ in the place of the explicit Euler step. E still uses the Euler step |

- **W's tolerance.** η_0 = 0.1. For k ≥ 1, η_k = 0.9(‖F_k‖₂/‖F_{k−1}‖₂)², raised to 0.9η_{k−1}² if that exceeds 0.1, and capped at 0.1. Then it is raised to 0.5κ/‖F_k‖_w if it is smaller, and clipped to [1e-6, 0.1].
- **N is the candidate.** N2 shows the sensitivity to κ, W whether the published forcing term does better than rule 2, and Y the role of CN's start. None of the three has a verdict.

| Part | Problem and horizon | Preconditioner, restart | Arms and rtol |
| --- | --- | --- | --- |
| A | Schnakenberg 64², seeds 49 and 50, T = 2 | mean-field, 50 | P, N2, W: 1e-4, 1e-5, 1e-6. N: these, 3e-4, 3e-5, 3e-6 and 3e-7 |
| B | Gray–Scott, Hopf and Turing 64², PC-E1's cells and horizons | FFT, 20 | P, N2, W, Y: 1e-4, 1e-5, 1e-6. N: these, 3e-4 and 3e-7 |
| C | Schnakenberg 64², seeds 49 and 50, T = 100 | mean-field, 50 | P, N, N2, W: 1e-4 and 1e-6 |
| C20 | as C | mean-field, 20 | P, N, Y: 1e-4 and 1e-6 |
| D | Schnakenberg 128², seed 49, T = 40 | mean-field, 50 | P, N: 1e-4 and 1e-6 |

- CN and BDF2 in every cell. `atol` = 0.01·`rtol`. One realization per run.
- Restart 50 stands for the growing basis: in PC-M6 both had the same counts in every run.
- Seeds 49 and 50 have not been used in any run.

## 4. Error and reference
PC-E1's §3 and §4 with its errata: 20 targets, the aligned relative ∞-norm error, the geometric mean ε, the ETDRK4 reference with its check, and the validity rule. They apply to parts A and B.

## 5. Work
JVPs from t = 0 to T, as in PC-E1. The number of function evaluations (NFE), JVPs plus residual evaluations, is reported for every case. It is not judged, because it counts a residual evaluation like a JVP, which also carries a preconditioner application and the orthogonalization.

## 6. Verdict
**The work ratio** ρ is PC-E1's §6, with N in the place of E and P in the place of the present estimate, at rtol 1e-4, 1e-5 and 1e-6.

N holds if all four hold:
1. **Part A.** ρ ≤ 0.90 in every assessed case at 1e-4 and 1e-5, and ρ ≤ 1 in every assessed case at 1e-6. At least 10 of the 12 cases are assessed.
2. **Part B.** ρ ≤ 1.05 in every assessed case. Per control and method, at least one case is assessed.
3. **Part C.** Every N run reaches T with no failure labelled Budget. Its JVPs are at most 0.90 times P's at 1e-4, and at most P's at 1e-6.
4. **Part D.** Every N run reaches T with no failure labelled Budget or Floor.

**Outcomes.**
- **All hold:** the two rules go to the maintainer as an option, with core's behaviour as the default.
- **One fails on assessed cases:** a negative result for this rule. The report names the condition.
- **Condition 1 or 2 has too few assessed cases:** not assessed.

**Labels.** PC-M5's `failure_label`. For N, N2, W and Y it reads ‖F‖_w and κ in the place of the 2-norm and `newton_tol`: a failed solve is Floor if ‖F‖_w ≤ 10κ, otherwise Budget if a correction used up its Krylov budget, otherwise Other.

**Reported without a verdict:**
- at equal tolerance, for N, N2, W and Y: the ratios to P of ε, JVPs, NFE and attempts. The first tells a user what changes if the tolerance is kept;
- ρ with NFE as the work;
- in C20, the failures and JVPs of P, N and Y;
- **the margin of the unfiltered estimate:** per CN run of parts C and D, the largest raw and filtered E and the smallest step after t = 20. The step is held back when raw E stays near 0.74;
- Newton corrections per step and GMRES iterations per correction;
- in part D, P's failures by label;
- **times** on the controls at rtol 1e-4: callback-free runs of P and N, interleaved in one job, one warm-up and five repeats each, with `block_until_ready`. Medians and ranges.

**Saved for later:** the states of every P and N run of part C at the first accepted step at or past t = 2, 20 and 100. Field-of-values and pseudospectral diagnostics can then be computed on them without new runs.

## 7. What has been seen
Exploratory runs with a separate implementation, on one CPU. Seeds 42, 43 and 44 had been used before, and part B's cells are PC-E1's. JVPs of N divided by P's at the same tolerance:

| Runs | rtol 1e-4 | 1e-5 | 1e-6 |
| --- | --- | --- | --- |
| Schnakenberg, T = 2, CN, two or three seeds | 0.49–0.53 | 0.66–0.68 | 0.89–0.94 |
| Schnakenberg, T = 2, BDF2, two or three seeds | 0.52–0.56 | 0.63–0.68 | 0.81–0.83 |
| Schnakenberg, T = 100, CN, restart 50, three seeds | 0.74–0.78 | | 0.89–0.94 |
| Schnakenberg, T = 100, BDF2, restart 20, three seeds | 0.45–0.49 | | 0.74–0.78 |
| Gray–Scott | 0.88–0.97 | 0.75–0.92 | 0.75–0.76 |
| Hopf | 0.41–0.42 | 0.79–0.81 | |
| Turing | 0.40–0.42 | 0.45–0.66 | 0.80–0.83 |

- **The error at equal tolerance** was 0.99 to 1.01 times P's in part A, 1.00 to 1.04 on Gray–Scott, 1.00 on Hopf and 0.99 to 1.42 on Turing.
- **On Turing the error hardly depends on rtol.** At equal error ρ was 0.46 to 0.85 there, and the ratio in NFE reached 1.06.
- **κ = 1e-2** made CN take 1.79 to 2.00 times P's attempts to T = 100 at rtol 1e-4, and 2.06 to 2.33 times its JVPs. BDF2 was not affected.
- **At restart 20, N does not repair CN.** On seed 43 it had 209 Budget failures at rtol 1e-4 and 181 at 1e-6. BDF2 had none.
- **The margin.** After t = 20, CN with N took the largest step of 1 in every run. Raw E was at most 0.27 at 64² (six runs) and 0.40 at 128² (five runs).
- **128²,** CN to T = 40, seeds 42, 43 and 44 at 1e-4, 42 and 44 at 1e-6: no Budget or Floor failure.
- **W** needed 1.22 to 1.44 times N's JVPs on Turing.
- **The constant 0.1** in rule 2 was chosen among 0.3, 0.1 and 0.03 on seeds 42 and 43. The runs with κ = 1e-2 used 0.3.

A pass is therefore expected. The study tests it on unseen seeds, with a reference that is checked.

## 8. Price and order
- Free hosted runners. One job per seed of part A, per control, per seed of part C with C20, and one for part D. Expected: about 6 runner-hours. The ceiling is 10. If the plan exceeds it, drop W and Y in part B, then N2 in part B, then part D's rtol 1e-6.
- Registration, code with tests, a frozen plan, then the launch.
