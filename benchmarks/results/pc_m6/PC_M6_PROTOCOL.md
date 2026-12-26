# PC-M6: the mean-field preconditioner with a growing GMRES basis

**Status.** A protocol to be registered before any of its runs. PC-M5's outcomes stand.

## 1. Question
PC-M5 found that the mean-field option needs restart 50 with CN. Restart 50 costs time on easy problems. Can a basis that starts at 20 vectors and grows to 50 replace that choice?

## 2. Arms and cells
All arms use PC-M5's mean-field preconditioner, core's present error estimate, `newton_tol` 1e-8, `krylov_tol` 1e-6 and a budget of 50.

| Arm | GMRES basis |
| --- | --- |
| M0 | Restart 20 (core's default; core rounds the budget to 60) |
| M1 | Restart 50 |
| MG | Starts at 20. If the cycle ends unconverged and budget remains, the basis grows to 50 and the same Arnoldi iteration continues |

- **MG's solver** is the counted `grow_solve` of the basis-growth study (`benchmarks/gmres_basis_growth_gpu.py` at 5623397), with its arithmetic unchanged.
- **Main cells:** Schnakenberg 64², seeds 45 and 46, T = 100, CN and BDF2, rtol 1e-4 and 1e-6. Realizations 0, 1 and 2 by S1-A1's rule. PC-E1 ran these seeds to T = 2 only.
- **Controls:** PC-M5's Gray–Scott, Hopf and Turing cells at 64², CN and BDF2, rtol 1e-4, realization 0.

## 3. Verdict
MG replaces the choice of restart if all three hold:
1. **Failures.** Every MG run reaches its final time, with no failure that PC-M5 labels Budget.
2. **Work.** In each main cell, MG's largest JVP count over the realizations is at most 1.05 times M1's largest.
3. **Controls.** In each control, MG's JVP count is at most 1.05 times M0's.

If one fails, the result is negative: the growing basis does not replace restart 50 for this preconditioner. A cell in which M1 itself has a Budget failure or does not finish is not assessed under condition 2. If more than two main cells are not assessed, condition 2 is not assessed.

**Reported without a verdict:**
- M0's failures and JVPs in every main cell;
- the share of MG's cycles that grew, per run;
- whether MG's final state equals M0's bit for bit on the controls;
- **times on the controls:** callback-free runs of M0, M1 and MG, interleaved in one job, one warm-up and five repeats each, with `block_until_ready`. Medians, ranges, and the ratios to M0. Times on shared runners vary too much for a threshold.

## 4. What has been seen
Exploratory runs on seeds 43 and 44, which PC-M5 had used, with a separate implementation:
- **18 Schnakenberg runs of the growing basis,** with the present estimate and with E, two of them at 128²: no Budget failure. The JVP count equals the published restart-50 count in 15 of them and lies within 0.3% in the other three.
- **Four control runs:** the JVP counts are those of restart 20.
- On Schnakenberg, the first Newton correction needed more than 20 iterations in about 1 to 17% of the solves. On the controls, none did.

A pass is therefore expected. The study tests it on seeds that were not used at this horizon.

## 5. Price and order
- Free hosted runners. One job per seed and realization, and one per control. PC-M5's rates give about 2 runner-hours. The ceiling is 4. If the plan exceeds it, drop realization 2.
- Registration, code with tests, a frozen plan, then the launch.
