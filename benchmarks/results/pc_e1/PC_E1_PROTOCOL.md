# PC-E1: the cheaper error estimate at matched accuracy

**Status.** A protocol to be registered before any run on its seeds. It does not reopen Stage 1: E "does not hold up" by Stage 1's rule, and that outcome stands.

## 1. Question
For the same error against a reference, does the driver with estimate E need no more work than with core's present estimate?

**Why a new study.** The maintainer asked for a comparison at matched accuracy. Stage 1 compared errors at the same tolerance and at four single times. That rule fails any arm when the present estimate's own error happens to be small at one of those times (`PC_C1_STAGE1_SUMMARY.md` §3). This study compares whole work–error curves and averages the error over time.

## 2. Arms and cells

| Part | Problem | Present estimate | E | Preconditioner and restart |
| --- | --- | --- | --- | --- |
| Main | Schnakenberg 64², seeds 45, 46, 47 and 48, T = 2 | PC-M5's M1 | PC-M5's X1 | mean-field, restart 50 |
| Controls | Gray–Scott, Hopf and Turing 64², seed 42, Stage 1's definitions and horizons | Stage 1's B | Stage 1's E | FFT, restart 20 (core's default) |

- CN and BDF2 in every cell. `atol` = 0.01·`rtol`, `newton_tol` = 1e-8.
- **Main tolerances:** 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6 and 1e-6 for both arms, and 3e-7 for E, so that its curve covers the present estimate's smallest error.
- **Control tolerances:** 1e-4, 1e-5 and 1e-6 for both arms, and 3e-4 and 3e-7 for E.
- **Why mean-field in the main part.** With FFT, solver failures shape the steps of both arms. With mean-field at restart 50, PC-M5 found none beyond the first attempt. The steps then come from the estimate.
- **Why T = 2.** The error of a settled pattern carries no information about the step control (v0.4 §5.1).
- **One realization per run.** In PC-M5 A2, each of these two arms had the same number of attempts in all five realizations of every cell. As a check, seed 45 at rtol 1e-4 is repeated in realizations 1 and 2.
- Seeds 45 to 48 have not been used in any run.

## 3. Error
- **Targets.** 20 equally spaced times: 0.1, 0.2, …, 2.0 in the main part, and T/20, …, T on the controls. A snapshot is the end of the first accepted step at or past its target, as in Stage 1.
- **At one target:** Stage 1's aligned relative ∞-norm error, per field, at the snapshot's own time. The larger of the two fields counts.
- **Of a run, ε:** the geometric mean over the 20 targets. The maximum over the targets, and both measures without alignment, are reported.
- **Why the geometric mean.** The error falls by up to two orders of magnitude over [0, 2]. The maximum measures only the first targets. A cancellation at a single time moves a geometric mean of 20 values by a few per cent. One that persists still counts, and §6 then charges it as work.

## 4. Reference
- **Main part.** ETDRK4 with a graded start: step h/16 on [0, 1/64], then h. The reference uses h = 1.953125e-6 (Stage 1's L8g), and the check h = 3.90625e-6. On seed 43, L8g agrees with Stage 1's L10 to 3.4e-10 at every Stage 1 target, with about a quarter of the steps.
- **Controls.** Stage 1's levels L3 (reference) and L2 (check).
- One pass per seed or control, after its runs, stops at every snapshot time.
- **A run is valid** if, at every target, the check differs from the reference by at most a tenth of the run's error there. No halving of increments is required.
- Stage 1's identity check of the right-hand side runs first.

## 5. Work
JVPs from t = 0 to T. Residual evaluations are reported beside them, and their sum as the number of function evaluations.

## 6. Verdict
**The work ratio.** For each problem, seed and method, each arm gives a curve of log JVPs against log ε, linear between its runs in order of ε. For each run of the present estimate at rtol 1e-4, 1e-5 and 1e-6, let W be its JVPs, and W_E the JVPs of E's curve at the same ε. The ratio is ρ = W_E/W. If ε lies outside E's range, or a run it needs is invalid or incomplete, that ratio is not assessed.

1. **Main.** ρ ≤ 1 in every assessed case, and at least 20 of the 24 cases are assessed.
2. **Controls.** ρ ≤ 1.05 in every assessed case. Per control and method, at least one case is assessed.

**Outcomes.**
- **Both hold:** E needs no more work at matched accuracy. A proposal of E as an option goes to the maintainer.
- **Either fails on assessed cases:** a negative result. E is closed.
- **Too few assessed cases:** not assessed.

**Also reported,** without a verdict: the median and range of ρ; the ratio of ε at equal tolerance, which tells a user what changes if the tolerance is kept; and accepted, rejected and failed attempts.

## 7. What has been seen
An exploratory rehearsal on seeds 42 and 43, which had been used before: both methods, T = 2, the seven common tolerances and the targets of §3, with an independent RK4 solution as the reference.
- **ρ was 0.44 to 0.58** at every tolerance where it was defined. With the maximum over the targets, or without alignment, it was 0.44 to 0.55.
- **At equal tolerance,** ε of E was 0.68 to 1.99 times that of the present estimate. The largest values are on seed 43.
- On seed 43 the present estimate's ε at rtol 1e-6 lay just below E's smallest one, so ρ was not defined there. This is why E gets a run at 3e-7.
- Seed 44 was started and stopped before its errors were computed.

A pass is therefore expected. The study tests it on unseen seeds and on the controls.

## 8. Price and order
- Free hosted runners, one job per seed and per control. Expected total: about 3 runner-hours. The ceiling is 6. If the plan exceeds it, drop rtol 3e-6 and 3e-5, then seed 48.
- Registration, code with tests, a frozen plan, then the launch.
