# Design note: the adaptive driver's error estimate without the auxiliary solve

**Status:** a proposal for discussion before any code. No moljax code is changed by this note. The numbers are descriptive readings of logged Stage 0 trajectories (moljax 1.3.2, periodic Schnakenberg, γ = 1000). They were computed after the runs, so they motivate an online test but are not evidence for a rule.

**Labels.** Statements are tagged **[external]** for published results, **[derived]** for short derivations of my own, **[measured]** for logged-trajectory readings, and **[open]** for what the proposed test must settle.

## 1. What the auxiliary solve costs [measured]
For CN and BDF2, the adaptive driver forms its estimate as the difference between the primary solution and a backward-Euler solution from the same state. That second solve is an extra nonlinear solve on every attempt, and the attempt is rejected when it fails. The figures below come from 41 Stage 0 streams with 499,424 logged attempts. The rejection counts use the screen populations: BDF2 after start-up, and CN after its first acceptance. The JVP shares are over all logged attempts. Pooled counts include repeated realizations of the same configuration. Sources: [screen](ESTIMATOR_SCREEN.md), [addendum](ESTIMATOR_SCREEN_ADDENDUM.md) and [work shares](ESTIMATOR_SCREEN_WORK.md).

| | BDF2 | CN |
| --- | ---: | ---: |
| Solver-failure rejections in which only the auxiliary solve failed | 99,083 of 104,834 (94.5%) | 37,747 of 89,270 (42.3%) |
| Share of all JVPs spent in the auxiliary solve | 0.80–0.84 | 0.534–0.551 |
| Share of all JVPs spent in those auxiliary-only rejections (both solves) | 0.40–0.67 | 0.244–0.298 |

Ranges are over rtol ∈ {1e-4, 1e-6} and NK ∈ {K0, K1}, pooled over resolution and seed. The auxiliary share gives the direct JVP saving at fixed attempts. The S_aux share includes work on attempts that might no longer be rejected. Online, the step may grow until a primary failure or another limiter intervenes. The test must measure that net effect **[open]**.

The larger accepted error ratios occur mostly early. At t ≥ 1, the current ratio exceeds 0.1 on only 0.4–5.7% of accepted attempts, and its median by method × rtol is between 1.1e-8 and 3.0e-6 **[measured]**. These low ratios are consistent with solver failures limiting step sizes after settling.

## 2. The proposed estimate
Keep the same controller, estimate order (2) and leading-order tolerance scaling. Replace only the backward-Euler point by a point the method already computes.
- **BDF2.** `e = ω/(1 + ω) · (Y − P)`, where:
  - Y is the converged BDF2 solution;
  - P = (1 + ω)yₙ − ω·yₙ₋₁ is the point computed by `_bdf2_predictor` before the Newton-start guard;
  - ω = dt / dt_prev, as the driver passes it.
- **CN.** `e = Y − (yₙ + h·f(yₙ))`, the difference from the unguarded explicit-Euler point. The existing `_newton_start` computes this point before its guard. The trapezoidal residual also evaluates f(yₙ).
- **Both:** `scaled_error_norm(e, Y, grid, atol, rtol)` on interior points. The driver applies the existing 1e-10 floor and uses ≤ 1 as the error-ratio test.

**Why order 2 [derived].** Expand about tₙ with h = dt and fixed positive step ratio ω:
- the linear predictor satisfies y(tₙ + h) − P = (h²/2)(1 + 1/ω)·y″ + O(h³);
- BDF2's local error is O(h³), so ω/(1 + ω)·(Y − P) = (h²/2)·y″ + O(h³);
- for CN, Y − (yₙ + h y′) = (h²/2)·y″ + O(h³);
- the current estimate is Y − Y_BE = −(h²/2)·y″ + O(h³).

All three have the same leading magnitude, that of the backward-Euler defect. This gives the order 2 used by `_ERROR_ORDER` for CN and BDF2 with the same leading-order tolerance scaling. On the scalar test equation y′ = λy with real z = hλ ≤ 0 and exactly solved steps, each new estimate equals −(1 − z) times the current one: for CN, and for BDF2 at every step ratio ω > 0 and every history yₙ₋₁. So the magnitude ratio is 1 + |z| wherever the current estimate is nonzero.

**Measured agreement [measured].** On accepted attempts with current error ratio above 0.1, the median ratio of the new estimate to the current one, by resolution × rtol × NK (pooled over seeds), is:
- BDF2: 1.0077–1.0813;
- CN: 1.0077–1.0792.

The medians lie between 1.057 and 1.082 at rtol 1e-4 and between 1.007 and 1.010 at 1e-6. On the scalar test equation, the magnitude ratio grows with h at fixed λ.

**Where they disagree [measured].** A new estimate above 1 on an accepted attempt would have rejected it:
- **BDF2:** 165 of 159,559 accepted attempts;
- **CN:** 177 of 145,482;
- **when and where:** all at t between 0.15 and 0.93, all in 64² configurations. That is about 0.3% of the roughly 60,000 accepted attempts per method before t = 1;
- **on those attempts:** the current estimate was 0.32–0.93, and the new one 1.26–7.0 times it.

In the other direction, the new estimate is at most 1 on all but one of the auxiliary-only rejections of each method: 99,082 of 99,083 (BDF2) and 37,746 of 37,747 (CN).

## 3. Answers to the four questions

### 3.1 The filter: which solve, what if it fails, and whether FFT alone suffices
- **No Krylov filter solve is proposed.** The only solve result used by the estimates of §2 is the primary solution. That solve must converge and return a finite state, as in the current acceptance check.
- **Filtering an estimate for stiff components is established practice [external].** Hosea and Shampine describe filtering the TR-BDF2 estimate with (I − dhJ)⁻¹, where d = γ/2 in their notation ([Appl. Numer. Math. 20 (1996)](https://doi.org/10.1016/0168-9274%2895%2900115-8)).
- **The filter I would test is one application of the FFT diffusion inverse used by the primary solve,** with the same effective step: h/2 for CN (`precond_dt = dt/2`), and h/α₀ for BDF2 (`precond_dt = dt/alpha0`). In BDF2 the additional 1/α₀ output scale in the Krylov solve belongs to its Jacobian preconditioner. The estimate filter is the diffusion inverse described here.
  - It is a direct solve by diagonal division in Fourier space, with no iterative convergence test.
  - It acts on interior values only.
  - It exists only when an FFT preconditioner is passed; with the identity preconditioner, the unfiltered estimate is used.
- **On diffusion modes [derived, scalar test equation, real z ≤ 0],** the unfiltered factor −(1 − z) of §2 grows like |z| as z → −∞. With the filter it becomes −(1 − z)/(1 − z/2) for CN and −(1 − z)/(1 − z/α₀) for BDF2, where α₀ = (1 + 2ω)/(1 + ω). Its magnitude increases from 1 at z = 0 towards 2 for CN and α₀ for BDF2 (1.5 at constant step, below 2 for every ω).
- **The explicit-Euler point evaluates f at the computed yₙ [external, derived].** Hosea and Shampine show that evaluating f at an inexactly computed yₙ excites stiff components through hJ(ŷₙ − yₙ), and that a derivative taken from the previous step's stage equation avoids this (their §6 and Table 2).
  - In moljax's CN, f(yₙ) already enters the trapezoidal residual, so the CN estimate adds no evaluation point. It does carry hJ(ŷₙ − yₙ) unfiltered.
  - To first order, ŷₙ − yₙ = (I − (h_prev/2)J)⁻¹ r_prev, with r_prev the previous step's final Newton residual and ω = h/h_prev. For a normal J with spectrum in the closed left half-plane, ‖hJ(I − (h_prev/2)J)⁻¹‖ ≤ 2ω, so the term is at most 2ω‖r_prev‖. The optional filter also damps it in diffusion modes.
  - The CN analogue of their smoothed derivative is the trapezoidal recurrence ẏₙ₊₁ = 2(yₙ₊₁ − yₙ)/h − ẏₙ ([Gresho, Griffiths and Silvester](https://doi.org/10.1137/070688018), eq. (1.9)). While the primary keeps f(yₙ), an error in ẏₙ would pass to ẏₙ₊₁ with factor −1, undamped, and each step's Newton residual r would add a term of norm 2‖r‖/h, so I do not propose it.
- **Whether FFT alone suffices [open].** The 165 and 177 early disagreements could come from diffusion modes, which the filter damps, or from reaction transients, which it does not.
  - The test settles this by logging the filtered estimate beside the unfiltered one in the same run.
  - Every accepted exceedance occurred before t = 0.93. At t ≥ 1, the current error ratio exceeds 0.1 on 5,157 accepted attempts in all (0.4–5.7% by method × rtol). The test should report the settled phase separately.

### 3.2 The orders
- **Both new estimates are order 2,** and the controller keeps the order 2 that `_ERROR_ORDER` gives CN and BDF2.
- **Order-3 alternatives use second-order predictors:** the trapezoidal–AB2 estimate for CN ([Gresho, Griffiths and Silvester, SIAM J. Sci. Comput. 30 (2008)](https://doi.org/10.1137/070688018)), and a Milne estimate for BDF2 with a second-order predictor.
  - For accepted attempts with current error ratio above 0.1, the pooled cell medians of the variable-step trapezoidal–AB2 estimate divided by the current one are in 0.00089–0.0104 **[measured]**.
  - Using one would change the controller's order and what rtol means, so it would need matched accuracy against a reference. I do not propose it now.

### 3.3 The first step, and the step after a rejection
- **CN** needs only yₙ and f(yₙ), so the estimate is defined from the first step.
- **BDF2** starts with a CN step, which uses CN's estimate.
- **The history after a rejection.** The driver sets dt_prev to the last accepted step and keeps it on a rejection, and `_bdf2_predictor` uses ω = dt / dt_prev ([driver call](https://github.com/gogipav14/moljax/blob/fcdc38c/moljax/core/stepping.py#L1374-L1378), [accepted update](https://github.com/gogipav14/moljax/blob/fcdc38c/moljax/core/stepping.py#L1484-L1486), [rejected update](https://github.com/gogipav14/moljax/blob/fcdc38c/moljax/core/stepping.py#L1524-L1530), [ratio](https://github.com/gogipav14/moljax/blob/fcdc38c/moljax/core/stepping.py#L285)). A retry uses the same history with its new ω. The factor ω/(1 + ω) follows from the expansion at fixed ω > 0. `min_factor` and `max_factor` clip the PI proposal factor. The rejection controller shrinks the attempted step, and successive retries and the final-step clip can reduce ω further.
- **A zero estimate.** When P is the Newton start and the solve accepts it (`newton_iters == 0`), Y = P and the BDF2 estimate is exactly 0. In the logs, the zero estimates and the zero-iteration solves coincide on 81,441 of 159,559 accepted BDF2 attempts **[measured]**. The current error ratio was at most 3.4e-5 on those attempts. Both estimates pass the error-ratio test on those logged states.
  - The driver floors the zero ratio at 1e-10, and `pid_controller_dt` stores that floored value as the previous error. The next accepted step uses the proportional factor (e_prev/e)^(kP/q), with both errors floored. With the default gains, the PI factor falls below 1 exactly when its error ratio exceeds 0.009^(1/0.55) ≈ 1.9e-4 **[derived]**.
  - **On the logged states, this never happened [measured, post hoc].** Recomputing the PI proposal from the logged error ratios reproduces the logged controller output on all 159,559 accepted BDF2 attempts: to rounding on the 158,082 not clipped at `dt_max` (exactly on one host, within 4.4e-16 relative on another), while the other 1,477 reach `dt_max` in both. With the new estimate in place of the current one, the PI factor stays at or above 1 on all 81,433 next accepted attempts after a zero estimate, because the next estimate was also small. The other eight zero estimates are the final accepted attempts of their respective streams.
  - Online the step sequence would differ, so the test still logs the step factor after each zero estimate **[open]**.
  - For CN, `ee_raw` was zero on two accepted attempts, both with `newton_iters == 0`.

### 3.4 The ghost rows
- The proposal forms the estimate on interior points only, matching the interior restriction of `scaled_error_norm`.
- Only interior entries of the predictor and the explicit-Euler point feed the estimate. The primary Newton solve keeps its existing treatment of ghost rows.
- The optional filter passes ghost entries unchanged, as the preconditioner does.

## 4. The online arm you asked for
- **Arm E:** the current controller, with the §2 estimate in place of the auxiliary solve.
- **The comparison:** E against the current driver B, at matched accuracy against a reference solution, in the Stage 1 harness, as benchmark code only.
  - **On Schnakenberg:** 64² and 128²; CN and BDF2; rtol 1e-4 and 1e-6; K0 and K1.
  - **The controls:** Gray–Scott, Hopf and Turing.
  - **Reported:** JVPs, attempts, rejections by cause, and the early-window error against the reference.
- **The same run also logs:**
  - the filtered estimate (one preconditioner application, outside the work counts), to answer §3.1;
  - the step factor after each zero estimate, to answer §3.3;
  - the previous step's final Newton residual beside each CN estimate, to bound the term in §3.1.
- **If E holds up,** a core change would follow your four conditions. It would be an option resolved at trace time, so the default lowers to the same program, tested by lowered-text equality and bitwise runs on main.

## 5. Scope
- The readings are post hoc and descriptive. If the new estimate had been in control, the step sequence would differ, so counts of "would accept" and "would reject" are not predictions.
- The derivations are leading-order Taylor expansions and a scalar test-equation analysis. They are not proofs for the coupled system.
- One problem family only (periodic Schnakenberg).
