# PC-M7: the mean-field preconditioner in core's own driver

**Status.** A protocol to be registered before any run of its plan.

## 1. Questions
The maintainer accepts the preconditioner in `moljax/experimental` and two additions to core. He asks for three things that this study measures, with `adaptive_integrate` from `feature/mean-field-preconditioner` as a user would call it.

- **S, the state.** Can the preconditioner use the Newton start value x₀ in the place of yₙ? `newton_krylov_solve` already has x₀, so no new argument is needed.
- **T, the time.** What is the gain in run time, measured without callbacks, beside the gain in Jacobian–vector products (JVPs)?
- **F, the end state.** Do runs with both preconditioners end in the same state at T = 100? So far the accuracy is checked only up to t = 2.

## 2. Setup
- **Schnakenberg:** γ = 1000, T = 100, first step 0.01, PC-M5's initial data for each seed. `atol` = 0.01·`rtol`. The other settings are core's defaults unless stated.
- **x₀** is core's Newton start: a guarded explicit-Euler step for backward Euler and CN, and the extrapolation for BDF2.
- **The arm with yₙ** exists only in the study script. It replaces the state in the preconditioner's context. The branch itself uses x₀.
- **Counts.** The model's right-hand side is wrapped in a `jax.custom_jvp` function whose two rules increment host counters. Solver failures are attempts in which a solve of the step or of its estimate did not converge.

## 3. Part S
| Cells | rtol | Restart |
| --- | --- | --- |
| Schnakenberg 64², seeds 43 and 44, CN and BDF2 | 1e-4, 1e-6 | 50 |
| Schnakenberg 64², seeds 53 and 54, CN and BDF2 | 1e-3, 1e-4 | 50 |
| Turing 64², seed 42, CN and BDF2, PC-E1's horizon | 1e-4, 1e-6 | 20 |

Seeds 53 and 54 have not been used in any run. rtol 1e-3 is the hardest case for x₀, because its steps are the largest.

**Decision.** x₀ is used if, in every cell, its JVPs are at most 1.02 times those with yₙ, it has no more solver failures, and it reaches T. Otherwise the result goes to Georgios before anything is proposed.

## 4. Part T
| Cells | rtol | `newton_tol` |
| --- | --- | --- |
| Schnakenberg 64², seeds 43 and 44, CN and BDF2 | 1e-4, 1e-6 | 1e-8 |
| Schnakenberg 128², seed 43, CN and BDF2 | 1e-4 | 1e-7 |

- FFT and mean-field, both at restart 50, in the same process on one host. One warm-up each, then three interleaved repeats with `jax.block_until_ready`, compilation excluded.
- Reported per cell: the median and range of both times, their ratio, and the ratio of the JVPs from one counted run each.
- **Three repeats, not the 50 to 100 of the paper,** because one FFT run takes minutes.
- No verdict.

## 5. Part F
From the runs of Part T, at T = 100:
- the relative ∞-norm distance between the end states with FFT and with mean-field, per field, before and after the alignment of the periodic shift;
- as a scale, the same distance between rtol 1e-4 and 1e-6 with the FFT preconditioner, for the 64² cells;
- the ∞-norm of the right-hand side at both end states, which says how near they are to a steady state.

No verdict.

## 6. What has been seen
Exploratory runs of the branch's prototype.
- **Part S,** seeds 43 and 44: the JVPs with x₀ were 0.995 to 1.004 times those with yₙ in all eight runs to T = 100, with the same accepted and rejected steps.
- **Parts T and F,** rtol 1e-4: on seed 43 with CN, a single run to T = 100 took 754 s with FFT and 27 s with mean-field on a shared CPU. The two end states differ by 5.8e-9 before the alignment and by 3.7e-10 after it. With the mean-field preconditioner, the end states at rtol 1e-4 and 1e-6 differ by 1.7e-4 before the alignment.
- **The maintainer's estimate** from PC-M5's single instrumented runs: a gain of 3 to 20 in time, and 4.5 to 28 in JVPs. We recompute 3.2 to 20.2 and 4.5 to 28.

## 7. Price
Free hosted runners, one job per cell of Part T and one per problem and seed of Part S. Expected: 4 runner-hours. The ceiling is 7. If the plan exceeds it, use two repeats for the FFT runs at rtol 1e-6.
