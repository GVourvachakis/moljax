# PC-M8: the mean-field preconditioner on a second problem that the solver limits

**Status.** To be registered before any run.

## 1. Question
Schnakenberg is so far the only problem here on which the solver, and not the accuracy, limits the step. The maintainer asks for a second one before the preconditioner can move from `moljax/experimental` to core.

## 2. Problem
The Brusselator in the scaling of the Schnakenberg problem, periodic on the unit square:

u_t = ∇²u + γ(A − (B + 1)u + u²v), v_t = 16∇²v + γ(Bu − u²v), with γ = 1000, A = 1 and B = 1.8.

- **Regime.** A pattern forms for B > (A√(D_u/D_v) + 1)² = 1.5625, and oscillations need B > 1 + A² = 2. So B = 1.8 gives a pattern without oscillations.
- **Resolution.** The critical wavenumber has k² = γA/√(D_u D_v) = 250, a wavelength of about 0.40. That is about 25 points at 64².
- **Initial state.** The steady state (A, B/A), each value times 1 + 0.01 z. For seed s, `RandomState(s).randn(64, 64)` is drawn first for u and then for v.
- **What differs from the Turing control.** The kinetics are the same. On the unit square, that problem has γ = 2500 and D_v/D_u = 10. Its horizon is 200 reaction times (1/γ), and the largest step allowed is one reaction time. Here the horizon is 100,000 reaction times and the largest step 1,000. So the steps can grow while the pattern settles, and the reaction part of the implicit system, which the FFT preconditioner leaves out, grows with them. **[our explanation, not tested]**

## 3. Runs
64², T = 100, first step 0.01, `newton_tol` 1e-8, atol = 0.01 rtol, on `feature/mean-field-preconditioner`.

| Arm | Preconditioner | Restart | Cells |
| --- | --- | ---: | --- |
| F | FFT | 50 | seeds 43 and 44, CN and BDF2, rtol 1e-4 and 1e-6 |
| M | mean-field | 50 | the same eight |
| M20 | mean-field | 20, core's default | the same eight, counts only |

- Each run is made once with counters. F and M of a cell run in the same job.
- **Run times** without callbacks in the four cells of seed 43, by `measure` of the benchmark: one warm-up per arm, then one repeat of F and three of M.

## 4. Decision
1. **The solver limits the step:** F loses at least 10% of its attempts to solver failures in each of the four cells at rtol 1e-4.
2. **The preconditioner removes the limit:** M reaches T in all eight cells and loses at most 1% of its attempts to solver failures in each. F needs at least twice M's Jacobian–vector products (JVPs) in the four cells at 1e-4, and at least as many as M in the four at 1e-6.
3. **It is the same solution:** in every cell, the distance between the end states of F and M, after one common translation, is at most 1e-4 in the relative maximum norm, or at most the distance between F's own end states at the two tolerances for the same seed and method.

If F ends before T with a failure status, conditions 1 and 2 use its counts up to that point, and condition 3 is not assessed in that cell. If a job ends without counts, its cell is not assessed, and conditions 1 and 2 need all of their cells.

**Outcomes.**
- **All hold:** the second problem is found, and the preconditioner helps there too.
- **1 fails:** this is not the second problem that is asked for. The search goes on.
- **2 fails:** the gain does not carry over to this problem. The design note and the docstring say so.
- **3 fails:** the end states are shown, and no gain is claimed in that cell.
- **A cell of 1 or 2 is not assessed:** the study is not assessed.

**Reported without a verdict:** all counts, M20 against M, the run times, and the right-hand side at T.

## 5. What has been seen
Exploratory, seed 1, 64², rtol 1e-4:

| T | Restart | Method | FFT: failed of all attempts | Mean-field | FFT JVPs / mean-field JVPs |
| ---: | ---: | --- | --- | --- | ---: |
| 2 | 20 | CN | 265 of 967 | 1 of 471 | 12.9 |
| 2 | 20 | BDF2 | 264 of 968 | 1 of 473 | 12.8 |
| 2 | 50 | CN | 3 of 471 | 1 of 471 | 1.9 |
| 20 | 50 | CN | 192 of 875 | 1 of 524 | 8.4 |
| 100 | 50 | CN | 970 of 2,379 | 1 of 604 | 19.2 |
| 20 | 50 | BDF2 | 72 of 656 | 1 of 529 | 4.0 |
| 100 | 50 | BDF2 | 474 of 1,463 | 1 of 609 | 10.6 |

So conditions 1 and 2 are expected to hold at 1e-4. For both methods, the smallest and largest u of the two end states at T = 100 agree to a relative 1e-7. The seeds 43 and 44, the tolerance 1e-6 at T = 100, and the aligned distance have not been looked at.

**Not covered:** a problem with three fields in which the solver limits the step, a time-dependent reaction, 128² and the GPU.

## 6. Price
Free hosted runners. The longest exploratory run took 19 minutes on a slower machine. Expected: 4 to 5 runner-hours. The ceiling is 6. If the price is above it, the run times of the two cells at rtol 1e-6 are dropped.
