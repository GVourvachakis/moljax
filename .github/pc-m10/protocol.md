# PC-M10: the mean-field preconditioner on a problem with three fields

**Status.** To be registered before any run.

## 1. Question
The preconditioner accepts any number of fields. The tests cover three fields, but both studies in which the solver limits the step have two. On the only problem with three fields so far, the Oregonator, accuracy limits the step, and the mean-field preconditioner needs 5 to 6% more Jacobian–vector products (JVPs) than FFT. Does it help on a problem with three fields in which the solver limits the step?

## 2. Problem
The Brusselator of PC-M8 with a third field w, an inactive form of u, on the periodic unit square:

- u_t = D_u ∇²u + γ(A − (B + 1)u + u²v − Cu + Ew)
- v_t = D_v ∇²v + γ(Bu − u²v)
- w_t = D_w ∇²w + γ(Cu − Ew)

with γ = 1000, A = 1, B = 2.2, C = E = 1, and (D_u, D_v, D_w) = (1, 16, 1).

- **Origin.** Three-variable Brusselators are used to study Turing and wave patterns, for example Yang, Dolnik, Zhabotinsky and Epstein, J. Chem. Phys. 117 (2002) 7259, doi:10.1063/1.1507110. The parameters here are our own choice, to stay close to PC-M8. They are not taken from that paper.
- **Regime.** The steady state is (A, B/A, CA/E) = (1, 2.2, 1). In the linear analysis on the modes of the unit square, it is stable without diffusion (largest real part −400). With diffusion, seven of the wavenumbers up to 32 per direction grow. The fastest has |k| = 14.0, a real eigenvalue of 210, and a wavelength of 0.45, about 29 points at 64². So a steady pattern is expected, without waves.
- **Initial state.** The steady state, each value times 1 + 0.01 z. For seed s, `RandomState(s).randn(64, 64)` is drawn for u, then for v, then for w.

## 3. Runs
64², T = 100, rtol 1e-4, atol 1e-6, first step 0.01, `newton_tol` 1e-8, on `feature/mean-field-preconditioner`.

| Arm | Preconditioner | Restart | Cells |
| --- | --- | ---: | --- |
| F | FFT | 50 | seeds 43 and 44, CN and BDF2 |
| M | mean-field | 50 | the same four |

- Each run is made once with counters. F and M of a cell run in the same job.
- **Run times** without callbacks in the two cells of seed 43: one warm-up per arm, then one repeat of F and three of M.

## 4. Decision
1. **The solver limits the step:** F loses at least 10% of its attempts to solver failures in each cell.
2. **The preconditioner removes the limit:** in each cell, M reaches T, loses at most 1% of its attempts to solver failures, and F needs at least twice M's JVPs.
3. **It is the same solution:** in each cell, the relative maximum-norm distance between the end states of F and M, after one common translation of the three fields, is at most 1e-4 for every field.

If F ends before T with a failure status, conditions 1 and 2 use its counts up to that point, and condition 3 is not assessed in that cell. If a job ends without counts, its cell is not assessed, and conditions 1 and 2 need all of their cells.

**Outcomes.**
- **All hold:** the gain carries over to three fields.
- **1 fails:** this is not such a problem, and the question stays open.
- **2 fails:** the gain does not carry over here. The design note and the docstring say so.
- **3 fails:** the end states are shown, and no gain is claimed in that cell.

**Reported without a verdict:** all counts, the run times, and the right-hand side at T.

## 5. What has been seen
Exploratory, seed 1, 64², rtol 1e-4, restart 50:

| T | Method | FFT: failed of all attempts | Mean-field | FFT JVPs / mean-field JVPs |
| ---: | --- | --- | --- | ---: |
| 2 | CN | 4 of 542 | 1 of 537 | 2.3 |
| 2 | BDF2 | 1 of 541 | 1 of 541 | 2.2 |
| 20 | CN | 165 of 855 | 1 of 555 | 10.7 |
| 20 | BDF2 | 98 of 735 | 1 of 560 | 5.7 |
| 100 | CN | 700 of 1,905 | 1 of 635 | 30.8 |

The smallest and largest value of every field agree between the two preconditioners to about 1e-6 at T = 2, and to six decimals at T = 20 and, for CN, at T = 100. The seeds 43 and 44 and the aligned distance have not been looked at. The conditions are expected to hold.

**The gain depends on the horizon,** as on Schnakenberg. A result at T = 100 says how much the preconditioner saves on long runs into a steady pattern. It does not say so for short runs.

## 6. Price
Free hosted runners. PC-M8's FFT runs took 15 to 23 minutes with two fields. Expected: 4 to 5 runner-hours. The ceiling is 6. If the price is above it, the BDF2 cell of seed 43 is not timed.

**Not covered:** 128², the GPU, a time-dependent reaction, and problems with waves.
