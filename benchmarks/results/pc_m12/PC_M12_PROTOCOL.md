# PC-M12: the FFT preconditioner with a larger Krylov budget

**Status.** To be registered before any run.

## 1. Question
The studies PC-M5, PC-M7, PC-M8 and PC-M10 compared the FFT and the mean-field preconditioner at `restart=50` and core's default budget, `max_krylov_iters=50`. FFT then loses 9 to 50% of its attempts on the stiff problems, and the reported gains come mostly from there.

The failing solves are short of iterations. The 71 failing systems of PC-P0 need 43 to 76 iterations without a restart, 61 of them more than 50. PC-M3 tried a budget of 150, but in three cycles of 50, and many failures remained. **A budget of 150 without a restart was never run.** Exploratory runs now show that it removes nearly all failures (§6).

**How much of the gain of the mean-field preconditioner remains when FFT has enough iterations?**

## 2. Arms
The run branch is `feature/growing-basis` merged with `feature/mean-field-preconditioner`.

| Arm | Preconditioner | `NKParams` | Needs |
| --- | --- | --- | --- |
| F150 | FFT | `restart=150, max_krylov_iters=150` | `main` |
| M50 | mean-field | `restart=50` | #36 |
| M150 | mean-field | `restart=150, max_krylov_iters=150` | #36 |
| F150s | FFT | `restart=5, max_krylov_iters=150, grow_basis=True` | the growing basis |
| M150s | mean-field | `restart=5, max_krylov_iters=150, grow_basis=True` | both |

FFT at a budget of 50 is not run again. Its published counts and times are quoted, with their source.

## 3. Cells
64² and `newton_tol` 1e-8 unless stated, T = 100, first step 0.01.
- **Part A, the ten rows of #36:** Schnakenberg, seeds 43 and 44, CN and BDF2, rtol 1e-4 and 1e-6; and seed 43 at 128², CN and BDF2, rtol 1e-4, `newton_tol` 1e-7.
- **Part B, the second problem:** the rescaled Brusselator of PC-M8, seeds 43 and 44, CN and BDF2, rtol 1e-4 and 1e-6: 8 cells.
- **Part C, three fields:** the problem of PC-M10, seeds 43 and 44, CN and BDF2, rtol 1e-4: 4 cells.
- **Part D, controls:** Gray–Scott, Hopf and Turing at 64², CN and BDF2, rtol 1e-4, with the starts, horizons and first steps of PC-M9: 6 cells. Arms: core's default (D0), F150s and M150s.

All arms of a cell run in the same job.

## 4. Measurements
- **Counts:** each arm once with counters.
- **Times** without callbacks, after one warm-up call with a short horizon, which compiles the same program. Three repeats in Part A at rtol 1e-4, two elsewhere, in the order of the table and reversed in every second repeat. The time ends at `jax.block_until_ready`.
- The end states are compared after one common translation, as in PC-M8. The reference is M50, and D0 in Part D.
- The processor model that the hosted runner reports is recorded.

## 5. Decision
**V1, the budget causes the failures.** F150 reaches T in all 22 cells of Parts A to C and loses at most 1% of its attempts to solver failures in each of them.

**V2, the mean-field preconditioner still saves work.** In at least 20 of the 22 cells, the smaller of the JVP counts of M50 and M150 is at most 0.80 times that of F150.

**V3, it still saves time.** In at least 20 of the 22 cells, both hold: the smaller of the times of M50 and M150 is at most 0.70 times that of F150, and the time of M150s is at most 0.70 times that of F150s.

**V4, a large staged budget costs nothing where it is not needed.** In each of the 6 controls, F150s has the attempts and the accepted steps of D0, at most 1.01 times its JVPs, and at most 1.05 times its time.

**Outcomes.**
- **V1 fails:** the cells that fail are published, and the description of #36 is held for a decision.
- **V1, V2 and V3 hold:** the description of #36 compares with F150, and the comparison at a budget of 50 stays as a remark. The option is described as a saving of work and time, with the measured ranges, and not as the remedy for the failures.
- **V1 holds, and V2 or V3 fails:** the description gets a short correction with the measured ranges. Whether the option is worth its code is then decided before anything else is written.
- **V4 holds:** the text of the third pull request may recommend a budget of 150 with the staged basis.
- A cell with a missing or incomplete run is not assessed and counts against its condition.

**Reported without a verdict:** M50 against M150, all ratios with their ranges, the end-state distances, and the published figures of FFT at a budget of 50 beside F150.

Core's defaults do not change with any outcome.

## 6. What has been seen
Exploratory, one machine, 64², T = 100, rtol 1e-4. Counts:

| Problem | Method | FFT, budget 150: failures / attempts | JVPs | Mean-field, budget 150: failures / attempts | JVPs | Ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Schnakenberg, seed 43 | CN | 1 / 645 | 72,172 | 1 / 645 | 41,182 | 1.75 |
| Schnakenberg, seed 43 | BDF2 | 1 / 649 | 62,418 | 1 / 649 | 36,226 | 1.72 |
| Rescaled Brusselator, seed 47 | CN | 1 / 488 | 81,696 | 1 / 488 | 43,249 | 1.89 |
| Rescaled Brusselator, seed 47 | BDF2 | 1 / 492 | 61,210 | 1 / 492 | 28,883 | 2.12 |
| Three fields, seed 51 | CN | 2 / 648 | 146,099 | 1 / 650 | 48,878 | 2.99 |
| Gierer–Meinhardt, seed 43 | CN | 2 / 698 | 74,373 | 2 / 698 | 53,672 | 1.39 |
| Lengyel–Epstein, seed 43 | CN | 0 / 1,323 | 143,252 | 0 / 1,323 | 95,186 | 1.50 |
| Turing, seed 42, T = 200 | CN | 0 / 320 | 14,005 | 0 / 320 | 8,495 | 1.65 |

Times of a run in seconds, both of two repeats, on the same machine:

| Problem | Method | FFT, 150 | Mean-field, 50 | FFT, staged to 150 | Mean-field, staged to 50 |
| --- | --- | ---: | ---: | ---: | ---: |
| Schnakenberg, seed 43 | CN | 84.8, 84.5 | 25.3, 25.7 | 29.1, 29.5 | 10.8, 10.8 |
| Schnakenberg, seed 43 | BDF2 | 72.9, 73.3 | 22.2, 21.6 | 23.5, 23.4 | 8.6, 8.5 |
| Rescaled Brusselator, seed 47 | CN | 97.7, 93.3 | 35.3, 36.3 | 44.9, 45.5 | 19.8, 19.3 |

The staged mean-field runs had a budget of 50. The arm M150s has not been timed.

The cells of Part A with seed 44, rtol 1e-6 or 128², and all cells of Parts B, C and D have not been run with these arms, apart from Turing with CN (counts only).

## 7. Price
Free hosted runners. Expected: 7 to 10 runner-hours in parallel jobs. The ceiling is 12. If the price is above it, first Part A at rtol 1e-6 gets one timed repeat, then the cells of Part B at rtol 1e-6 get counts only.

**Not covered:** the GPU, `vmap`, float32, budgets above 150.
