# PC-M11: a GMRES basis that doubles in stages

**Status.** To be registered before any run.

## 1. Question
In PC-M9 the growing basis (20, then 50) did the work of restart 50 at 0.39 to 0.73 of its time. Against core's default, restart 20, two results are weaker:
- on Hopf with BDF2 it took 1.064 times the time, with the same work;
- on the rescaled Brusselator, seed 46, with BDF2 it took 1.276 (rtol 1e-4) and 1.065 (1e-6) times the time, although it needed fewer Jacobian–vector products (JVPs).

An iteration works on the whole allocated basis, so its cost rises with the allocated size, and more on some machines than on others. If the basis doubles in stages from a small start, most solves stay in a small basis. **Does that take less time than core's default, with the same work?**

## 2. Arms
A run branch from `feature/growing-basis` with `0006_staged_growth.patch`, merged with `feature/mean-field-preconditioner`. `max_krylov_iters` is 50 in all arms.

| Arm | Sizes of the basis | Settings |
| --- | --- | --- |
| D0 | 20, then a restart | core's default |
| D1 | 50 | `restart=50`, main part only, no verdict |
| G | 20, 50 | the branch before the patch |
| S10 | 10, 20, 40, 50 | `restart=10, grow_basis=True` |
| S5 | 5, 10, 20, 40, 50 | `restart=5, grow_basis=True` |

For G, the study's script puts the function `_gmres_growing_solve` of commit `4c901c2` in the place of the new one.

## 3. Cells
rtol 1e-4, CN and BDF2, `newton_tol` 1e-8.
- **Controls,** FFT, with the starts, horizons and first steps of PC-M9: Gray–Scott, Hopf and Turing at 64², and Turing at 128². That is 8 cells. Each runs in three separate jobs, so that it can meet different machines.
- **Main part,** mean-field preconditioner, 64², T = 100, first step 0.01: Schnakenberg, seeds 49 and 50, and the rescaled Brusselator, seeds 47 and 48. That is 8 cells, one job each.

All arms of a cell run in the same job.

## 4. Measurements
- **Counts:** each arm once with counters.
- **Times** without callbacks: the first call is recorded apart. Then five repeats in the controls and three in the main part, in the order of the table and reversed in every second repeat. The time ends at `jax.block_until_ready`.
- **The ratio of a cell** is the ratio of the medians in a job. For the controls it is the median of the three jobs' ratios.
- The processor model that the hosted runner reports is recorded with each job.

## 5. Decision
Each of S10 and S5 is assessed by itself.
1. **Work.** In the controls, its JVPs, attempts and accepted steps differ from D0's by at most 1%, or by one, whichever is larger. In the main part, it reaches T, has at most one more solver failure than G, and needs at most 1.05 times G's JVPs.
2. **No loss against the default.** Its time is at most 1.05 times D0's in every control cell, and at most 1.10 times D0's in every main cell.
3. **A gain on easy problems.** Its time is at most 0.90 times D0's in at least 6 of the 8 control cells.
4. **No loss against the present branch.** Its time is at most 1.05 times G's in every main cell.

**Outcomes.**
- **One arm holds all four:** the option uses stages, and this start size is recommended in its documentation.
- **Both hold all four:** the arm with the smaller geometric mean of its time ratio to D0 over the 16 cells is recommended. If the two means differ by less than 1%, S10 is, because it compiles fewer sizes.
- **None holds all four:** the branch stays as it is. The result is published with the cells that fail.
- A cell with a missing or incomplete run is not assessed, and its condition does not hold.

**Reported without a verdict:** the time of the first call, the run length from which the saving repays the longer compilation, the spread between the three jobs, and the end-state distance to D0, and D1's work and time in the main part, for the text of the pull request.

Core's default does not change with any outcome.

## 6. What has been seen
Exploratory, one CPU thread, rtol 1e-4, medians of five repeats (Schnakenberg: three). Times relative to D0:

| Problem | Method | G* | S10 | S5 | JVPs, D0 | JVPs, S5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Gray–Scott | CN | 0.995 | 0.842 | 0.761 | 618 | 618 |
| Gray–Scott | BDF2 | 1.000 | 0.838 | 0.767 | 626 | 626 |
| Hopf, T = 20 | CN | 1.025 | 0.792 | 0.722 | 25,171 | 25,171 |
| Turing | CN | 0.930 | 0.809 | 0.836 | 14,074 | 14,005 |
| Turing | BDF2 | 1.011 | 0.885 | 0.883 | 15,045 | 14,976 |
| Schnakenberg, seed 44 | CN | 1.007 | 0.935 | 0.924 | 62,284 | 38,949 |
| Schnakenberg, seed 44 | BDF2 | 1.178 | 1.086 | 1.051 | 41,330 | 33,352 |

- G* has the stages 20, 40 and 50. It is not the arm G of this study.
- **A small start without stages does not work.** From 5 straight to 50, Turing with CN took 2.03 times D0's time.
- **Compilation takes longer.** The first call of a run took 6.0 to 8.6 seconds with D0 and 11.1 to 15.5 with S5.
- **Hopf with BDF2, T = 50,** was repeated with the present branch in five pairs: 1.000 times D0's time (0.975 to 1.035). The 1.064 of PC-M9 is therefore not a general cost.

The seeds of the main part, Turing at 128², Hopf with BDF2 in stages, and the Brusselator with stages have not been looked at.

## 7. Price
Free hosted runners. Expected: 3 to 4.5 runner-hours. The ceiling is 5. If the price is above it, the main part is timed with two repeats, then Turing at 128² runs in one job.

**Not covered:** the GPU, `vmap`, float32, budgets above 50.
