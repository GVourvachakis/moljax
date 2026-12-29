# PC-D2: can a few replayed steps choose the preconditioner before it is used?

**Status.** To be registered before any run. PC-D1's outcomes stand.

## 1. Question
PC-D1 showed that trial solves predict how many Krylov iterations a better preconditioner saves. Iterations are not time: a stronger preconditioner costs more to build. This study asks for the time, and for a choice among candidates that the package does not have.

**The use case.** One run with the present preconditioner exists. From a few of its step attempts, a user wants to know which candidate makes the next runs fastest, before any full run with it.

## 2. The candidates
| Name | Preconditioner | `max_krylov_iters` |
| --- | --- | ---: |
| F | FFT | 150 |
| M | mean-field | 50 |
| L4, L5, L6, L8 | mean-field, and the exact block on the modes with \|kx\| ≤ m and \|ky\| ≤ m, for m = 4, 5, 6, 8 | 50 |

- **The block.** I − c(DΔ + R′(x₀)) restricted to these modes: a dense real matrix with s(2m + 1)² unknowns for s fields, 242 for s = 2 and m = 5. It is inverted once per nonlinear solve, and only if c · max‖R′(x₀) − J̄‖_F > 10, where J̄ is the spatial mean of R′. Otherwise the solve uses mean-field alone.
- The threshold 10 is fixed for all problems and all m.
- `benchmarks/pc_d2_low_mode_block.py` (attached) implements it. It is study code. Nothing goes under `moljax/`.
- All candidates use the staged basis, `restart=5` and `grow_basis=True`, and core's error estimate.

## 3. Cells
| Problems | Grid | Methods | `newton_tol` |
| --- | --- | --- | ---: |
| Schnakenberg, rescaled Brusselator, three fields, Gierer–Meinhardt, Lengyel–Epstein, FitzHugh–Nagumo, as in PC-D1 | 64² | CN, BDF2 | 1e-8 |
| Schnakenberg, rescaled Brusselator, three fields, Gierer–Meinhardt, with the same equations and domain | 128² | CN | 1e-7 |
| Gray–Scott, Hopf, Turing, with PC-D1's horizons and first steps | 64² | CN | 1e-8 |

That is 19 cells: 16 stiff and 3 controls. `rtol` = 1e-4 and `atol` = 1e-6 everywhere, also in the controls. T = 100 and a first step of 0.01 in the stiff cells. **Seed 62 gives the forecast and seed 63 the truth.**

## 4. One cell, in this order, in one job on one runner
1. **Record.** One run of M with seed 62. For evenly spaced attempts, save the inputs of core's step functions: the state, the previous state, the time, the step and the previous step. Take the largest odd stride that leaves at least 30 attempts, starting at the middle of the first stride. Each attempt gives two solves, the step and the backward Euler step of the estimate.
2. **Replay.** Call core's `be_step`, `cn_step` or `bdf2_step` on the saved inputs with each candidate. A first pass gives the iterations and the convergence flags. Then the solves that converge with all six candidates run again in one compiled `lax.scan` per step function: one untimed pass, then five timed passes with `block_until_ready`, with the candidates in turn. t(X) is the median over the five passes of the time summed over the step functions.
3. **Forecast.** Ĝ(X) = t(M) / t(X), and Ĝ(M) = 1. The choice is the candidate with the largest Ĝ. A candidate that fails in more than 5% of the solves in which M converges cannot be chosen, because failed solves are not in the times. The failures are reported per candidate.
4. **Freeze.** Print the forecast, the choice and the SHA-256 of the forecast file to the log before step 5 starts.
5. **Truth.** Full runs with seed 63. One warm-up per candidate with the horizon T/1000 as a float, and then three timed runs per candidate, in an interleaved order. F gets one timed run in the 128² cells and in the Lengyel–Epstein cells. G(X) is the ratio of the median times of M and X.
6. **The same seed.** One timed full run per candidate with seed 62. It has no verdict. It separates the error of the replay from the change of the gain between two seeds. F is left out in the 128² cells and in the Lengyel–Epstein cells.

**Gates.**
- The replay with M must give the recorded Newton and Krylov iterations and the recorded convergence flag, in every solve. Otherwise the cell is not assessed.
- The timed runs must not compile. Use A1's compile counter.
- Every run must reach T.

## 5. Questions and limits
| | Question | Holds if |
| --- | --- | --- |
| Q1 | Does the replay predict the time? | \|Ĝ(X)/G(X) − 1\| ≤ 0.25 in at least 86 of the 95 pairs of a cell and a candidate other than M |
| Q2 | Does it choose well? | the full run of the chosen candidate takes at most 1.10 times the fastest one, in at least 17 of 19 cells |
| Q3 | Is the block worth a place in the package? | a block is chosen, and G of the chosen block is at least 1.20, in at least 8 of the 16 stiff cells |

An unassessed or incomplete cell counts against all three.

**What the outcomes mean.**
- **Q1 and Q2 hold:** the last step of the decision procedure is a replay of visited steps, and it gives time and not only iterations.
- **Q1 or Q2 fails:** the procedure stays with iterations, and the report shows which part of the time the replay misses.
- **Q3 holds:** the block gets a design note. It becomes a proposal only after the three pull requests that are agreed.
- **Q3 fails:** the block is closed as a negative result, and mean-field stays the recommendation.

**Reported without a verdict:**
- the measured gains with seed 62, and their distance from the forecast;
- the same forecast for Krylov iterations;
- the forecast from 5, 10 and 20 evenly spaced attempts of the recorded ones;
- the size m that is fastest at 64² and at 128²;
- the share of solves in which the block is built, and the time of one build;
- the time of the recording and of the replays, against one full run of M.

## 6. What has been seen
Exploratory, one CPU core, CN, rtol 1e-4, T = 100. At 64² the forecast and the truth use the same seed, 43. At 128² the forecast uses seed 44.

Time of mean-field divided by the time of the candidate, forecast / measured:

| Problem | Grid | F | L4 | L5 | L6 | L8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Schnakenberg | 64² | 0.31 / 0.28 | 1.47 / 1.37 | 1.62 / 1.51 | 1.37 / 1.33 | 0.60 / – |
| Gierer–Meinhardt | 64² | 0.43 / 0.41 | 1.26 / 1.29 | 1.25 / 1.27 | 1.14 / 1.21 | 0.65 / – |
| Rescaled Brusselator | 64² | 0.19 / 0.17 | 1.03 / 0.99 | 1.01 / 0.98 | 0.88 / 0.89 | 0.66 / – |
| Three fields | 64² | 0.18 / 0.17 | 1.06 / 1.01 | 1.07 / 1.09 | 0.94 / 0.95 | 0.52 / – |
| Schnakenberg, truth seed 44 | 128² | 0.32 / – | 1.49 / – | 1.86 / 1.84 | 2.12 / 2.11 | 1.71 / 1.70 |
| Schnakenberg, truth seed 43 | 128² | 0.32 / – | 1.49 / – | 1.86 / 1.65 | 2.12 / 1.78 | 1.71 / 1.34 |
| Rescaled Brusselator, truth seed 43 | 128² | 0.20 / – | 1.09 / – | 1.21 / 1.17 | 1.33 / 1.21 | 1.48 / 1.40 |

- **Same seed:** the errors are at most 14%, with a median of 4%. **Another seed:** at most 28%. On Schnakenberg at 128² the measured gain of L8 is 1.70 with seed 44 and 1.34 with seed 43, so the gain itself changes with the pattern. The limit of Q1 is therefore 25%, as in PC-D1.
- **The choice** was the fastest candidate in every row, or within 1% of it.
- The best size m grows with the grid, because the price of the block does not depend on the grid and the price of an iteration does.
- The block gained at most 9% on the two Brusselator problems at 64². So Q3 can fail.
- The replays gave the recorded counts in every solve, in six CN runs and in one BDF2 run.
- The 64² replays in the table timed single calls. Those at 128² used the compiled loop of §4, which gave the same forecast as single calls to within 4%.
- One build of the block takes 1.7 ms at m = 5 and 16 ms at m = 8 for two fields, and 4.6 ms and 49 ms for three.

## 7. Price
Free hosted runners, 19 jobs. Expected: 9 to 11 runner-hours. The ceiling is 14. If the price is above it, trim in this order: step 6, then one timed run of F in every stiff cell, then two timed runs instead of three for all candidates. If it is still above, HOLD.

**Not covered:** the GPU, where a dense inverse has another price; float32; grids above 128²; non-periodic boundaries; reuse of the block over several steps.
