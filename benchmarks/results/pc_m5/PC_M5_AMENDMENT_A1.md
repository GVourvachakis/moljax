# PC-M5: Amendment A1

**Status.** Amends `PC_M5_PROTOCOL.md` (SHA-256 `9aafbedf4c81e14648deebda789e8b9814c5c7fbcfcc21515ea5aaa077ddf1f3`) and its errata. Both stay as registered; where they differ from this text, this text governs.

**When it was written.** After the plan of `c13c72a` went on hold for cost, and before any registered PC-M5 run. No result on a confirmatory cell or on a control's mean-field arm has been seen.

## 1. What has been seen since the protocol
**A rehearsal of the committed code** on another machine: 64², seed 42, T = 100, against the pilot's seed-42 ladder. Seed 42 was already seen, and is not confirmatory.

| Method, rtol | Arm | Attempts | JVPs | Solver failures | Error in u at t\* = 0.25 / 0.5 / 1 / 2 |
| --- | --- | ---: | ---: | ---: | --- |
| BDF2 1e-4 | F1 | 2,488 | 635,616 | 975 | 2.339e-3 / 8.092e-4 / 1.889e-4 / 4.549e-5 |
| BDF2 1e-4 | M0 | 687 | 45,080 | 0 | 2.321e-3 / 8.239e-4 / 1.832e-4 / 4.391e-5 |
| BDF2 1e-4 | M1 | 687 | 36,510 | 0 | as M0 |
| BDF2 1e-4 | P1 | 687 | 42,048 | 0 | as M0 |
| CN 1e-4 | M0 | 1,260 | 376,238 | 326 | 6.555e-4 / 2.418e-4 / 5.167e-5 / 1.228e-5 |
| CN 1e-4 | M1 | 681 | 42,380 | 0 | as M0 |
| CN 1e-4 | P1 | 681 | 59,968 | 0 | as M0 |
| BDF2 1e-6 | M1 | 5,939 | 110,671 | 0 | 2.789e-5 / 1.074e-5 / 2.379e-6 / 5.603e-7 |
| BDF2 1e-6 | P1 | 5,939 | 116,212 | 0 | as M1 |
| CN 1e-6 | M0 | 6,673 | 635,634 | 418 | 7.147e-6 / 2.760e-6 / 6.080e-7 / 1.427e-7 |
| CN 1e-6 | M1 | 5,930 | 107,894 | 0 | as M0 |

For CN 1e-4, the sealed pilot has B at K1 at 1,341,118 JVPs and errors 6.602e-4 / 2.374e-4 / 5.337e-5 / 1.180e-5. At core's default restart, CN keeps budget failures with the mean-field inverse.

**Estimator E of S1-A2 with a constant mean-field block,** 64², seed 42, T = 100. The block came from the settled pattern, so these runs used knowledge of the later state.

| Cell | K0: attempts / JVPs / solver failures | K1: attempts / JVPs / solver failures | E with FFT in the pilot, K0 and K1 JVPs |
| --- | --- | --- | --- |
| CN 1e-4 | 706 / 32,678 / 1 | 705 / 21,412 / 0 | 1,165,056 and 447,716 |
| BDF2 1e-4 | 712 / 16,860 / 1 | 711 / 15,340 / 0 | 352,181 and 26,431 |
| CN 1e-6 | not run | 5,969 / 50,146 / 0 | 1,272,937 and 520,644 |
| BDF2 1e-6 | not run | 5,977 / 51,638 / 0 | 406,965 and 72,346 |

## 2. Added arms: E with the mean-field inverse
| Arm | Preconditioner | NK setting | Error estimate |
| --- | --- | --- | --- |
| X0 | mean-field, as M0 | K0, core's default | E (S1-A2 §1) |
| X1 | mean-field, as M1 | K1 | E |

- **Why.** The pilot shows that E removes the auxiliary solve and its failures, and that CN's primary solve still fails. The mean-field inverse addresses the primary solve. The question for the maintainer is about the two together, at core's default setting.
- The block J̄ is the one of the protocol's §2, at yₙ. The logged F_h and F_m of S1-A2 keep the FFT diffusion inverse, so that they mean the same as in Stage 1.
- **Cells:** X0 and X1 on every 64² confirmatory cell and on the 128² cells at `newton_tol` 1e-7; X0 on every control.
- **Their verdicts** are 1–4 of the protocol's §5 as amended here, with X0 in the place of M1 and M0, and F1 or FFT K0 as the baseline. X1 is descriptive.
- **Their decision is separate:** if 1–4 hold for X0, the design note proposes E and the mean-field option together at the default setting. The decision on M1 is unchanged and does not depend on X0.

## 3. The inverse in closed form
The committed inverse builds each mode with a batched SVD and a batched solve. At 64² that took 1.39 ms per build on the check machine, and each attempt with two solves builds twice. A closed form took 0.04 ms. A control's attempt costs only a few milliseconds, so verdict 4 would have measured the build and not the method.

- For a 2×2 block [[a, b], [c, d]]: the inverse is the adjugate divided by det = ad − bc. The larger singular value comes from the squared Frobenius norm and the determinant, and the smaller is |det| divided by the larger.
- The guard of PC-M1 A1.2 keeps its rule and its threshold.
- **Test:** the closed form agrees with the committed one to 1e-12, relative to the largest entry, over the visited steps at both grids, and both pick the same fallback modes on a constructed singular case.

This changes no arm in exact arithmetic.

## 4. Accuracy
- **The tolerance.** Verdict 3 uses S1-A1 §2.2's registered values, 1.21 at t\* ≤ 1 and 1.38 at t\* = 2, in place of 1.1. Reason: rounding alone spread this error by a factor of up to 1.162 at t\* = 2 across 31 realizations, so 1.1 could fail two equal methods. S1-A1 fixed these values before any run of E or of the mean-field inverse in the driver.
  - Disclosed: in the runs of §1, E with the mean-field block has errors up to 1.13 times those of FFT at K1, which 1.1 would have failed. M1 has at most 1.05 times.
- **Reference-valid points.** A point counts only if it passes S1-A1 §2.1, or S1-A3 §2 at (64², 43). The committed code did not check this. Verdict 3 holds if no reference-valid point fails and every cell it covers has at least one. A cell with none makes verdict 3 "not assessed", and the decision then says so.
- **Seed 43** uses the ladder of S1-A3 §2, with L10 as its target.

## 5. Time on the controls
- One instrumented run per arm is too noisy, and it includes the logging callbacks.
- **Verdict 4's time** is the median of three runs of the compiled program without callbacks, after one warm-up run that includes compilation, with the arms alternating in one process. The attempts and JVPs come from the instrumented run.

## 6. Prices
- **The controls** are priced from PC-M2's measured trajectories on the same systems, sizes, methods and tolerances (`trajectories.csv` at `456fc1b`, `dt_max` tier D1), not from a Schnakenberg proxy. In total they took 865 s for one FFT K0 pass over the twelve cells. PC-M2 ran Gray–Scott to T = 10,000 and Hopf and Turing to the horizons used here, so this overprices Gray–Scott.
- **X0 and X1** are priced at the counts of §1 where they exist, and at M1's otherwise.
- **The ceiling** of 12 runner-hours and the trim order stay. The expected total is about 11.6, with nothing trimmed.
- If the regenerated plan fits the ceiling, it is frozen and may launch. If not, the registered trims apply; if it still does not fit, HOLD.
