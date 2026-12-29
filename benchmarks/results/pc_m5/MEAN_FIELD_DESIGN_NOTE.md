# Design note: a state-aware mean-field preconditioner for the implicit driver

**Status.** A proposal for review. Nothing under `moljax/` has changed. The evidence is PC-M5 (protocol, amendments A1 and A2, results in `a1/` and `a2/`). Its registered decision for this option is positive.

## 1. The problem
On stiff Schnakenberg (γ = 1000, 64²), core's adaptive CN and BDF2 driver loses a large part of its attempts to solver failures. The FFT preconditioner inverts the diffusion part only. When a GMRES solve misses its budget of iterations, the whole attempt is lost and the step is cut. At core's default settings, seeds 43 and 44 took between 3.4 and 4.4 million Jacobian–vector products (JVPs) to reach T = 100.

## 2. The preconditioner
For each Fourier mode k, apply the inverse of I − c·(λ_k·D + J̄):
- c is the implicit step of the solve: h for backward Euler, h/2 for CN, h/α₀ for BDF2;
- J̄ is the spatial mean of the pointwise reaction Jacobian at yₙ. It costs one reaction JVP per species, once per attempt;
- for two species the 2×2 inverse is in closed form. A nearly singular block falls back to the diffusion inverse. No fallback occurred;
- with J̄ = 0 it is the present FFT preconditioner.

**Prior work.** The spatial mean is T. Chan's optimal circulant approximation, applied block by block ([Chan 1988](https://doi.org/10.1137/0909051)). `benchmarks/rd_steppers.py` already has a fixed-step version, with the Jacobian at the mean state. That variant (P1) also works here, with 1.02 to 1.44 times the JVPs.

## 3. Evidence
Schnakenberg, T = 100, both arms at restart 50. The seeds 43 and 44 were not used in the design. The new option ran in five rounding realizations; the table gives its largest counts. The one failure on seed 43 is the very first attempt, at h = 0.01 from t = 0.

| Grid, `newton_tol` | Seed | Method, rtol | FFT: JVPs / solver failures | Mean-field: JVPs / solver failures | Factor |
| --- | --- | --- | --- | --- | --- |
| 64², 1e-8 | 43 | CN 1e-4 | 1,144,377 / 825 | 41,122 / 1 | 27.8 |
| 64², 1e-8 | 43 | CN 1e-6 | 974,449 / 701 | 109,767 / 1 | 8.9 |
| 64², 1e-8 | 43 | BDF2 1e-4 | 427,200 / 621 | 35,835 / 1 | 11.9 |
| 64², 1e-8 | 43 | BDF2 1e-6 | 515,009 / 602 | 113,438 / 1 | 4.5 |
| 64², 1e-8 | 44 | CN 1e-4 | 1,040,145 / 871 | 38,911 / 0 | 26.7 |
| 64², 1e-8 | 44 | CN 1e-6 | 1,250,808 / 945 | 95,212 / 0 | 13.1 |
| 64², 1e-8 | 44 | BDF2 1e-4 | 374,453 / 583 | 33,452 / 0 | 11.2 |
| 64², 1e-8 | 44 | BDF2 1e-6 | 448,491 / 530 | 95,775 / 0 | 4.7 |
| 128², 1e-7 | 43 | CN 1e-4 | 784,104 / 596 | 35,191 / 0 | 22.3 |
| 128², 1e-7 | 43 | BDF2 1e-4 | 292,557 / 400 | 33,922 / 0 | 8.6 |

- **Against core's default** (FFT, restart 20), the new option uses 33 to 112 times fewer JVPs in the 64² cells. This comparison is descriptive.
- **Accuracy.** Its error is at most 1.16 times that of FFT at every registered time.
- **Controls, at restart 20.** On Gray–Scott and the Brusselator Hopf case the JVPs are the same to 0.5%. On the Turing case they fall to 0.58–0.85. Median run times are 0.55 to 0.99 of FFT's.
- **Cost per application** is close to that of the FFT preconditioner. The ratio of the median times is 0.65 to 1.09 in the Schnakenberg cells and 0.72 to 1.22 on the controls.
- **With a cheaper error estimate.** PC-E1 ran this option on four further seeds, to T = 2, with the present estimate and with one that needs no auxiliary solve. The cheaper estimate needed 0.35 to 0.63 of the JVPs at the same error ([results](https://github.com/GVourvachakis/moljax/blob/experiment/mean-field-driver/benchmarks/results/pc_e1/results/PC_E1_RESULTS.md)). PC-M5's rule had rejected this pair, because it compares errors at equal tolerance and at single times. PC-E1 compares the work at equal error.

## 4. What it needs from core
1. **The state in the preconditioner's context.** `PrecondContext` already accepts extra fields. `newton_krylov_solve` would take one more optional argument, and the BE, CN and BDF2 steps would pass yₙ.
2. **An optional `prepare(context)`,** called once per solve, outside the Krylov loop. It returns the object whose `apply` is then used. A preconditioner without it works as today. Without this step, the blocks would be rebuilt at every Krylov iteration.
3. **The preconditioner itself,** for periodic grids and any number of species. DST and DCT versions can follow.

Defaults do not change. Tests would show that existing preconditioners give bitwise the same results, that J̄ = 0 gives the FFT preconditioner, and that a homogeneous state is solved in one iteration.

## 5. Limits
- **CN needs restart 50.** At core's default restart of 20, CN had up to 421 solver failures in a run, and the count depends on rounding. BDF2 had at most one.
- **128² needs `newton_tol` 1e-7 in float64.** At 1e-8, 425 to 426 attempts fail with residuals within ten times the tolerance, which is the rounding level there. The FFT preconditioner has such failures too.
- **Schnakenberg is the only problem here where it saves much.** The other two are not limited by the solver.
- **An earlier study (PC-M1) closed negative.** It counted iterations per solve against a fixed threshold. The driver's cost depends on whether a solve fits its budget, which that study did not measure.
- **Not tested:** 128² at rtol 1e-6, non-periodic boundaries, float32, GPU timings, more than two species.

## 6. Questions
1. Are the two changes to core, the state and `prepare`, acceptable?
2. Should the preconditioner start in `moljax/core/` or in `moljax/experimental/`?
3. Should the documentation recommend restart 50 for CN with it, or should core's default restart be reconsidered?

## 7. Decisions and further evidence

27 December 2026.

The preconditioner starts in `moljax/experimental`. Core supplies the Newton start state as `context.state` and calls an optional `prepare(context)` once per solve.

The x₀/yₙ JVP ratio ranged from 0.978757 to 1.00209 over 20 cells. x₀ completed 20 cells and had 12 solver failures in total, against 12 with yₙ. The registered x₀ rule held. The ratio closest to 1.02 was 1.00209 in Schnakenberg, seed 43, CN at rtol 1e-4.

### Time and work

The timings exclude compilation. Gains divide FFT by mean-field for the same cell.

| Grid | Seed | Method | rtol | FFT JVPs | Mean-field JVPs | JVP gain | FFT seconds | Mean-field seconds | Time gain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 64² | 43 | CN | 1e-4 | 1,144,377 | 41,188 | 27.78× | 768 (765.1–770.8) | 26.09 (26.05–26.13) | 29.44× |
| 64² | 43 | CN | 1e-6 | 974,449 | 109,957 | 8.862× | 578.6 (575.9–578.9) | 62.98 (62.01–63.3) | 9.187× |
| 64² | 43 | BDF2 | 1e-4 | 427,200 | 35,661 | 11.98× | 128.5 (128.4–128.6) | 10.33 (10.02–10.35) | 12.45× |
| 64² | 43 | BDF2 | 1e-6 | 515,009 | 113,264 | 4.547× | 130.4 (129.1–137.6) | 27.02 (26.3–27.83) | 4.827× |
| 64² | 44 | CN | 1e-4 | 1,040,145 | 38,656 | 26.91× | 622 (621.8–623.3) | 22.14 (22.13–22.18) | 28.09× |
| 64² | 44 | CN | 1e-6 | 1,249,429 | 95,241 | 13.12× | 374.9 (374.6–375.2) | 28.33 (28.19–28.62) | 13.23× |
| 64² | 44 | BDF2 | 1e-4 | 429,567 | 33,281 | 12.91× | 177.4 (177–177.8) | 13.15 (12.91–13.16) | 13.48× |
| 64² | 44 | BDF2 | 1e-6 | 550,043 | 95,739 | 5.745× | 329.9 (326.3–330.4) | 55.14 (55.13–55.21) | 5.982× |
| 128² | 43 | CN | 1e-4 | 784,104 | 34,806 | 22.53× | 694.5 (693.4–696.3) | 30.8 (30.75–30.8) | 22.55× |
| 128² | 43 | BDF2 | 1e-4 | 635,784 | 34,005 | 18.7× | 658.3 (655.6–666.4) | 35.58 (35.43–36.03) | 18.5× |

### End states at T = 100

The largest relative ∞-norm distance between preconditioners over the two fields was 2.363e-05 before alignment and 2.423e-10 after it. For scale, the largest aligned distance between FFT at rtol 1e-4 and 1e-6 on the 64² grid was 4.659e-10.

The relative distances and the interior right-hand-side ∞-norms are given in u / v order.

| Grid | Seed | Method | rtol | Raw distance | Aligned distance | FFT interior RHS ∞ | Mean-field interior RHS ∞ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 64² | 43 | CN | 1e-4 | 5.764e-09 / 2.706e-09 | 2.218e-10 / 2.423e-10 | 5.881e-07 / 5.094e-06 | 5.003e-06 / 7.048e-06 |
| 64² | 43 | CN | 1e-6 | 3.439e-09 / 1.581e-09 | 1.269e-12 / 4.471e-12 | 3.14e-08 / 1.11e-07 | 2.712e-08 / 2.447e-07 |
| 64² | 43 | BDF2 | 1e-4 | 1.139e-09 / 5.221e-10 | 9.812e-14 / 4.549e-14 | 7.265e-11 / 2.019e-10 | 5.844e-11 / 4.882e-10 |
| 64² | 43 | BDF2 | 1e-6 | 1.127e-08 / 5.179e-09 | 6.929e-13 / 4.332e-13 | 1.6e-09 / 5.752e-09 | 8.822e-11 / 5.425e-10 |
| 64² | 44 | CN | 1e-4 | 8.969e-09 / 4.34e-09 | 4.339e-13 / 7.237e-13 | 8.304e-09 / 9.795e-08 | 8.165e-10 / 3.079e-09 |
| 64² | 44 | CN | 1e-6 | 3.584e-09 / 1.646e-09 | 8.404e-13 / 1.601e-11 | 9.722e-09 / 2.142e-08 | 2.55e-07 / 1.438e-06 |
| 64² | 44 | BDF2 | 1e-4 | 3.142e-09 / 1.44e-09 | 4.042e-12 / 1.985e-12 | 1.115e-09 / 1.612e-09 | 5.321e-11 / 4.583e-10 |
| 64² | 44 | BDF2 | 1e-6 | 2.377e-08 / 1.089e-08 | 9.565e-13 / 4.993e-13 | 3.206e-10 / 1.253e-09 | 3.683e-11 / 2.823e-10 |
| 128² | 43 | CN | 1e-4 | 6.804e-07 / 3.127e-07 | 2.491e-12 / 1.513e-11 | 9.686e-08 / 3.074e-05 | 8.775e-08 / 2.819e-05 |
| 128² | 43 | BDF2 | 1e-4 | 2.363e-05 / 1.085e-05 | 3.331e-12 / 1.776e-12 | 8.681e-10 / 8.877e-10 | 2.315e-10 / 1.528e-09 |

[PC-M7 results and FFT tolerance scale](https://github.com/GVourvachakis/moljax/blob/experiment/mean-field-driver/benchmarks/results/pc_m7/PC_M7_RESULTS.md)

With this preconditioner, use restart 50 for CN. Core's default remains restart 20. Before moving the preconditioner into core, test it on a second problem in which the solver limits the step.

### Cross-host FFT counts

PC-M5 and PC-M7 gave the same FFT JVP count in 6 of 10 matched cells. The other cells give the observed variation across runs on different hosts.

| Grid | Seed | Method | rtol | PC-M5 FFT JVPs | PC-M7 FFT JVPs |
| --- | --- | --- | --- | --- | --- |
| 64² | 43 | CN | 1e-4 | 1144377 | 1144377 |
| 64² | 43 | CN | 1e-6 | 974449 | 974449 |
| 64² | 43 | BDF2 | 1e-4 | 427200 | 427200 |
| 64² | 43 | BDF2 | 1e-6 | 515009 | 515009 |
| 64² | 44 | CN | 1e-4 | 1040145 | 1040145 |
| 64² | 44 | CN | 1e-6 | 1250808 | 1249429 |
| 64² | 44 | BDF2 | 1e-4 | 374453 | 429567 |
| 64² | 44 | BDF2 | 1e-6 | 448491 | 550043 |
| 128² | 43 | CN | 1e-4 | 784104 | 784104 |
| 128² | 43 | BDF2 | 1e-4 | 292557 | 635784 |

### A second solver-limited problem

PC-M8's rescaled periodic Brusselator met all three registered conditions. At rtol 1e-4, FFT's solver failures accounted for 45.6 to 49.4% of attempts. With mean-field and restart 50, all eight runs reached T = 100 and at most 0.21% of their attempts failed at a solve. At rtol 1e-4, FFT used 49.3 to 84.3 times as many JVPs. The largest aligned relative end-state distance was 1.92e-11. A problem with three fields in which the solver limits the step remains open.

[PC-M8 results](https://github.com/GVourvachakis/moljax/blob/experiment/mean-field-driver/benchmarks/results/pc_m8/PC_M8_RESULTS.md)

### Dependence on the integration horizon

In an unregistered count on Schnakenberg at 64², seed 43 and rtol 1e-4, the FFT-to-mean-field JVP gain was 1.7 for both methods at T = 2. At T = 10 it was 4.8 for CN and 2.3 for BDF2, and at T = 30 it was 10.6 and 4.3. The corresponding PC-M7 gains at T = 100 were 27.8 and 12.0. The number of FFT solver failures also increased with the horizon. These counts describe the progression into a steady pattern for one seed.

[Horizon counts](https://github.com/GVourvachakis/moljax/blob/experiment/mean-field-driver/benchmarks/results/pc_m7/HORIZON_RESULTS.md)

### A solver-limited problem with three fields

PC-M10 met all three registered conditions on the extended periodic Brusselator. At T = 100 and rtol 1e-4, FFT lost 46.7 to 50.0% of attempts to solver failures and used 45.9 to 113.4 times the JVPs of mean-field. All four mean-field runs finished, with one solver failure per run. After a common translation of all three fields, the largest relative maximum-norm end-state difference was 7.294e-9.

At seed 43, the callback-free CN run took 1,578 seconds with FFT and a median of 19.37 seconds with mean-field. For BDF2 the corresponding times were 730.8 and 16.98 seconds. These results establish the gain for this three-field, solver-limited problem.

[PC-M10 results](https://github.com/GVourvachakis/moljax/blob/experiment/mean-field-driver/benchmarks/results/pc_m10/PC_M10_RESULTS.md)

## The Krylov budget

The earlier stiff-problem comparisons gave FFT too small a Krylov budget. In PC-P0,
the 71 failing systems needed 43 to 76 unrestarted iterations, with 61 requiring
more than 50. PC-M3's budget of 150 split the work into three cycles of 50.
[PC-P0 attribution](https://github.com/GVourvachakis/moljax/blob/experiment/pc-p0-krylov-flags/benchmarks/results/pc_p0/attribution/attribution.json)

PC-M12 used one FFT cycle of up to 150 iterations. FFT finished all 22 stiff cells at a budget of 150. The largest solver-failure rate was 1 in 497 attempts (0.201%).
The FFT-to-mean-field JVP ratios with mean-field at budget 50 were Schnakenberg 1.41 to 1.80, the two-field Brusselator 1.43 to 2.22, the three-field Brusselator 2.21 to 2.73.
Using the better of budgets 50 and 150 for mean-field, 22 of 22
stiff cells met the work condition.

The first timed repeat compiled a new signature because the end-time argument type
differed from the warm-up. Excluding that repeat leaves too few timed runs for the
registered timing verdicts. The warm times in the report are descriptive.
[PC-M12 results](../pc_m12/PC_M12_RESULTS.md)

The A1 timing repeat had 22 of 22 stiff cells meet V3, with 20 required. The F150-to-M50 time ratios were 2.48 to 5.22 on Schnakenberg, 2.52 to 4.38 on the two-field Brusselator, 3.75 to 5.82 on the three-field Brusselator. On the additional two-field Brusselator cell, seed 47 with CN, M150 used 0.753 times M50's JVPs and 1.38 times its time. [A1 timing results](../pc_m12/PC_M12_A1_RESULTS.md)
