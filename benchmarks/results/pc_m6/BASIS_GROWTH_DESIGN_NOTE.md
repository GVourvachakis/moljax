# Design note: let the GMRES basis grow instead of restarting

**Status.** A proposal for review. Nothing under `moljax/` has changed. It follows row 3 of the GPU study's decision table ("worth offering") and answers the request for a note on it.

**Names.** D0 is core's default (restart 20, budget 50). D1 is restart 50. G starts at 20 vectors and grows to 50 when it has to. The studies call G "solver E". This note does not, because E is now also the name of a step estimate.

## 1. The problem
- **On stiff Schnakenberg, a restart costs the solve.** With the FFT preconditioner, cycles of 20 stall. D1 needs 0.117 to 0.292 of D0's Jacobian–vector products (JVPs).
- **Elsewhere, a large restart costs time.** `_gmres_cycle` works on its whole allocated basis in every iteration, also when the solve stops early. On the laptop CPU, D1 took 1.42 to 1.58 times D0's time on Gray–Scott, Hopf and Turing, with the same steps.
- **Today the user must know which case applies.** The documentation of `create_schnakenberg_periodic_fft` recommends restart 50 for that model only.

## 2. The solver
1. Run core's cycle with 20 vectors.
2. If it ends without reaching the tolerance and budget remains, copy the basis, the Hessenberg matrix, the rotations and the residual vector into arrays of size 50.
3. Continue the same Arnoldi iteration. Do not restart.

- **In exact arithmetic this is D1,** one cycle of restart 50. A solve that ends within 20 iterations is exactly D0's.
- **The budget becomes exact.** Core rounds 50 up to three cycles, so up to 60 iterations. G stops at 50.
- **Prior practice.** PETSc's GMRES also allocates its basis in pieces as it needs them ([KSPGMRESSetPreAllocateVectors](https://petsc.org/main/manualpages/KSP/KSPGMRESSetPreAllocateVectors/)). JAX needs fixed shapes, so here there is one growth step.

## 3. Evidence on the CPU
**Counts** (moljax 1.3.2, seed 42, rtol 1e-4, one hosted runner per configuration). G has the same counts and the same final state, bit for bit, as D1 in all ten configurations. On Gray–Scott and Hopf it never grew. On Turing it grew in 74 to 85 of about 1,300 to 1,450 cycles.

**Times on the laptop CPU,** medians of five interleaved runs at 64²:

| Control | D1 / D0 | G / D0 |
| --- | ---: | ---: |
| Gray–Scott | 1.461 | 1.026 |
| Hopf | 1.416 | 0.994 |
| Turing | 1.575 | 1.033 |

**The registered decision on the CPU was negative.** On Schnakenberg, G had to take at most 1.05 times D1's time. For BDF2 it took 0.947. For CN it took 1.213, because rounding sent the two runs along different step sequences, and G's had 22% more attempts. The time per attempt was 156.3 ms for G and 157.5 ms for D1.

## 4. Evidence on the GPU
RTX 5060, five seeds, wall-time ratios, medians with the range over seeds.

| Configuration | D1 / D0 | G / D1 | G / D0 |
| --- | --- | --- | --- |
| Schnakenberg 64², CN | 0.329 (seed 42) | 1.007 (0.863–1.147) | |
| Schnakenberg 64², BDF2 | 0.163 (seed 42) | 0.871 (0.847–0.934) | |
| Schnakenberg 128², CN | 0.216 (seed 42) | 0.919 (0.780–1.021) | |
| Schnakenberg 128², BDF2 | 0.180 (seed 42) | 0.941 (0.936–0.978) | |
| Gray–Scott 64², CN | 0.865 (0.780–0.949) | | 0.834 (0.770–1.093) |
| Hopf 64², CN | 1.004 (0.936–1.111) | | 1.014 (0.944–1.114) |
| Turing 64², CN | 1.044 (0.954–1.328) | | 1.010 (0.820–1.174) |
| Gray–Scott 128², CN | 1.139 (1.108–1.211) | | 1.036 (0.905–1.057) |
| Hopf 128², CN | 1.107 (1.092–1.138) | | 0.989 (0.978–1.014) |
| Turing 128², CN | 1.106 (1.006–1.182) | | 1.012 (0.928–1.087) |

**What this does and does not show.**
- **At 128², D1 costs about 11 to 14% on the controls,** and G does not. At 64², no cost is visible above the noise.
- **The margin is thin.** Five of the six controls pass the 1.05 limit with four of five seeds, the minimum. With another repeat of seed 42, two of them would fail. On three of those five, G and D0 did the same work, so noise is the likely cause.
- **On Schnakenberg, G and D1 did different work on all 20 pairs.** Runs on this GPU are not reproducible bit for bit.
- **The microbenchmarks do not confirm the cost of D1.** Their ratio is not stable.

## 5. With the mean-field preconditioner
[PC-M6](https://github.com/GVourvachakis/moljax/blob/experiment/mean-field-driver/benchmarks/results/pc_m6/results/PC_M6_RESULTS.md) was registered to test this. It ran Schnakenberg 64² on two seeds that were new at T = 100, with CN and BDF2, at rtol 1e-4 and 1e-6, in three rounding realizations, and the three controls. All three conditions hold.
- **Failures.** No step attempt of G failed with its Krylov budget exhausted. 460 attempts of D0 did, all with CN at rtol 1e-4.
- **Work.** G used exactly D1's JVPs in all 24 Schnakenberg runs, and D0's in all six controls, where it never grew and ended in the same state bit for bit.
- **Time on the controls** (one hosted CPU per control, medians of five repeats): D1 took 1.33 to 1.56 times D0's time, G 0.98 to 1.03 times.

## 6. What it needs from core
1. **One field,** `NKParams.grow_basis = False`. With it, `restart` is the starting size and `max_krylov_iters` the final one.
2. **`_gmres_cycle` split into two parts:** a segment that can continue from a given state, and the final triangular solve. The arithmetic does not change.

**Defaults do not change.** Tests would show that the default lowers to the same program, that G equals D0 bit for bit when it does not grow, and that it agrees with D1 to rounding when it does.

## 7. Limits
- **Under `vmap`, the growth step saves nothing:** JAX then evaluates both branches of the condition for every member.
- **Memory.** A grown cycle holds a second basis of 51 vectors. At 128², with two fields in float64, that is about 14 MB. The peak in the GPU study was 152 MB.
- **It does not repair a weak preconditioner.** With FFT at restart 50, Schnakenberg keeps several hundred solver failures per run. The mean-field preconditioner removes nearly all of them, but with CN it needs restart 50 (`MEAN_FIELD_DESIGN_NOTE.md`, §5). G gives it that without a setting (§5).
- **Not tested:** other start sizes, budgets above 50, float32, non-periodic boundaries.

## 8. Questions
1. Is an option in `NKParams` acceptable, with the present behaviour as the default?
2. If so, would you want more repeats of the short 64² controls on your GPU first? They decide whether the 1.05 limit holds with a margin.
3. If the mean-field option goes in, should it switch the growth on by itself, or leave it to the user?

## 9. The option in core and PC-M9

The option is available on the fork branch `feature/growing-basis` as `NKParams(grow_basis=True)`. The first segment starts at `restart`, and the same Arnoldi factorisation is extended as needed up to the exact iteration budget. The PC-M9 lowering check matched default BE, CN and BDF2 to upstream main.

PC-M9 met both registered work conditions. G completed all 16 main cells, used 0.9923 to 1.0022 times D1's JVPs and had no additional solver failures. In the six FFT controls, attempts and acceptances agreed with D0. The largest JVP difference was 69, within the 1% allowance.

The time condition failed in one cell. The main G/D1 time ratios were 0.3975 to 0.7275. The control G/D0 ratios were 0.9912 to 1.0639. Hopf BDF2 had the largest control ratio, 1.06386 against the registered limit of 1.05. These measurements support the work claim and quantify the measured overhead on that control.

Across the 16 main cells, the G/D0 median time ratio was 0.112 to 1.277, rounded outward. G was more than 5% slower in two cells, both rescaled Brusselator seed 46 with BDF2. The seed-45 BDF2 cell at rtol 1e-4 was also 0.34% slower.

| rtol | Restart 20 seconds | G seconds | G / restart 20 time | Restart 20 JVPs | G JVPs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1e-4 | 8.12071 | 10.36276 | 1.276090 | 43,514 | 39,068 |
| 1e-6 | 26.85068 | 28.58802 | 1.064703 | 127,577 | 123,565 |

[PC-M9 results](https://github.com/GVourvachakis/moljax/blob/experiment/mean-field-driver/benchmarks/results/pc_m9/PC_M9_RESULTS.md)

## 10. Doubling in stages and PC-M11

The option on the fork branch `feature/growing-basis` now doubles the same Arnoldi basis as needed up to the exact iteration budget. With a budget of 50, S10 uses sizes 10, 20, 40 and 50, and S5 uses 5, 10, 20, 40 and 50. Default BE, CN, BDF2 and RK4 lowerings matched upstream main.

Both staged arms held all four registered conditions, and each met the control gain threshold in all eight cells. Their geometric mean time ratios to default restart 20 were 0.65546 for S10 and 0.62563 for S5. PC-M11 therefore recommends a start size of 5 at a budget of 50.

S5's ratios to restart 20 were 0.1196 to 0.8822 in the main part and 0.7446 to 0.8762 in the controls, rounded outward. In the main part, the ratios to restart 50 were 0.4324 to 0.7068, and the ratios to single-jump G were 0.7835 to 0.9004. The cells used Schnakenberg and the rescaled Brusselator with mean-field preconditioning, and the FFT controls used Gray–Scott, Hopf and Turing.

The first-call cost depends on how much integration work is saved on that call. In the eight main jobs, S5 repaid the first-call cost within one to five equal-horizon calls. In the control jobs, it took one to 146, with the largest count on a Gray–Scott BDF2 runner at T = 1. The tables give each processor, its paired time ratios, and the first-call and repayment measurements. Under the registered trim, the two 128² Turing cells shared one job.

[PC-M11 results](https://github.com/GVourvachakis/moljax/blob/experiment/mean-field-driver/benchmarks/results/pc_m11/PC_M11_RESULTS.md)

## Budget 150 with a staged FFT basis

PC-M12 A1's V4 held in 6 of 6 controls, with 6 required.
Among the controls meeting the timing gate, the staged-to-default ratios were 0.995 to 1.000 in JVPs
and 0.78 to 0.88 in time. The comparison used an initial basis of five and a budget of 150.
[A1 timing results](../pc_m12/PC_M12_A1_RESULTS.md)
