# PC-M9: the growing GMRES basis as an option in core

**Status.** To be registered before any run.

## 1. Question
PC-M6 and the GPU study measured the growing basis in a study harness. `feature/growing-basis` offers it as `NKParams(grow_basis=True)`.
- **a.** Does the option in core do the work of restart 50 where a long basis is needed, and the work of restart 20 where it is not?
- **b.** Does it cost run time on the problems that do not need it?

## 2. Code
A run branch that merges `feature/mean-field-preconditioner` and `feature/growing-basis`, after the clean-up of its changelog. The arms differ only in `NKParams`:

| Arm | `restart` | `grow_basis` |
| --- | ---: | --- |
| D0 | 20 | False, core's default |
| D1 | 50 | False |
| G | 20 | True |

`max_krylov_iters` is 50, core's default, in all of them.

## 3. Cells
**Main part,** mean-field preconditioner, 64², T = 100, first step 0.01, `newton_tol` 1e-8, atol = 0.01 rtol, CN and BDF2, rtol 1e-4 and 1e-6:
- Schnakenberg, γ = 1000, seeds 47 and 48;
- the Brusselator of PC-M8, seeds 45 and 46.

**Controls,** FFT preconditioner, with the settings of PC-M6: Gray–Scott, Hopf and Turing, 64², seed 42, rtol 1e-4, CN and BDF2.

That is 16 main cells and 6 controls. One job holds one problem, seed and method, so all arms of a cell run on the same machine.

## 4. Measurements
- **Counts:** each run once with counters, by `counted` of `benchmarks/benchmark_mean_field.py`.
- **Times** without callbacks: one warm-up per arm that is not counted, then repeats in the order D0, D1, G and reversed in every second repeat. Five repeats in the main part, nine in the controls. The time ends at `jax.block_until_ready`, and the median is used.

## 5. Decision
1. **Work where a long basis is needed.** In all 16 main cells, G reaches T, has at most one more solver failure than D1, and needs at most 1.05 times D1's Jacobian–vector products (JVPs).
2. **Work where it is not.** In all 6 controls, G's JVPs, attempts and accepted steps differ from D0's by at most 1%, or by one, whichever is larger. The two arms are separate programs, so rounding may differ in the last bits.
3. **Time.** G takes at most 1.05 times D0's time in each control, and at most 1.05 times D1's time in each main cell.

**Outcomes.**
- **All hold:** the option is ready for a pull request, with its table of counts and times.
- **1 or 2 fails:** the option in core is not the measured method. The cause is found before any pull request.
- **Only 3 fails:** the pull request states the cells that miss the limit and their ratios. It does not claim that the option is free of cost.
- A cell with a missing or incomplete run is not assessed, and its condition does not hold.

**Reported without a verdict:** D0 against G in the main part, D1 against D0 in the controls, and the end-state distance between G and D1.

## 6. What has been seen
- **PC-M6,** with the harness: G used D1's JVPs in all 24 Schnakenberg runs and D0's in the six controls, and took 0.98 to 1.03 times D0's time on them, medians of five.
- **PC-M8:** restart 20 needs 1.03 to 2.20 times the JVPs of restart 50 with the mean-field preconditioner on the Brusselator. The largest ratios are with CN on seed 43.
- **The option in core,** exploratory, Schnakenberg seed 44, rtol 1e-4, T = 100. CN: 38,937 JVPs for G and for D1, with the same end state bit for bit, and 62,284 for D0. BDF2: 33,192 for G, 33,281 for D1 and 41,330 for D0.

The seeds above have not been used at T = 100 with a growing basis.

## 7. Price
Free hosted runners. A main run takes 13 to 35 seconds without callbacks. Expected: 3 to 4 runner-hours. The ceiling is 5. If the price is above it, the main part is timed with three repeats.

**Not covered:** the GPU, `vmap`, float32, other start sizes and budgets.
