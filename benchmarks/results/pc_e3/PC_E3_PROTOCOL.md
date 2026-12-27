# PC-E3: the estimate option in core, checked against PC-E2 and timed

**Status.** To be registered before any run.

## 1. Question
PC-E1 and PC-E2 measured the cheaper estimate in a study harness, and counted Jacobian–vector products (JVPs). The pull request offers it as `error_estimate="defect"` in `adaptive_integrate`.
- **a.** Does the option in core take the steps that PC-E2 measured?
- **b.** How much run time does it save at the same error?

## 2. Code
A run branch that merges `feature/defect-estimate`, after the correction of BDF2's first step, and `feature/mean-field-preconditioner`. Both arms call `adaptive_integrate` of that branch:
- **A:** `error_estimate="auxiliary"`, the default;
- **D:** `error_estimate="defect"`.

**Known differences from PC-E2's harness.** The mean-field Jacobian is taken at the Newton start value and not at yₙ. In PC-M7 this changed the JVPs by a factor of 0.978 to 1.003.

## 3. Cells
PC-E2's cases, with its initial data, first steps, horizons, tolerances and settings.

| Part | Problem | Methods | rtol of D | rtol of A |
| --- | --- | --- | --- | --- |
| Main | Schnakenberg 64², seeds 45 to 48, T = 2, mean-field, restart 50 | CN, BDF2 | the eight of PC-E2 | 1e-4, 1e-5, 1e-6 |
| Controls | Gray–Scott, Hopf and Turing 64², seed 42, FFT, restart 20 | CN, BDF2 | the five of PC-E2 | 1e-4, 1e-5, 1e-6 |

One job per seed and per control, so both arms of a case run on the same machine. 136 runs in all: 94 of D and 42 of A.

## 4. Part a: agreement
Each run is made once with counters, as in `benchmarks/benchmark_mean_field.py`. It is compared with the published run: D with `pc_e2.json`, A with `pc_e1.json`, realization 0.
- **Holds** if every run reaches T, its attempts and its accepted steps differ from the published ones by at most 1% or by one, whichever is larger, and its JVPs by at most 3%.
- **If it fails,** the option in core is not the measured method. The cause is found before the pull request opens.

## 5. Part b: run time
- Runs without callbacks. One warm-up compiles the program and is not counted. Then three repeats per run. In each repeat, all runs of a method are made once, in the order of the plan, and in the reverse order in the second repeat. The time ends at `jax.block_until_ready`.
- **The time ratio τ** is PC-E1's ρ with the median time in the place of the JVPs. The error ε is the published one of the same run. A case whose runs fail part a is not assessed.
- **Rule.** The option saves time if τ ≤ 1 in every assessed main case and τ ≤ 1.05 in every assessed control case, with at least 20 of the 24 main cases assessed and at least one case per control and method.
- **Outcomes.** If the rule holds, the pull request states the range of τ. If it does not, the pull request states the range and the cases that miss it, and claims no saving in time.

## 6. What has been seen
- Core's option, with the corrected first step, was run in eleven of the 94 cases of D: Gray–Scott at 3e-4, 1e-4 and 1e-5 and Schnakenberg seed 46 at 1e-3 and 1e-4, with both methods, and seed 46 at 1e-5 with BDF2. Attempts and accepted steps agree in all of them, and the JVPs to within seven.
- Before the correction, BDF2 used 14 to 125 more JVPs per run in the same cases, because the first step kept the auxiliary solve.
- ρ in PC-E2 was 0.346 to 0.624. No run time of the option has been measured.

## 7. Price
Free hosted runners. PC-E2 took about 2.3 runner-hours with its references, which are not needed here. Expected: 3 to 5. The ceiling is 6. If the price from two timed cells is above it, the third repeat of Hopf is dropped, then the second.
