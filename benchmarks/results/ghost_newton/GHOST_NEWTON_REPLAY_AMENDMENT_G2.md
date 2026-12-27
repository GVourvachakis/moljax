# Amendment G2 to the Newton-level ghost replay: the short run with the mean-field preconditioner

**Status.** To be registered before any run of its plan. The protocol, amendment G1 and all published results stay as they are.

## 1. Why
In the short run of §5, a right-hand side that is zero on the ghost rows (arm N3) gave more solver failures than core (N0) in all five realizations: 50 to 57 against 36 to 43. So the maintainer does not want it in core on this evidence. He asks to repeat the run with the mean-field preconditioner, for CN and BDF2: if the difference disappears, the change can go into a separate release.

## 2. Runs
- **As before:** Schnakenberg 64², seed 42, γ = 1000, rtol 1e-4, T = 2, the same initial state, first step and five realizations, and the arms N0 and N3.
- **New:** the preconditioner of `feature/mean-field-preconditioner` in the place of core's FFT one, and that branch's core.
- **Settings:** CN and BDF2 at restart 20, core's default and the setting of the first short run. CN also at restart 50, the setting recommended for this preconditioner.
- 2 arms × 3 settings × 5 realizations = 30 runs.

## 3. Measures
Per run: attempts, accepted steps, error rejections, solver failures, JVPs, Newton and Krylov iterations, the largest stored ghost value in magnitude at T, and the aligned distance between the end states of N0 and N3.

## 4. Decision
**The difference has disappeared** if, for each of the three settings, N3's largest number of solver failures over the realizations is at most N0's largest.

**Outcomes.**
- **It holds:** the change is proposed to the maintainer for a separate release, last in his order, together with its cost in JVPs.
- **It fails:** the change is not proposed.

This decides nothing about runs with the FFT preconditioner, where the first result stands.

**Reported without a verdict:** the ratio N3/N0 of the median JVPs, of the Newton iterations and of the Krylov iterations.

## 5. What has been seen
Exploratory runs of the branch's prototype, realizations 0 to 2:
- no solver failure in any of the 18 runs, and the same accepted and rejected steps in both arms;
- N3 needed 6 to 7% more JVPs in all three settings, at the same number of residual evaluations. A likely cause is the relative tolerance of GMRES. In N0 the ghost rows add to the norm that it refers to, so the interior is solved less accurately. **[not verified]**

So the difference in failures is expected to disappear, and the cost in JVPs to remain.

## 6. Price
One free hosted job, under one runner-hour.
