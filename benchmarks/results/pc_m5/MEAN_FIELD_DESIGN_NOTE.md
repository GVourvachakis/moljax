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
