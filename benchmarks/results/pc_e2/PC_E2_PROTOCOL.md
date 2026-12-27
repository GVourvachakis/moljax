# PC-E2: the defect form in control, on the cases of PC-E1

**Status.** Version 2, to be registered before any run. It replaces the draft of 27 December, which was never registered. That draft tested the option with core's FFT preconditioner on new seeds.

## 1. Question
PC-E1 ran the predictor form **e** in control and only logged the defect form **d**. The maintainer asks to run the same cases once with d in control, so that the form is fixed before the option is public. A later change of the form would change the results of its users.

- e = w·(Y − predictor), with w = 1 for CN and ω/(1 + ω) for BDF2.
- d = yₙ + h·f(tₙ₊₁, Y) − Y, the residual of backward Euler at the step's solution Y. The study computes it as e − R for BDF2 and e − 2R for CN, with R the Newton residual.

## 2. Arm and cells
**D** is PC-E1's arm E with d in the place of e, in the error norm, in the controller and in its stored previous ratio. Nothing else changes: the same harness, core version, seeds, initial data, preconditioners, restarts, first steps and targets.

| Part | Problem | Methods | rtol |
| --- | --- | --- | --- |
| Main | Schnakenberg 64², seeds 45, 46, 47 and 48, T = 2, mean-field, restart 50 | CN, BDF2 | 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 3e-7 |
| Controls | Gray–Scott, Hopf and Turing 64², seed 42, FFT, restart 20 | CN, BDF2 | 3e-4, 1e-4, 1e-5, 1e-6, 3e-7 |

- One realization per run, so 94 runs.
- **The present estimate and E are not rerun.** Their published runs in `benchmarks/results/pc_e1/results/pc_e1.json` are used.
- **Check of the host.** E at rtol 1e-4 with CN is repeated on seed 45 and on Gray–Scott. Attempts, accepted steps and JVPs must equal the published ones. A difference is reported, and does not stop the study.

## 3. Measures
PC-E1's §3 to §5 with its errata: 20 targets, the aligned error, ε as its geometric mean, the ETDRK4 references with their validity rule, and work in Jacobian–vector products (JVPs).

## 4. Verdict
The work ratio ρ is PC-E1's, with D's curve in the place of E's, against the published runs of the present estimate.
1. **Main.** ρ ≤ 1 in every assessed case, and at least 20 of the 24 cases are assessed.
2. **Controls.** ρ ≤ 1.05 in every assessed case. Per control and method, at least one case is assessed.
3. **Completion.** Every run of D reaches T.

**Outcomes.**
- **All hold:** the option uses the defect form.
- **1 or 2 fails on assessed cases, or 3 fails:** the option does not use the defect form. The result goes to Georgios and the maintainer.
- **Too few assessed cases:** not assessed.

## 5. Also reported, without a verdict
- **D against E at equal rtol:** the ratios of ε and of JVPs, and the differences in attempts, accepted steps and rejections by cause.
- **D against the present estimate at equal rtol:** the smallest and largest ratio of ε per rtol. The documentation of the option needs them.
- **After a zero of e in the logs of D:** the ratio of d there, and the step factor of this step and of the next accepted one.

## 6. What has been seen
- **A replay of E's logged attempts** with d and its own previous ratio changed none of 543,010 decisions. The step factor changed by more than 1% in 881 of 436,597 accepted steps. A replay follows E's steps, so it cannot show how small differences add up.
- **The option in core,** in single runs on the controls at rtol 1e-4 and 1e-5, took 0.4 to 2.7% more accepted steps than the present estimate.
- **PC-E1's ratios** were 0.346 to 0.624.

A pass is therefore expected.

## 7. Price
Free hosted runners, one job per seed and per control. PC-E1 took 3.4 runner-hours for both arms. Expected here: about 2. The ceiling is 4.
