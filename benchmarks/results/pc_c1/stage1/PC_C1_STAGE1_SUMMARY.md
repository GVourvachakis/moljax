# PC-C1 Stage 1: summary

**Status.** The registered outcomes are those of the published tables (`STAGE1_TABLES.md`, `1b/STAGE1_TABLES.md` and `1b/controls_verdict.json`). They stand. Sections 3 and 4 are post hoc: they explain the accuracy failures and change no verdict.

**The question.** On stiff Schnakenberg (γ = 1000), can a change of step control reduce the solver failures of moljax's adaptive CN and BDF2 driver without losing accuracy? K0 is core's default (restart 20). K1 is restart 50. B is core's current driver.

## 1. Registered outcomes

| Arm | What it changes | Outcome |
| --- | --- | --- |
| E | The error estimate, with no auxiliary backward-Euler solve | Does not hold up at K0 or K1: the accuracy condition fails |
| H1 | Holds the step after a solver failure | Not selected. Control condition partly met |
| M | A memory of the failed step | Not selected against a cap, because no cap qualifies. Control condition met |
| C90–C400 | A fixed `dt_max` | No cap is eligible (C\* = none): each has accuracy failures at both settings, and work costs at K1 |

## 2. Work
E saves JVPs in all 16 cells at both settings, in each of three rounding realizations.

| Setting | Method | Fewer JVPs than B, by a factor of | B's solver failures | E's solver failures |
| --- | --- | --- | --- | --- |
| K0 | BDF2 | 7.9 to 11.9 | 4,577–8,045 | 750–1,043 |
| K0 | CN | 3.0 to 4.2 | 5,155–6,401 | 2,223–3,227 |
| K1, 64² | BDF2 | 5.8 to 26.5 | 417–1,064 | 1 in every run |
| K1, 128² | BDF2 | 3.2 to 3.8 | 426–434 | 420–427 |
| K1 | CN | 1.8 to 3.9 | 567–1,513 | 427–1,236 |

- At 128² and K1, BDF2 keeps its failures with E. PC-M5 finds a similar count (425) with a better preconditioner at the same `newton_tol` of 1e-8, and none at 1e-7. There the absolute tolerance lies at the rounding level of the residual.
- On the six controls E uses 0.40 to 0.52 of B's JVPs.

## 3. Why E fails the accuracy condition (post hoc)
**The rule.** It compares the error of an arm with B's error at the same tolerance, at four single times, and allows a factor of 1.21 (1.38 at t = 2). That is not a comparison at matched accuracy. It fails an arm whenever B's own error is unusually small at one of those times.

**At t = 1, on seeds 43 and 44.** E's ratio is 1.33 to 2.19 in the failing cells. At K1 these are the only failures: 5 of 64 cell-and-time pairs. The largest passing ratio at K1 is 1.194, at t = 0.5.
- **E does not take longer steps.** In the four K1 runs checked (seed 43: CN at both tolerances and BDF2 at 1e-6; seed 44: CN at 1e-6), its step is at most B's for at least 96% of the time up to t = 1, and it takes more steps.
- **Shorter steps fail the same test.** At seed 43, CN, rtol 1e-4 and K1, the cap C90 never exceeds a step of 0.0033, while B reaches 0.034. C90's error at t = 1 is 2.09 times B's, and E's is 2.07 times. At K1 all four caps fail in all four cells of seeds 43 and 44 at rtol 1e-4, always at t = 1.
- **B's error falls when its steps are longest.** The accepted steps of B, E and C90 in that cell were replayed against a fine solution. The replay reproduces the published errors to three digits. The aligned error in u:

| t | B | E | C90 |
| --- | --- | --- | --- |
| 0.7 | 1.23e-4 | 1.53e-4 | 1.28e-4 |
| 0.8 | 7.9e-5 | 1.43e-4 | 1.29e-4 |
| 1.0 | 4.5e-5 | 9.4e-5 | 9.5e-5 |
| 1.5 | 1.8e-5 | 2.7e-5 | 1.9e-5 |

  Between t = 0.7 and 0.8, B takes its longest steps (0.018 to 0.034).
- **Reading.** C90 adds almost no error of its own after t = 0.3, so its error at t = 1 is what the early phase left. E has the same. B's long steps add an error of the opposite sign, which cancels about half of it.

**At t = 2, at K0 and rtol 1e-4.** B's solver failures cut its steps, so its error is much smaller than the tolerance asks for. On seed 44, B's error at rtol 1e-4 is 7.1e-8 (CN) and 2.8e-8 to 2.7e-7 (BDF2), below its own error at rtol 1e-6 (1.2e-7 and 4.6e-7). E's ratios there reach 107. The single accuracy failures of H1 and M are in that BDF2 cell.

**On the controls.** E's error is 0.95 to 1.07 times B's in all six. The registered outcome is "accuracy not assessed", because the rule asks the reference increments to halve from level to level, and here they no longer can: B's error is already at least 7e5 times the last increment.

**What follows.** Stage 1's rule does not show that E loses accuracy. It does not show that E keeps it either. The rule was a design error of this study.

## 4. A reading at matched accuracy (post hoc)
The published runs allow one comparison that needs no rule: E at rtol 1e-6 against B at rtol 1e-4, in the same cell and realization, both with the FFT preconditioner.
- **At K1, E is cheaper and more accurate in all 8 cells.** It uses 1.99 to 9.60 times fewer JVPs, and its error is at most 0.019 of B's at every registered time.
- **At K0, the same holds in 6 of 8 cells,** with 3.36 to 11.18 times fewer JVPs and at most 0.14 of B's error. The other two are on seed 44. There E uses 3.09 to 11.06 times fewer JVPs, but at t = 2 its error is 1.59 to 15.28 times B's, for the reason given above.
- **Scope.** The errors are those at t ≤ 2, and the JVPs run to T = 100.

**PC-E1 is the registered test.** It compares whole work–error curves on four unseen seeds, with the mean-field preconditioner at restart 50, and on the three controls at core's default. E needed 0.346 to 0.624 of the present estimate's JVPs at the same error, in all 42 cases ([results](https://github.com/GVourvachakis/moljax/blob/experiment/mean-field-driver/benchmarks/results/pc_e1/results/PC_E1_RESULTS.md)).

## 5. The logged estimates
The unfiltered estimate e was in control. The filters and the defect form were only logged. Counts are pooled over the three realizations.

**The filter at the backward-Euler step** (one FFT diffusion inverse at step h).
- **On Schnakenberg** it would have changed 30 of 502,951 accept-or-reject decisions. All 30 are at 128² and rtol 1e-4, before t = 1, and in all of them the filter accepts a step that e rejects.
- **On the controls** it would have changed 18 of 40,059, in the same direction.
- **Size.** Before t = 1, the median ratio of the filtered to the unfiltered estimate is 0.93 to 0.98 at rtol 1e-4 and 0.98 to 1.00 at rtol 1e-6 on Schnakenberg. On Hopf and Turing it is 0.52 to 0.57, over 27 to 45 attempts.

**The early disagreements.** Before t = 1, E and B each reject 4 to 7 steps per run for error. The number is the same in 27 of 32 cells.
- At 128², CN, rtol 1e-4, E rejects two more than B. The filter would have accepted three of E's seven. E's error is 1.01 to 1.14 times B's at t = 0.25, 0.5 and 1.
- On seed 43 at rtol 1e-4, in three cells, E rejects one or two fewer. Those cells fail at t = 1 (§3).

**The defect form,** d = yₙ + h·f(Y) − Y.
- **It agrees with e as derived.** The difference stays below 0.26 of the bound from the Newton residual.
- **It removes the exact zeros of e** for BDF2, but whether that changes the next step depends on the tolerance. With d in place of a zero e, the controller would still propose its maximal growth of 5 after all 3,815 such steps at rtol 1e-4. At rtol 1e-6 it would propose less after 1,899 of 3,818.

**The spread over realizations,** as the largest over the smallest JVP count in a cell.

| Setting | B | E |
| --- | --- | --- |
| K0 | 1.01 to 1.19 | 1.00 to 1.15 |
| K1 | 1.00 to 1.65 | 1.00 to 1.51 |

The smallest saving of E in any realization is a factor of 1.87.

## 6. Next
- A proposal of E as an option, with the present estimate as the unchanged default.
- The solver failures have a better remedy, in PC-M5: a mean-field preconditioner at restart 50 removes nearly all of them.
- H1, M and the caps are not taken further.
