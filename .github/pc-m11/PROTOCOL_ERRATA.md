# PC-M11 protocol errata

## §§2–3. Inherited integration settings

- Old: "rtol 1e-4, CN and BDF2, newton_tol 1e-8."
- New: "Use PC-M9's adaptive settings with rtol 1e-4, atol 1e-6, CN and BDF2, newton_tol 1e-8 and seed 42 for the controls. The 128² Turing runs use the same initial-state construction and time settings at the larger grid. The max_krylov_iters parameter is 50. Core's restarted D0 can round its effective budget up to 60."
- Reason: Specifies the inherited settings and distinguishes the input parameter from the restarted code's effective budget.

## §§4–5. Replicated control counts and cold calls

- Old: "For the controls it is the median of the three jobs' ratios."
- New: "For control timing use the median of the paired ratios over the scheduled jobs. Assess the work limits in each paired control job. Record each arm's first callback-free call before timing repeats and before running the counter."
- Reason: Specifies the population for the count check and how cold calls are separated from measured repeats.

## §5. Tie-break and compilation repayment

- Old: "If the two means differ by less than 1%, S10 is, because it compiles fewer sizes." Also "the run length from which the saving repays the longer compilation".
- New: "Prefer S10 if the larger geometric mean is less than 1.01 times the smaller. Report repayment as the first positive integer number of equal-horizon calls for which first-call time plus the cost of subsequent calls at the measured median is no greater than D0's. Compute this per job when the staged median is below D0's, and report no sustained repayment otherwise. Give the equivalent integrated horizon across those calls."
- Reason: Defines the scale of the tie-break and an observable measure of repayment from the recorded times.

## §7. Turing 128² trim

- Old: "then Turing at 128² runs in one job."
- New: "Under the second trim, run Turing 128² CN and BDF2 in a single job, with one timing ratio per method from that job."
- Reason: Specifies which runs share the one job and the resulting population for these two cell ratios.
