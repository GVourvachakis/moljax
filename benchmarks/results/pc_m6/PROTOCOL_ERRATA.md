# PC-M6 pre-launch errata

## §2 · Cycle budget and growth

Old: “Restart 20 (core's default; core rounds the budget to 60)”

New: “Restart 20 (core's default; a nominal budget of 50 allows up to three cycles of 20)”

Reason: Core limits the number of restart cycles. Each cycle can stop early.

Old: “Starts at 20. If the cycle ends unconverged and budget remains, the basis grows to 50 and the same Arnoldi iteration continues”

New: “Starts at 20. If the cycle reaches 20 with its estimated residual still above tolerance and budget remaining, the basis grows to 50 and the same Arnoldi iteration continues. At the end of the cycle the solver uses the true residual to decide whether to start another cycle within the remaining budget.”

Reason: This describes the two residual tests in the named 5623397 implementation.

## §3 · Cases with no work verdict

Old: “A cell in which M1 itself has a Budget failure or does not finish is not assessed under condition 2. If more than two main cells are not assessed, condition 2 is not assessed.”

New: “A cell in which any planned M1 realization has a Budget failure or does not finish is not assessed under condition 2. If more than two main cells are not assessed, condition 2 is not assessed. If no condition fails and condition 2 is not assessed, the study outcome is not assessed.”

Reason: This specifies the population of the per-cell comparison and names the outcome when the work condition is undefined.

Old: “the share of MG's cycles that grew, per run”

New: “the share of MG's cycles that grew, per run, reported as undefined if no GMRES cycle ran”

Reason: This defines the zero-denominator case for a descriptive quantity.
