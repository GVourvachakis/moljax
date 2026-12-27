# PC-N1 pre-launch errata

## §2 · Krylov budget

Old: “the limits of 10 corrections and 50 iterations”

New: “the limit of 10 Newton corrections and the nominal Krylov budget of 50. At restart 20, core permits up to three cycles of 20 iterations.”

Reason: The same core GMRES implementation and settings are used in each arm. The restart-20 limit is a cycle limit.

## §3 · Arm coverage

Old: “CN and BDF2 in every cell.”

New: “CN and BDF2 in every part. Run Y in the CN cells only, as specified by the arm table.”

Reason: The arm table already restricts Y to CN.

Old: “Restart 50 stands for the growing basis: in PC-M6 both had the same counts in every run.”

New: “Restart 50 stands for the growing basis on Schnakenberg: in PC-M6 the two had the same JVP count in every Schnakenberg realization.”

Reason: PC-M6 matched MG to M1 on Schnakenberg and to M0 on the controls.

## §6 · Descriptive margin

Old: “per CN run of parts C and D, the largest raw and filtered E and the smallest step after t = 20.”

New: “per CN run of parts C and D, over accepted steps starting at t ≥ 20, the largest unfiltered E, the largest backward-Euler-step filtered E, and the smallest step. Report the method-step filtered maximum alongside them. If no such step exists, report those entries as undefined.”

Reason: This fixes a descriptive population and identifies the two logged filter values without changing the controller or any condition.

## §6 · Precedence

Old: “Condition 1 or 2 has too few assessed cases: not assessed.”

New: “If no condition fails and condition 1 or 2 has too few assessed cases, the outcome is not assessed.”

Reason: This makes the listed negative-result outcome take precedence when both situations occur.

## Short agreement test

Old: “the recorded and the callback-free programs reach the same state on one short run.”

New: “On the short test, require equal status, final time and accepted and rejected counts, and compare the padded state with relative and absolute tolerances of 1e-13.”

Reason: Observer and callback-free lowering can round differently. In the small CN fixture the counters agreed and one field differed by 3.81e-14 in absolute value.
