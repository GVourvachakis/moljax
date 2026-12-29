# PC-D1 protocol errata

## §1. Field of values

**Old.** “The origin lies outside W(A) exactly when ν > 0, because A is real.”

**New.** When ν > 0, W(A) is contained in the open right half-plane and excludes the origin. A real A can also exclude the origin when its symmetric part is negative definite. The diagnostic uses ν > 0.

**Reason.** Positive definiteness is sufficient. The opposite definite sign can also exclude the origin and does not change the stated Q1–Q3 populations.

## §§3–4. Recording and early start

**Old.** “s is the largest odd number with at least 150 recorded solves, or 1. An odd s takes both solves of a step in turn. Systems with b = 0 are left out.”

**New.** Number all implicit solves from zero in execution order. Take the largest odd stride that leaves at least 150 selected systems with nonzero interior b, or use one if none qualifies. Select indices 0, s, 2s and so on. The odd stride alternates primary and auxiliary solves when both are performed in pairs.

**Reason.** This fixes the sampling offset and the order of zero-residual exclusion.

**Old.** “It is the Newton start of the first CN or BDF2 solve at t ≥ 0.02 T in the recording run, recorded in addition. […] The early state is taken from the mean-field run. This does not favour the prediction: before t = 0.02 T, FFT with a budget of 150 visits the same states up to the solver tolerance.”

**New.** Use the start time of the attempted step for t, and use the Newton start of the first CN or BDF2 solve with t ≥ 0.02 T in the recording run. The state comes from M150. The registered comparison tests whether the resulting budget suffices for FFT's trajectory.

**Reason.** The left endpoint defines the time attached to a solve. The adaptive driver makes its own step choices for each preconditioner, so equality of their early states is not guaranteed by the solver tolerance.

## §5. Descriptive readings

**Old.** “the same forecast as in Q5 from ν_F ≤ 0 and from σ > 100, on the same six systems without the right-hand sides” and “the relative residual after 50 iterations, for both preconditioners”.

**New.** The two descriptive forecasts flag a cell when either of its two early-state coefficients meets the corresponding test. If a trial stops before iteration 50, report its terminal relative residual as the 50-iteration diagnostic and retain its actual product count.

**Reason.** The three right-hand sides per coefficient give the same ν_F and σ. A completed trial has no further residual samples.
