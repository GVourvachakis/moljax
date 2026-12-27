# Newton-level ghost replay protocol errata

## §4, outward rounding of the WRMS bounds

Old: “Relative to the smallest WRMS weight, atol, a residual of 1e-9 is at most 1.1e-5 in the WRMS norm at rtol 1e-4, and 1.1e-3 at rtol 1e-6.”

New: “Relative to atol, a residual of 1e-9 is at most 1.11e-5 in the two-field interior WRMS norm at rtol 1e-4, and 1.11e-3 at rtol 1e-6.”

Reason: The unrounded bounds are about 1.10485e-5 and 1.10485e-3. The registered residual cutoff stays 1e-9.

## §5, Stage 0 trajectory setup

Old: “Two short runs of the PC-C1 Stage 0 B setup (64², seed 42, CN, rtol 1e-4, K0) to T = 2”.

New: “Two T = 2 runs use the PC-C1 Stage 0 B initial state, CN, rtol 1e-4, and the K0 input of §4. Use the Stage 0 initial-state builder and periodic alignment at ec9aaf9. The Stage 0 K0 input of 60 and this study's input of 50 both permit three cycles of 20.”

Reason: This identifies the existing Stage 0 program and distinguishes its stored parameter from the same effective Krylov budget in this study.

## Amendment G1 §1, the recorded distances and the Newton start

Old: “The other solves start from y + h·f(y). Their distances are at most 1.5e-7 on the BDF2 trajectories and 2.9e-11 on the CN trajectories.”

New: “The other solves use y + h·f(y) when the start guard accepts it, and y otherwise. The largest recorded distances for those solves were approximately 1.53e-7 on the BDF2 trajectories and 2.94e-11 on the CN trajectories.”

Reason: This states the guard and quotes the two observed maxima in loading_v2.json.

## Amendment G2 §§2–4, paired endpoints

Old: “the same initial state, first step and five realizations” and “the aligned distance between the end states of N0 and N3.”

New: “Use the initial-state realization of `ghost_growth` at 5f6cb5e, including its seed sequence and first step 0.01 for every realization. Compare N3 to N0 within each setting and realization, using the N0 interior endpoint as the reference. If a trajectory does not reach T, its endpoint distance and the decision for the short run are unassessed.”

Reason: Pin the realization generator and the reference direction, and define the missing endpoint case.
