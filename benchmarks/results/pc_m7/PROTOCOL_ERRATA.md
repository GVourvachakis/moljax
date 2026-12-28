# PC-M7 pre-launch errata

## §5, steady-state residual and comparison direction

- Old: “the ∞-norm of the right-hand side at both end states, which says how near they are to a steady state.”
- New: “Report the interior ∞-norm of the right-hand side at both end states, per field and as the maximum over the fields. Use FFT as the reference for the preconditioner comparison, and FFT at rtol 1e-6 as the reference for the 64² tolerance comparison.”
- Reason: Prescribe the population for the steady-state quantity and the scale and alignment direction for each relative distance.

## §6, instrumented prior comparison

- Old: “We recompute 3.2 to 20.2 and 4.5 to 28.”
- New: “For the ten Part T cells in PC-M5 A1, the FFT-to-mean-field ratios range from 3.2 to 20.0 in instrumented time and from 4.5 to 28 in JVPs.”
- Reason: The extrema over the matching F1 and M1 runs in `a1/pc_m5_a1.json` are 3.2418 and 19.9874 for time, and 4.5468 and 27.9103 for work.

The later [PC-M12 comparison](../pc_m12/PC_M12_RESULTS.md) gives FFT one cycle of up to 150 iterations. The registered outcome above applies at the original settings.
