# PC-M5 protocol errata

## §1, failed attempts

Old: “A solve that misses the budget costs the whole attempt and halves the step.”

New: “A solve that exhausts its Krylov budget can still converge on a later Newton correction. If either solve fails, the driver rejects the attempt and its rejection logic reduces the next step.”

Reason: GMRES exhaustion is a correction diagnostic. The driver applies its rejection rule after a failed solve rather than halving the step directly at Krylov exhaustion.

## §2, existing FFT runs

Old: “F0 (FFT, K0) is not rerun. Its recorded streams are quoted.”

New: “F0 (FFT, K0) is not rerun for Schnakenberg. Quote its matching Stage 0 streams when they exist. At 128² seed 43 there is no matching F0 stream. The FFT K0 control arms are run as specified in §3.”

Reason: Stage 0 contains 128² seed 42, and §3 explicitly pairs each control's M0 with FFT K0.

## §§3–5, reference and control inputs

Old: “Accuracy: the transient error of v0.4 §5, at its registered times, against the seed's reference.”

New: “Use both aligned field errors at t* = 0.25, 0.5, 1 and 2, the targets of v0.4 §5. Use the seed's verified S1-A1 L8 ladder, marched to each run's own snapshot times by S1-A1 §1.2. The required ladders are 64² seeds 43 and 44 and 128² seed 42. A cell waits for its ladder to be available. The 128² seed-43 and control cells have no §5.3 accuracy comparison.”

Reason: v0.4 names the targets. S1-A1 defines the existing ETDRK4 comparison used here.

Old: “A run that does not reach T = 100 fails its cell.”

New: “A Schnakenberg run must finish successfully at T = 100. A control run must finish successfully at its own §3 horizon (Gray–Scott 1, Hopf 50, Turing 200), with the corresponding Stage 1 initial state and nominal first step. The PC-M5 tolerance list applies to both methods.”

Reason: The named controls have different registered horizons and initial conditions.

## §4, choosing the failed solve

Old: “one label, from its worst unconverged solve (the larger final residual).”

New: “For each Stage 0 cause-S attempt, use the unconverged solve with the larger final residual magnitude. Rank a non-finite final residual above a finite one and break ties in favour of the primary solve. A non-finite residual cannot be Floor.”

Reason: This fixes the population and tie-break for the three diagnostic labels.

## §6, prices for unobserved work

Old: “Price every cell from Stage 0's seconds per JVP and the runs above, before launch.”

New: “Price Schnakenberg using the nearest Stage 0 seconds per JVP at the same size, method and tolerance, and the available exploratory work at the corresponding tolerance and Newton setting. Transfer 64² seed-42 K1 work to seeds 43 and 44, and 128² seed-42 rates and F1 work to seed 43. Where an arm has no applicable count, price its work at F1. For controls without matching work counts, use Stage 1's prelaunch proxy for each arm: twice the Stage 0 64² seed-42 K0 work in the same method and tolerance, charged at its Stage 0 rate. Show the sources and provisional prices. If both registered trims are exhausted and the price still exceeds 12 runner-hours, HOLD for a priced plan within the ceiling.”

Reason: Some cells and arms have no matching exploratory counts. The existing control proxy gives a defined estimate while preserving the ceiling and trim order.
