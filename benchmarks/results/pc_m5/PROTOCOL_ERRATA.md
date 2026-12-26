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

## Amendment A1 §3, population of the inverse agreement test

Old: “over the visited steps at both grids”

New: “At each of 64² and 128², use the minimum, 10th percentile, first quartile, median, third quartile, 90th percentile and maximum among the implicit solve steps in the seed-42 Stage 0 wave-2 streams, separately for BE, CN (including start-up) and BDF2. Use the nearest observed step at each selected rank and the mean block at the grid's seed-42 initial state.”

Reason: This fixes a reproducible population of observed steps for both grids without running a confirmatory cell.

## Amendment A1 §6, control price source and number of passes

Old: “The controls are priced from PC-M2's measured trajectories on the same systems, sizes, methods and tolerances (`trajectories.csv` at `456fc1b`, `dt_max` tier D1), not from a Schnakenberg proxy. In total they took 865 s for one FFT K0 pass over the twelve cells. PC-M2 ran Gray–Scott to T = 10,000 and Hopf and Turing to the horizons used here, so this overprices Gray–Scott.”

New: “Price one pass at the measured time in the matching periodic, size-64, D1 row of `trajectories.csv` at `456fc1b`, matched by model family, method and tolerance. The twelve PC-M2 FFT K0 rows total 864.95 s. They are historical proxies: Gray–Scott used different parameters and initial data and ran to T = 10,000, while Hopf and Turing used a different initial perturbation and the same horizons as here. Price five passes per arm under §5, one instrumented, one warm-up and three timed.”

Reason: PC-M2 and PC-M5 use different starts, and the control price includes all five scheduled passes.

Old: “The expected total is about 11.6, with nothing trimmed.”

New: “The regenerated total is 13.94 runner-hours before the registered trims. Dropping the 128² rtol 1e-6 cells gives 6.70 runner-hours using the 1b reference. The controls account for 3.60 runner-hours. P1 remains in the plan.”

Reason: The regenerated plan applies the measured control prices, the rehearsal work where available and the existing conservative prices for counts that have not been measured.

## Amendment A2 §3, population for verdict 3

Old: “A1 §4 applies to each realization against F1's realization 0, and every realization must pass.”

New: “A1 §4 applies to each realization against F1's realization 0, and every realization must pass. Use all five realizations in the eight 64² confirmatory cells. Keep the two 128² seed-42 accuracy cells at A1's realization 0, using the recorded X1 comparison for X1. The 128² seed-43 cells have no reference and do not enter verdict 3.”

Reason: This names the existing runs that supply accuracy where A2 adds no reference or no realizations.
