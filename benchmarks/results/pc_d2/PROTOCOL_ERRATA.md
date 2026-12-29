# PC-D2 protocol errata

## §3. Control seeds

**Old.** “Seed 62 gives the forecast and seed 63 the truth.”

**New.** Seeds 62 and 63 initialise the stochastic perturbations of the stiff cells and of Hopf and Turing. Gray–Scott uses PC-D1's deterministic start for both runs.

**Reason.** The inherited Gray–Scott start has no random input. The Hopf and Turing builders accept the protocol's seeds.

## §4. Missing forecasts and ties

**Old.** “The choice is the candidate with the largest Ĝ.”

**New.** Choose the eligible candidate with the largest Ĝ and resolve exact ties in table order, F, M, L4, L5, L6, L8. If no jointly converging solve supplies a timed replay or the recording supplies fewer than 30 attempts, the cell is unassessed.

**Reason.** The timing ratio requires a populated common set and a tie-break.

## §5. Descriptive summaries

**Old.** “the forecast from 5, 10 and 20 evenly spaced attempts of the recorded ones”; “the share of solves in which the block is built, and the time of one build”.

**New.** Take the middle recorded attempt in each of 5, 10 or 20 equal index bins. Within each sample use the same common-convergence filter and timing procedure. Report block activation over the sampled Newton starts. Report the median of five warm prepare calls at the first sampled start that triggers each block. When no sampled start triggers it, leave the time empty.

**Reason.** This fixes the index rounding, activation population and representative build context.

## §6. Cost and grid size

**Old.** “The best size m grows with the grid, because the price of the block does not depend on the grid and the price of an iteration does.”

**New.** For fixed m and field count the dense inverse has a fixed dimension. Computing the reaction Jacobian and its Fourier coefficients still depends on grid size, as does each Krylov iteration.

**Reason.** The dense inverse and the operations that assemble it have different grid-size dependence.
