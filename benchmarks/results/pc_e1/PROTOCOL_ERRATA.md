# PC-E1 pre-launch errata

## §1 · Source for the Stage 1 comparison

- Old: `(PC_C1_STAGE1_SUMMARY.md §3)`.
- New: `(wave 1b's published accuracy ratios in benchmarks/results/pc_c1/stage1/1b/accuracy_r2.json at 10dc114)`.
- Reason: The accuracy ratios are published. The summary is pending a numerical correction.

## §4 · Reference passes

- Old: “One pass per seed or control, after its runs, stops at every snapshot time.”
- New: “After the trajectories for a seed or control, each of the two reference resolutions makes one grid pass, with an exact-time query at each distinct snapshot time.”
- Reason: The reference and its check have different spacings. The existing exact-time march evaluates off-grid queries without advancing the grid from the queried value.

## §6 · Interpolation on recorded points

- Old: “linear between its runs in order of ε.”
- New: “linear between its realization-0 runs in order of ε. At the same positive ε use the point with the fewest JVPs, breaking a remaining tie by increasing rtol.”
- Reason: A duplicate ε gives a zero-width interval. The seed-45 repeats are a separate check of realization spread.

- Old: “If ε lies outside E's range, or a run it needs is invalid or incomplete, that ratio is not assessed.”
- New: “If ε lies outside E's range, or a run it needs is invalid or incomplete, that ratio is not assessed. A zero or undefined error or zero work cannot provide a log coordinate. If an E knot cannot be placed in error order, its group's interpolation brackets are unverified and the ratios are not assessed.”
- Reason: Rejecting an unplaceable knot silently could produce a bracket across a needed run.
