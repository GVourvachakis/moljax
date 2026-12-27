# PC-E2 version 2 pre-launch errata

## §2, source programs

- Old: “the same harness, core version, seeds, initial data, preconditioners, restarts, first steps and targets.”
- New: “Use PC-E1's study commit `3673fd8aa88578865941e5e5d47001bc18637b63` as identified by its published JSON, with a single estimator-selector option. Compare realization 0 only, including for seed 45. Keep the two host checks descriptive.”
- Reason: Pin the registered inputs and the population of the comparison. The published seed-45 repeats are a separate rounding check.

## §5, zero diagnostic

- Old: “After a zero of e in the logs of D: the ratio of d there, and the step factor of this step and of the next accepted one.”
- New: “For each exact zero of the unfloored e norm in D's attempt log, record the unfloored d ratio and the logged controller proposal divided by the attempted step, both there and at the next accepted attempt in that stream. Record a missing successor when the stream ends.”
- Reason: Define the population, the scale of the factor and the missing case.
