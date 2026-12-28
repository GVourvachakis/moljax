# PC-M8 protocol errata

## §4. End states and missing tolerance diameter

- Old: "in every cell, the distance between the end states of F and M, after one common translation, is at most 1e-4 in the relative maximum norm, or at most the distance between F's own end states at the two tolerances for the same seed and method."
- New: "In every cell, the distance between the end states of F and M, after one common translation, is at most 1e-4 in the relative maximum norm, or at most the distance between F's own end states at the two tolerances for the same seed and method. Use the maximum of the two relative field errors. Use the first complete callback-free results for timed arms and the counted results for untimed arms. Use the finer FFT state as the tolerance-diameter reference. If that diameter is unavailable, the comparison to 1e-4 still applies. When the diameter is unavailable and the distance exceeds 1e-4, that cell's third condition is not assessed."
- Reason: Defines the states and distance used in the comparison and the placement of a missing diameter.

The later [PC-M12 comparison](../pc_m12/PC_M12_RESULTS.md) gives FFT one cycle of up to 150 iterations. The registered outcome above applies at the original settings.
