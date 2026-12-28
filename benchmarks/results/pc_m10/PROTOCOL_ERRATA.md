# PC-M10 protocol errata

## §1. Oregonator comparison

- Old: "On the only problem with three fields so far, the Oregonator, accuracy limits the step, and the mean-field preconditioner needs 5 to 6% more Jacobian–vector products (JVPs) than FFT."
- New: "In the exploratory Oregonator comparison, accuracy appeared to limit the step and the mean-field preconditioner used 5 to 6% more Jacobian–vector products (JVPs) than FFT."
- Reason: The comparison is exploratory background rather than a published result of the registered studies.

## §2. Linear modes

- Old: "With diffusion, seven of the wavenumbers up to 32 per direction grow."
- New: "With diffusion, seven distinct wavenumber magnitudes of the continuum periodic Fourier modes grow, with squared mode indices 2, 4, 5, 8, 9, 10 and 13."
- Reason: Directions with the same wavenumber magnitude share the same linearisation and were counted once.

## §4. End-state inputs

- Old: "in each cell, the relative maximum-norm distance between the end states of F and M, after one common translation of the three fields, is at most 1e-4 for every field."
- New: "In each cell, the relative maximum-norm distance between the end states of F and M, after one common translation of the three fields, is at most 1e-4 for every field. Use the first complete callback-free endpoint for a timed arm and the counted endpoint for an untimed arm, with F as the reference."
- Reason: Specifies the saved states and normalisation used in the comparison.

The later [PC-M12 comparison](../pc_m12/PC_M12_RESULTS.md) gives FFT one cycle of up to 150 iterations. The registered outcome above applies at the original settings.
