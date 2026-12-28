# PC-M9 protocol errata

## §3. Control settings

- Old: "Controls, FFT preconditioner, with the settings of PC-M6: Gray–Scott, Hopf and Turing, 64², seed 42, rtol 1e-4, CN and BDF2."
- New: "Controls use FFT and retain PC-M6's problem definitions, initial states, horizons (1, 50 and 200) and first steps (0.05, 0.1 and 0.1): Gray–Scott, Hopf and Turing, 64², seed 42, rtol 1e-4, CN and BDF2. PC-M6 used mean-field."
- Reason: Specifies the inherited settings and distinguishes the two studies' preconditioners.

## §7. Prior main timing

- Old: "A main run takes 13 to 35 seconds without callbacks."
- New: "Previously measured restart-50 mean-field medians at 64² span 10.3 to 63.0 seconds on Schnakenberg (PC-M7) and 13.1 to 33.2 seconds on the rescaled Brusselator (PC-M8)."
- Reason: The earlier interval does not cover the published cells used to price this study.
