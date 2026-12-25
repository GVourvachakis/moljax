# Stage 1 protocol errata

## S1-A1 revision 4, §9

Wording only. Section 3 specifies bind diagnostics and flags.

Registered wording:

> It computes v0.4 §5–6, the verdicts of §2.3 and §3, and, in 1b, condition 3 (§4) and §5.

Clarification:

> It computes v0.4 §5–6, the verdicts of §2.3, the bind diagnostics of §3, and, in 1b, condition 3 (§4) and §5.

## S1-A2 revision 3

### §1.2, zero at a BDF2 start

Old: “When Newton accepts the BDF2 start P with no correction, e is exactly 0 and d = −R(P).”

New: “When the unguarded BDF2 point P passes the start guard and Newton returns P with no correction, e is zero and d = −R(P), up to rounding.”

Reason: This specifies the guard condition already stated in §4.3.

### §1.2, the backward-Euler filter

Old: “So on diffusion modes, F_h(e) matches the current estimate in magnitude.”

New: “F_h(e) matches the current estimate in magnitude on a linear diffusion mode at an exactly solved primary step, with the same discrete diffusion symbol. For the nonlinear problem it is a proxy.”

Reason: This states the hypotheses of the scalar identity without changing either logged filter.

### §2, identifying a part across replicates

Old: “B's spread is computed per part ID, over the replicates of that part, and is shown with the arms of that part.”

New: “B's spread is computed per cell and logical part, using the part suffix of the job ID without its replicate number, and is shown with the arms of that part. An unsplit job is its own logical part.”

Reason: Job IDs include the replicate number, so each literal ID identifies only one run of B.

### §3.3, the projected 128² placement

Old: “the 128² CN 1e-4 K0 parts with E project at 266.6 and 263.5 minutes”.

New: “E fits in part a in each of the three 128² CN 1e-4 K0 replicates, at 266.6, 263.5 and 263.5 minutes. No extra E-only part is required at Stage 0 prices.”

Reason: This names the three projections and the tie-break outcome.

### §3.3, allowance accounting

Old: “all of E's 1b runs, the control replicates 1 and 2 (every arm), the companion runs of any part formed only for E, and 1b's `ladder-64-42` job. They are totalled against 100 runner-hours.”

New: “Count each run once. E on control replicates 1 and 2 is included in the extra-replicate subtotal. Include E's other 1b runs, the companion runs of any part formed only for E, and 1b's `ladder-64-42` job in the same 100 runner-hour allowance.”

Reason: This matches the registered projection and defines how to count overlapping sets.

### §10.4, verified Python versions

Old: “so the plan's bytes do not depend on the Python version.”

New: “so the frozen 1a plan regenerates byte for byte on Python 3.10 and 3.12.”

Reason: These are the two verified interpreter versions.
