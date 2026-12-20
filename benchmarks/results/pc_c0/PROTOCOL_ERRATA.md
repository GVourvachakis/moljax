# PC-C0 v0.2 wording errata

## Section 2 · Repeat provenance

> They confirm same-host determinism and are not used further.

The repeat streams matched their respective primaries byte for byte. The PC-M2 summary identifies one host type and does not establish that each pair ran on the same physical host. [PC-M2 summary](https://github.com/GVourvachakis/moljax/blob/456fc1b/benchmarks/results/pc_m2/PC_M2_SUMMARY.md#L190-L197)

Proposed wording:

> The repeat streams confirm byte-for-byte repeatability in the available runs on one host type. They are excluded from PC-C0.

## Section 4 · PI regrowth

> **The regrowth.** If the next attempt is accepted with a small error ratio, the PI factor saturates at 5, so the next attempt is 1.125 h_f.

The PI factor depends on the previous accepted error as well as the current error. The next sentence and the analytic test already require saturation and inactive step clamps. [Pinned PI controller](https://github.com/gogipav14/moljax/blob/bb07377/moljax/core/dt_policy.py#L290-L306)

Proposed wording:

> **The regrowth.** If the retry is accepted, the PI factor saturates at 5 and the step clamps are inactive, the following attempt uses 1.125 h_f.
