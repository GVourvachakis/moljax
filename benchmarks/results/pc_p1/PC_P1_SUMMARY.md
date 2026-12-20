# PC-P1 lever screen: summary

## Result
Under protocol v1, none of the five registered levers rescues a failing system:
- the two reaction-aware product preconditioners (PR1, PR2), each with restart 20;
- GMRES-DR(20, 10), with P0, PR1 and PR2.

Each rescues 0 of the 71 failing systems within 50 Arnoldi products, so the registered outcome is negative. The preconditioners also make unrestarted GMRES slower at every σ above 10. Restart = budget (#23) remains the recommended setting.

Source: `benchmarks/results/pc_p1/levers.json`, `decision_inputs`.

## Setup
- **Systems.** The 105 frozen Newton systems of PC-P0 step B (`benchmarks/results/pc_p0/attribution/attribution.json`):
  - R_S: 71 systems from attempts rejected for solver failure;
  - R_A: 34 systems from accepted attempts.
- **Preconditioners,** all left preconditioners:
  - P0 = s·P_D⁻¹, core's FFT diffusion preconditioner;
  - PR1 = s·P_R⁻¹P_D⁻¹;
  - PR2 = s·P_D⁻¹P_R⁻¹.

  Here P_R = blockdiag(I − θh·r′(x_p)), with exact 2×2 inverses.
- **Solvers:**
  - S20 and S50, core's counted solver with restart 20 and 50;
  - SU, unrestarted, capped at 400 iterations;
  - DR, GMRES-DR(20, 10) with harmonic Ritz vectors.
- **Budget.** At most 50 Arnoldi products for every solver; true-residual products are not charged.
- **The protocol.** v1, `PC_P1_LEVER_SCREEN_PROTOCOL_v1.md` (SHA-256 9e0cbe62…). It amends v0's gates and budget accounting before any lever was measured. The predictions and thresholds are v0's.
- **Where it ran.** Laptop CPU (AMD Ryzen 7 5800H), Python 3.12.3, JAX and jaxlib 0.11.2, NumPy 2.5.4, SciPy 1.18.1. The run took 2 h 9 min 42 s for 2,205 solves.

## Gates
**G-identity:** 105 of 105, largest relative error 3.23e-15.

**G-base:** the P0 SU iterations equal step B's on all 105 systems, for A and for B.

**G-DR0:** 10 systems, 5 per S20 outcome. On each:
- every decision field matched;
- the history ratio max|Δh| / (ε(1 + Â·X)) was at most 217, against a limit of 10⁴.

Three of these systems also exceed v0's 1e-10 relative test (up to 5.07e-10). This confirms that the v0 test was set below the rounding floor.

**G-DRc:** all 315 DR solves passed. The largest ratios were 46 (P0), 42 (PR1) and 491 (PR2), against a limit of 1,000.

Source: `levers.json`, `gates`.

## Registered decision inputs (operator A)
| Lever | R_S within 50 (of 71) | Newly rescued | R_A harmed (within budget) | R_A SU median, P0 → lever | DR assessable |
| --- | ---: | ---: | ---: | --- | --- |
| PR1·S20 | 0 | 0 | 4 | 31 → 117 | — |
| PR2·S20 | 0 | 0 | 3 | 31 → 147.5 | — |
| P0·DR | 0 | 0 | 0 | 31 → 31 | yes |
| PR1·DR | 0 | 0 | 4 | 31 → 117 | yes |
| PR2·DR | 0 | 0 | 3 | 31 → 147.5 | yes |

The rule needs at least 64 of 71 R_S within budget, so every lever fails.

Source: `levers.json`, `decision_inputs`. Recomputed from `levers_solves.csv.gz` with identical counts.

## Registered predictions
| Prediction | Registered threshold | P0 | PR1 | PR2 | Outcome |
| --- | --- | ---: | ---: | ---: | --- |
| P-C1: SU slope per e-fold of σ (σ > 100, n = 90) | ≤ 4 for PR1 or PR2 | 9.81 | 51.2 | 56.5 | false |
| P-C2: median max\|∂W(B_M)\|/σ (first-Newton, σ > 300, n = 51) | ≤ 0.02 | 0.151 | 0.0236 | 0.0625 | false |
| P-C3: systems keeping a Ritz value with Re < 0 (σ > 300, n = 82) | ≥ 70 | 82 | 0 | 0 | false |

**Censoring.** PR1 and PR2 hit the SU cap of 400 on 29 and 28 of the 90 systems, so their slopes are censored from above. On the uncensored systems alone the slopes are 17.5 (PR1, n = 61) and 29.1 (PR2, n = 62). Both still exceed the baseline.

Source: `levers.json`, `predictions`; slopes refitted from `levers_solves.csv.gz`.

## What the diagnostics show (descriptive, derived from the committed files)
**The products remove the negative real parts by compressing the spectrum toward the origin.**
- **Under PR1 and PR2,** every Ritz value of B_M lies in (0, 1].
  - The largest real part is 1.
  - The smallest real part, over the 82 systems with σ > 300, is 5.9e-5 to 1.7e-3.
  - Under PR1 it scales as σ^(−1.07) (r = −0.99), with σ·min Re ≈ 0.35 (median).
- **Under P0,** the smallest real parts are −2.4 to −0.65, and the largest are 12 to 208 (median 44).

**The spread grows.** The ratio of the largest to the smallest Ritz modulus has these medians:

| | P0 | PR1 | PR2 |
| --- | ---: | ---: | ---: |
| Spread | 256 | 3,900 | 1,470 |
| Spread / σ | 0.22 | 3.0 | 1.5 |

Source: `levers_ritz.npz`; `levers.json`, `systems[*].ritz`.

**The field of values does not rank the preconditioners.** W(B_M) is certified to contain the origin on all 59 targets, for both PR1 and PR2. It is a disk centred at 0.54–0.69, with median radius 0.026σ (PR1) and 0.070σ (PR2). So a field-of-values bound abstains for every preconditioner here, and P-C2's shrinking geometry did not translate into fewer iterations.

Source: `levers.json`, `systems[*].fov`.

**SU iterations on A, P0 against PR1 and PR2, by σ band** (medians):

| σ band | Systems | P0 | PR1 | PR2 |
| --- | ---: | ---: | ---: | ---: |
| ≤ 10 | 12 | 5 | 5 | 5 |
| 10–100 | 3 | 17 | 52 | 35 |
| 100–300 | 8 | 42 | 151 | 183 |
| > 300 | 82 | 62 | 281 | 254 |

Above σ = 10, PR1 and PR2 each need more iterations than P0 on every one of the 93 systems.

**Mechanism** [informal]. Write P_D = I − θh·DΔ and P_R = I − θh·R′. Then:
- P_D·P_R = J + θ²h²·(DΔ)·R′;
- P_R·P_D = J + θ²h²·R′·(DΔ).

The splitting error is the product of the two stiff parts, and it exceeds J when both are large. In a commuting-symbol model with d, s ≥ 0 (diffusion and stable-reaction symbols), the preconditioned symbol is (1 + d + s) / ((1 + d)(1 + s)). This lies in (0, 1], and its minimum is about 1/(1 + σ) + 1/(1 + d_max). That matches the measured Ritz floor (about 0.35/σ) and the largest real part of 1 in scaling.

**Why P-C3 was expected to hold** [informal]. The per-mode determinant argument predicted that negative real eigenvalues persist under PR1 and PR2. No Ritz value with Re < 0 appears in 100 Arnoldi steps. Whether small negative eigenvalues persist beneath that resolution is open.

**GMRES-DR cannot beat unrestarted GMRES per product.** Every DR iterate lies in the Krylov space of the same order, and unrestarted GMRES minimizes over all of it. In the data:
- among the 18 systems where both converge, DR never needed fewer iterations than SU;
- within 50 Arnoldi products under P0, DR reaches 18 R_A systems, against 17 for S20 and 31 for S50 and SU;
- on R_S it reaches 0, against 0 for S20 and 10 for S50 and SU.

So deflating 10 harmonic Ritz vectors per restart recovers almost none of the loss caused by restarting.

**A registration error (Claude's).** The same optimality bounds P0·DR at the 10 R_S systems whose SU count is at most 50. Rule 1's threshold of 64 was therefore unreachable for P0·DR, and the registration should have checked feasibility. The descriptive comparison with S20, S50 and SU above is the meaningful result for deflation.

**Ghost rows, P0** (operator A against operator B):

| Solver | R_S within 50, A / B | R_A within 50, A / B |
| --- | ---: | ---: |
| S20 | 0 / 0 | 17 / 17 |
| S50 | 10 / 1 | 31 / 29 |

The two operators use different interior tolerances. A's tolerance is relative to the padded right-hand side, B's to its interior part, so these counts do not isolate the effect of the ghost rows.

Source: `levers.json`, `ghost_rows`.

## The step-size population (descriptive)
- **Unchanged from v0:** 26,903 S-rejections in 64,677 attempts; pooled AUC of h is 0.975.
- **No S-rejection below h = 3.3e-3.**
- **Half of all attempts have h ≥ 0.0198.** 80.6% of those are S-rejected, and they account for 96.9% of all S-rejections.

Source: `population_h.json`.

## Departure and provenance
The runner classified SU's `within_budget` against its 400-iteration cap. Before committing, the flags were re-rendered with the registered rule (converged and at most 50 Arnoldi products) by a separate renderer. Its hash is recorded in `levers.json` under `provenance.within_budget_rendering`.

The SU flags do not enter the decision inputs. The runner fix, the renderer and a regeneration check are documented in `RENDERING.md`.

## Scope and caveats
- **One configuration.** These are frozen systems from four PC-M2 trajectories of the 64² periodic Schnakenberg problem (γ = 1000; CN and BDF2 at rtol 1e-4 and 1e-6). No trajectory was run with a lever.
- **One form of each lever.** The result covers these two product preconditioners and GMRES-DR(20, 10) at a 50-product budget. It does not cover coupled (non-split) reaction–diffusion preconditioners or larger budgets.
- **Laptop timings** (apply costs about 0.09 ms for all three preconditioners) are not evidence.

## References (identity verified; not read in full)
- Morgan, SIAM J. Sci. Comput. 24 (2002), [doi:10.1137/S1064827599364659](https://doi.org/10.1137/S1064827599364659).
- Knoll and Keyes, J. Comput. Phys. 193 (2004), [doi:10.1016/j.jcp.2003.08.010](https://doi.org/10.1016/j.jcp.2003.08.010).
- Mousseau, Knoll and Rider, J. Comput. Phys. 160 (2000), [doi:10.1006/jcph.2000.6488](https://doi.org/10.1006/jcph.2000.6488).
