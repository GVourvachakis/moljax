# PC-C0: offline replay of failure-aware step control — summary

## Result
**The registered outcome is "replay not valid."** The outcome model failed G1 in all four held-out cases. No arm was evaluated as evidence, and the shortlist is empty.

The descriptive results do not depend on the outcome model, and they stand:
- The solver failures follow moljax's controller in a deterministic cycle.
- Failing attempts consume 69% of all JVPs.
- The reaction radius adds nothing to h, so a stiffness limit reduces to `dt_max`.

Source: `benchmarks/results/pc_c0/replay.json` (`decision`, `shortlist`); `outcome_model.json` (`G1`).

## Setup
- **The protocol.** v0.2 (SHA-256 e93aad89…, 25,990 bytes), registered byte for byte before any computation. Two wording errata are in `PROTOCOL_ERRATA.md`; no threshold changed.
- **The data.** Four 64² PC-M2 attempt streams of periodic Schnakenberg (γ = 1000), with CN and BDF2 at rtol 1e-4 and 1e-6: 64,677 attempts in all, 26,903 of them solver failures (S). Four 128² streams serve P7 only.
  - The streams were produced at 5a6d87b, which on this path is functionally identical to bb07377.
  - All eight SHA-256 values matched.
- **Where it ran.** Laptop CPU (AMD Ryzen 7 5800H): Python 3.12.3, JAX and jaxlib 0.11.2, NumPy 2.5.4, SciPy 1.18.1. Every phase took seconds.

Source: `descriptive.json` (`G0`, `versions`, `seconds`).

## Gates
| Gate | Outcome |
| --- | --- |
| G0 (integrity) | Passed. All counts, hashes and causes matched; no O or O-terminal rows. |
| G0b (controller) | Passed. Unit check: maximum relative difference 0 over 10,000 inputs. Replay: 64,656 of 64,669 logged step decisions reproduced (99.98%); the 13 mismatches all follow accepted steps. |
| G-err (error model) | Not flagged. Median log-change in C is 0.018–0.235, against log 2. |
| G1 (outcome model) | **Failed in all four folds** (table below). |
| G2 (simulator) | Passed, as a baseline-only diagnostic. Simulated S share within 0.6 points of the logged one; attempts per unit time within 5.6% (largest: CN 1e-4, 5.51% low) and JVPs per unit time within 3.9%. |

Source: `descriptive.json` (`G0`, `G0b`, `G_err`); `outcome_model.json` (`models.*.folds`); `replay.json` (`G2`).

## What the attempt records show (descriptive)
**1. The failure cycle.** The protocol's derivation (P2): an S-rejection cuts h by 0.225, and the next accepted step can grow it ×5, to 1.125 h_f.
- **The records follow it almost exactly.**
  - At rtol 1e-4, 97.6% of consecutive S-episodes are separated by exactly one accepted attempt.
  - The anchor ratio r is 1.125 at the median and at both quartiles, in all four cases.
  - No E-episode falls between S-episodes.
- **Error-test rejections are negligible:** 18 in total, 4 or 5 per case.
- **At rtol 1e-4, accepted and failed attempts nearly alternate:** 7,655 A and 7,631 S for BDF2; 6,293 A and 6,167 S for CN.
- **At rtol 1e-6,** about half of the accepted steps lie outside the cycle. This is derived from the gap counts, and the exploratory addendum measures it.

Source: `descriptive.json` (`S_episodes`, `outcomes`).

**2. The work.**
- S-attempts hold 69.0% of all JVPs: 11,598,656 of 16,809,123.
- The auxiliary solves of S_aux attempts alone hold 34.1%.
- Derived from these totals: an S-attempt costs 431 JVPs on average, and any other attempt 138.

Source: `descriptive.json` (`predictions.P5`, `outcomes`).

**3. What fails.**

| Case | S_aux | S_pri | S_both |
| --- | ---: | ---: | ---: |
| BDF2 1e-4 | 7,248 (95.0%) | 2 | 381 (5.0%) |
| BDF2 1e-6 | 7,479 (96.3%) | 0 | 286 (3.7%) |
| CN 1e-4 | 2,636 (42.7%) | 0 | 3,531 (57.3%) |
| CN 1e-6 | 2,276 (42.6%) | 29 | 3,035 (56.8%) |

- **Pooled:** S_aux is 73.0%, inside the registered interval, and S_pri is 0.12%.
- **By method, the result is the reverse of the prediction.** The BDF2 primary almost never fails, while the CN primary fails in 57% of S-attempts.
- **A hypothesis, untested.** Core starts the CN primary and the BE auxiliary from the guarded explicit-Euler predictor (`_newton_start`), but the BDF2 primary from ratio-aware linear extrapolation (`_bdf2_predictor`).

Source: `descriptive.json` (`S_causes`).

**4. Stiffness.**
- AUC(h·ρ_last) = 0.9752648661 against AUC(h) = 0.9752648642 (difference 2.0e-9), on the same 64,651 attempts. ρ_last's standardized coefficient in M1 is 0.03.
- The failure boundary h_50 is 0.0232 and 0.0226 for BDF2 (rtol 1e-4, 1e-6), and 0.0329 and 0.0369 for CN, a spread of 1.63×.
- At 128², the ratio of h_50 to its 64² value is 1.65 and 1.47 for BDF2, and 0.87 and 0.87 for CN.

Source: `descriptive.json` (`predictions.P3`, `predictions.P7`); `outcome_model.json` (`models.M1.fit`).

## Why G1 failed
| Model | Pooled LOTO log-loss | LOTO AUC (BDF2 1e-4, BDF2 1e-6, CN 1e-4, CN 1e-6) | Calibration maximum (same order) |
| --- | ---: | --- | --- |
| M0: log h, stage | 0.1836 | 0.959, 0.976, 0.996, 0.994 | 0.144, 0.209, 0.407, 0.377 |
| M1: + log ρ_last | 0.1836 | the same | the same |
| M2 (selected): + K_prev, exhausted_prev, log(h/h_prev) | 0.1347 | 0.971, 0.983, 0.997, 0.997 | 0.197, 0.161, 0.517, 0.277 |

Source: `outcome_model.json` (`models.*.folds[*].auc`, `calibration_bins`, `pooled_loto_log_loss`); bins with at least 100 attempts, equal-width in predicted probability.

- **No registered model passes,** so the failure does not come from selecting M2.
- **The failure boundary is sharp but moves between trajectories.** The AUC is 0.96–1.00 within a trajectory, while h_50 differs by up to 1.64× between them. With a boundary this steep, that shift puts the predicted probabilities near the boundary off by 0.14–0.52 [informal].
- **So on this problem,** an out-of-trajectory model cannot place the boundary precisely enough to rank rules near it, and rules have to be compared online.
- **A second, separate flaw (Claude's design error).** M2's extra features encode the controller's own state: a growth attempt has h/h_prev ≈ 5, and its coefficient is +1.45 standardized.
  - So even a calibrated M2 would have predicted too few failures for rules that limit growth (H1, M, G(2), K).
  - A future replay must restrict the model to features the arms cannot change, or model that dependence explicitly.
  - h/h_prev may also matter physically through BDF2's extrapolated start; the records cannot separate the two.

## Registered predictions
| Prediction | Measured | Outcome |
| --- | --- | --- |
| P1: S_aux 52–80%; S_pri ≤ 5%; S_aux share larger for CN | 73.0%; 0.12%; smaller for CN at both rtol | False (third part, reversed) |
| P2: g = 1 ≥ 80% and median r in [1, 1.25] at 1e-4; g = 1 lower at 1e-6 | 97.6%, 1.125; CN 99.5% → 98.8%, BDF2 96.07% → 96.17% | False (BDF2's 1e-6 part, by 0.1 point) |
| P3: AUC(σ̂) ≤ AUC(h) + 0.005; h_50 spread ≤ 2 | agree to 8 decimals (difference 2.0e-9); 1.63 | True |
| P4: M2 improves log-loss over M1 by < 2% | 26.7% | False |
| P5: S ≥ 50% of JVPs; S_aux auxiliary ≥ 15% | 69.0%; 34.1% | True |
| P6: rule contrasts | not run (G1) | Not assessable |
| P7: 128²/64² h_50 within 1.5× | BDF2 1e-4 at 1.65 | False |

Source: `descriptive.json` (`predictions`).

## Claude's errors
1. **P1's rationale.** The ratio of implicit coefficients predicted the CN–BDF2 difference in the wrong direction. The Newton start is the candidate explanation, and it is untested.
2. **The outcome-model family** admitted features set by the controller, and the model was selected by log-loss alone.
3. **G1's expectation.** The gate did its job, but the expectation that any outcome model could pass it was wrong for a sharp, shifting boundary.
4. **"Decile bins" was ambiguous.** Codex used equal-width bins in predicted probability. The margins (0.14–0.52) make the outcome insensitive to that choice in practice, but this was not checked.

## What follows
- **Under section 8,** if Georgios chooses to go on, PC-C1 runs online with the literature defaults: H1, M(0.7, 5, 1.2) and C_fixed(150). The remaining registered C_fixed caps can be added, because C_fixed is `dt_max` and needs no code.
- **The exploratory addendum** (`EXPLORATORY.md`, post hoc and not registered) reports:
  - how the failing solves fail;
  - the shape of the cycle;
  - the work per attempt class;
  - failure rates at matched h, for growth attempts against other attempts.

## Scope and caveats
- **One problem:** Schnakenberg at γ = 1000; 64² with four trajectories and one seed, and 128² for P7 only.
- **Descriptive only.** The descriptive results are counts on these records. Their mechanism statements are labelled [informal] or as hypotheses.
- **No counterfactual statement** about any rule is made here.
