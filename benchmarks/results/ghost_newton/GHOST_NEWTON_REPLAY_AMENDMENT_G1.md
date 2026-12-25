# Newton-level ghost replay: Amendment G1

**Status.** Amends `GHOST_NEWTON_REPLAY_PROTOCOL.md` (v2, SHA-256 `dd4f6d1a2ee4fd3a603b9f55422674382eadcf96faa327448b259b8d3177a03f`) and its errata. v2 stays as registered; where the two differ, this amendment governs. A wording conflict found before the run goes verbatim into `PROTOCOL_ERRATA.md`.

**When it was written.** After gate G-L was run and failed (22 of 71 first-iteration systems passed), and before G-S, any arm or the ghost-growth check was run. No arm's result had been seen.

## 1. Why G-L failed
G-L compared the first Newton right-hand side with one rebuilt from the stored first iterate, and required a relative distance of at most 1e-12.

- **The reference is a cancelling quantity.** Its 2-norm falls toward the Newton tolerance, 1e-8, as the state settles. Its rounding error does not fall with it. That error follows the size of the residual's terms, of which h·Λ·‖Y‖ is the largest on the interior.
- **The recorded pattern agrees.** The largest distances, up to 1.85e-2, are BDF2 primary solves: their start is the extrapolated point, so their first residual is the smallest. The other solves start from y + h·f(y). Their distances are at most 1.5e-7 on the BDF2 trajectories and 2.9e-11 on the CN trajectories.
- **An exploratory check on another machine reproduces the size** (core `c5f180e`, 64², BDF2, rtol 1e-4, t = 20, h = 0.02): the primary's first residual was 3.5e-9, and a one-ulp change of its iterate moved it by 2.1e-10, a relative change of 5.8e-2.
- So the gate asked for more than float64 can give. It did not test the loading.

## 2. G-L, replaced
At `6cbc061`, with the recorded A0 settings. ε₆₄ = 2⁻⁵². Λ = 8·D_max/Δx², which is 1,310,720 here. Norms are 2-norms over both fields; "padded" includes the ghost entries.

- **Identifiers.** As in v2: the Stage A digest and the saved input and replay identifiers must match.
- **Starts.** For each of the 71 systems, N0's Newton start is compared with the stored first iterate over the padded state. The distance must be at most 4·ε₆₄·S₀.
  - BDF2 primary: S₀ = (1 + ω)·‖yₙ‖ + ω·‖yₙ₋₁‖, padded.
  - All other solves: S₀ = ‖yₙ‖ + ‖h·F(yₙ)‖, padded, plus h·Λ·‖yₙ‖ over the interior.
- **Residuals.** The first right-hand side is compared with the one rebuilt from the stored iterate Y, as in v2. The distance must be at most 4·ε₆₄·S₁.
  - S₁ is the sum of the padded 2-norms of the residual's terms without h·F, plus ‖h·F(Y)‖ over the ghost entries, plus h·Λ·‖Y‖ over the interior. CN uses h/2 for h in the terms at Y, and adds the same terms at yₙ.
- **Recorded for every system:** both distances, both scales and their ratios, with the interior and ghost parts of the distances shown separately.

If any fails, STOP.

**The constant 4.** In the exploratory check above, one-ulp changes of the iterate moved the right-hand side by at most 0.41·ε₆₄·S₁, for h = 0.001–1 and ghost values up to those of t = 100 (extended linearly from t = 10). A wrong step, state or history changes the ghost terms by an amount far above the tolerance, since stored ghost values grow by about 4,566 per time unit.

**Listed, not gated:** as in v2. The rerun differed from the archive in five Newton counts, all in solves that did not converge in either run.

## 3. Realizations (added to v2 §4 and §5)
Near the Krylov budget, a one-ulp change can alter a Newton count or an outcome. The five mismatches show it. So each comparison needs the size of that effect.

- **Realization 0** uses the archived inputs.
- **Realizations 1–4** multiply each padded entry of yₙ, and of yₙ₋₁ for BDF2, by 1 + δ·ε₆₄. δ is drawn uniformly from {−1, 0, 1} with NumPy `default_rng([20261225, k, r])`, where k is the attempt's index in (case, attempt) order and r is the realization; yₙ is drawn before yₙ₋₁, and u before v.
- **All arms and both settings of a realization use the same perturbed inputs.** N3's ghost alignment is applied after the perturbation. The reference Y\* is computed once, from realization 0.
- **Reporting.**
  - Per arm and setting, the summaries of v2 §5 are given for realization 0 and as the minimum, median and maximum over the five.
  - The paired differences against N0 are formed within a realization.
  - An arm's count of accepted attempts is described as separated from N0's only if the two ranges over the five realizations do not overlap.

## 4. The ghost-growth check (v2 §5)
Both runs are made in five realizations: the initial state unchanged, and four one-ulp perturbations drawn with `default_rng([20261225, 1000, r])` in the order of §3. Core and the wrapper share the perturbed initial state. The solver-failure rejections are given as ranges. The rest is unchanged.

## 5. One added measurement
**The floor of the ghost rows.** Stored ghost values of size G put a rounding error of about ε₆₄·G on each ghost entry of the residual. This grows with time, while the Newton tolerance is fixed. For each solve of N0, the interior and ghost parts of the first and last residual norms are recorded, with the largest stored ghost value. Descriptive only.

An exploratory check gives the scale to expect: with the ghosts of a settled 64² state extended linearly in time, CN and backward Euler with h = 0.001 and 0.004 ended Newton at residuals of about 1.4e-9 to 1.9e-9 at t = 1,000 and 3.9e-9 to 4.4e-9 at t = 3,000, and failed at t = 10,000. At t ≤ 100 the effect is far below the tolerance.

## 6. Cost and order
- After the gates, time the first two attempts over all arms, settings and realizations, and project the total. If it exceeds 6 laptop hours, reduce the realizations to three (0–2) for all attempts and record that; if it still exceeds 6 hours, STOP.
- Write each attempt's record as it completes, so that an interrupted run resumes.
- Then v2 §7 from step 3.
