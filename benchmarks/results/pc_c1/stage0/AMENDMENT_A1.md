# PC-C1 Stage 0, amendment A1: after the S0.1 failure

**Status.** For registration next to the unchanged protocol v0.2 (d95d36a) and its erratum (7334094). Claude wrote it on 20 Dec 2026, before any S0.1b run.

The conflict rule applies to this amendment as it does to the protocol:
- a **blocking conflict** stops the work;
- a **wording-only conflict** goes verbatim into `PROTOCOL_ERRATA.md`.

## 1. The recorded S0.1 outcome
**Fail, bitwise, on the first cell:** 64² CN at rtol 1e-4, seed 42, K0. Hosted run 50671502916, on an AMD EPYC 9V74.
- **The first difference** is at attempt ID 2, in `error_ratio`: 70.35439848715527 on side (i), the PC-M2 harness at 5a6d87b, against 70.35439848715525 on side (ii), the port at fcdc38c. Every earlier field and attempt is equal.
- **The instruments** are not the cause. The attribution run with instruments off gave the same difference, and its projection equals side (ii)'s.
- **Side (ii) equals the 1.3.2 core driver** in endpoint and counts.
- **Side (i) reproduced** the frozen PC-M2 stream: SHA-256 `9f9bcda0…`.

| Run | Accepted / rejected | Final time | Endpoint SHA-256 prefix | Wall seconds |
| --- | ---: | ---: | --- | ---: |
| PC-M2, 5a6d87b | 6,293 / 6,171 | 100 | `583fa5f10d3d` | 843.48 |
| Port, fcdc38c, instruments on | 6,050 / 5,908 | 100 | `982fa2e150bc` | 787.40 |
| Port, fcdc38c, instruments off | 6,050 / 5,908 | 100 | `982fa2e150bc` | 757.92 |

The other S0.1 cells, S0.6 and waves 2–3 did not run. S0.2 passed in full (commit fcf8a0a).

## 2. Interpretation, to be tested
The port reproduces the 1.3.2 core driver exactly, so the difference lies in core between 5a6d87b and fcdc38c, not in the port. On this path, none of the code changes in that range should change a value in exact arithmetic.
- **`scaled_error_norm`** (`moljax/core/state.py`) now computes `jnp.where(err_int == 0, 0.0, err_int / scale)` before the sum of squares.
  - With atol = 0.01·rtol > 0 the scale is positive, so the values are unchanged.
  - The evaluation, and possibly the fused reduction, differ. That is a candidate for a difference of a few ulps in `error_ratio`.
- **`_rhs_like`** casts the RHS (`newton_krylov.py`) and the predictor (`stepping.py`) to each field's own dtype, so in float64 it casts to the same dtype.
- **The zero-pivot guard** before GMRES's triangular solve. It changes no value when no pivot is zero.
- **The dt₀ clip** to [`dt_min`, `dt_max`]. dt₀ = 0.01 is inside, so the clip changes nothing.
- **`model.py`'s float64-time handling** (87332c1).

Claude expects one of these to change only the floating-point evaluation order. The attempt-by-attempt divergence that follows (−3.9% accepted, −4.3% rejected) would then show that the step sequence responds chaotically to rounding-level perturbations. S0.1b and S0.1c test both statements.

## 3. S0.1b: attribution (hosted, short runs)
**Runs.** 64² CN at rtol 1e-4, seed 42, K0, from t = 0, to attempt ID 10. Each variant runs in a fresh process in one hosted job, with the pinned packages.
- **V0:** the PC-M2 harness at 5a6d87b, unmodified.
- **V1:** the port harness on core files from 5a6d87b. This checks the port's fidelity.
- **V2:** the port harness at fcdc38c, which is side (ii).
- **Hunk reversions:** V2 with exactly one candidate hunk of §2 reverted, one variant per hunk.
- **The forward check:** V1 with only the culprit applied, once the culprit is known.

**Mechanics.**
- Variants run in a scratch worktree with the harness's core pins relaxed there only. The registered harness and pins stay unchanged.
- Each variant records its core file SHA-256 values and the reverted or applied hunk.
- **Compared per attempt:** every PC-M2 projection field, plus SHA-256 hashes of the primary and auxiliary solutions and of the error-estimate input, where the port can read them.
- **Path facts recorded during V2:**
  - the number of zero `err_int` entries and of zero scales;
  - whether any zero pivot occurred;
  - whether the dt₀ clip changed dt₀;
  - the dtypes on each side of every cast.

**Outcome classes and decisions.** They are fixed now.
- **Neutral.** V1 = V0, and one hunk of §2 (or a set of them) is minimal for equality: its reversion makes V2 equal V0 to attempt 10, and the forward check reproduces V2's difference. The path facts must also show that the hunk changes no value on this path. Then the base 1.3.2 is confirmed. The PC-M2 and PC-C0 streams become statistical baselines, not bitwise ones, and Stage 0 continues with S0.1c.
- **Port defect.** V1 ≠ V0. STOP and report the first difference. The port is fixed before anything else.
- **Semantic, or unresolved.** A hunk changes a value or a branch on this path, or no minimal set restores equality. STOP for Claude.

## 4. S0.1c: the realization spread, and the gates kept (one hosted job, after S0.1b is neutral)
- **The runs.** All four 64² K0 seed-42 cells on both sides (the first cell again included), plus the 1.3.2 core driver for each cell.
- **The gates kept from S0.1,** for every cell:
  - the port side, instruments on, equals the 1.3.2 core driver in status, accepted, rejected, final time and endpoint SHA-256;
  - side (i) reproduces its frozen PC-M2 stream SHA-256.
- **S0.6, determinism,** in the same job: repeat the port's 64² CN rtol 1e-4 cell; the full streams must be byte-identical.
- **Reported per cell pair, descriptive and with no threshold:**
  - attempts, accepted, S, E and JVPs, and their relative differences;
  - the S-cause shares (S_aux, S_pri, S_both);
  - the share of gap-1 failure pairs, and the median anchor ratio;
  - the endpoints' per-field relative ∞-difference. If side (i) cannot save its endpoint without a change to its files, a wrapper outside them may save it.

  These four pairs are the first measurement of how far a rounding-level perturbation alone moves the work metrics. Stage 1 must set its decision thresholds above this spread; the rule is fixed in Stage 1.
- **The report-only comparison:** the logged pre-hook dt against PC-C0's `proposal()` reconstruction, on every port stream.

## 5. Then, as registered
Waves 2, 3a and 3b run as in v0.2 once S0.1c completes and its gates pass. S0.1's bitwise gate is replaced by S0.1b's neutral decision. Every other gate and stop of v0.2 stands.

## 6. Read-only analysis when laptop admission fails
A read-only analysis that needs no laptop state may run in a hosted analysis job instead, after two failed admissions. Examples are the report-only comparison and the table generation. The admission rule itself is unchanged.
