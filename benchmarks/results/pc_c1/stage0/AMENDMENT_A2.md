# PC-C1 Stage 0, amendment A2: what the S0.1b stop shows, and the gate against moljax's own driver

**Status.** For registration next to protocol v0.2 (d95d36a), its errata, and A1 (9e9cc85). Claude wrote it on 20 Dec 2026, before any run it specifies.

The conflict rule applies:
- a **blocking conflict** stops the work;
- a **wording-only conflict** goes into `PROTOCOL_ERRATA.md`.

## 1. The recorded S0.1b outcome
A1 §3's decision was **port defect**. Hosted run 50681651891; record `attribution.json` at 9dbc9ba.
- **V1 against V0.** V1, the port on 5a6d87b, differs from V0, the PC-M2 harness on 5a6d87b. They first differ at attempt 2, in `error_ratio` and `raw_error_ratio`: 70.35439848715527 in V0 against …525 in V1.
- **V1 against V2.** V1 equals V2, the port on fcdc38c, through attempt 10.
- **The core files.** V0 and V1 have identical core files, all of them (`core_sha256`, state.py included).
- **The vectors.** The primary solution, the auxiliary solution and the error-estimate input have identical SHA-256 values in all four variants at all 11 attempts.
- **The path facts on V2.** No zero errors, no zero scales and no zero pivots over 90 GMRES cycles. dt₀ stayed 0.01, every cast was float64 to float64, and every `DT_TOO_SMALL` predicate was false.

## 2. What it establishes, and what remains open
**Established.**
- **No solve differs between the harnesses.** Through attempt 10, every primary and auxiliary solve and every error-estimate input is bitwise identical across both harnesses and both core versions.
- **The first difference is in one scalar** computed from identical inputs by the same core source, `scaled_error_norm` inside the `err_ratio` block that both harnesses clone. It amounts to 2 units in the last place.
- **The core change** 5a6d87b → fcdc38c alters nothing through attempt 10 (V1 = V2), and the path facts show that none of its hunks changes a value on this path.

**Inferred, and tested in §3.** The scalar differs because each harness compiles a different program, and XLA can fuse and order the norm's reduction differently in each. If so, bitwise equality between two different harness programs is not a test of fidelity. The ground truth is moljax's own driver.
- **Claude's error.** v0.2's S0.1 and A1's V1 test compared one harness with another harness. They should have compared each with moljax's own driver.

**Also shown, on the trajectory scale.** A 2-ulp difference in one rejected attempt's error ratio, with every solve identical, leads to a different full run: −3.9% accepted and −4.3% rejected in S0.1. The accept–reject dynamics amplify rounding-level perturbations. Stage 1 must therefore estimate its realization spread and use it.

## 3. D1 and D2: diagnostics (one hosted job; cell 64² CN, rtol 1e-4, seed 42, K0)
**D1, context dependence of the scalar.**
- From V1's attempt 2, save the error-estimate vector, the primary state that sets the weights, and the grid, atol and rtol.
- Evaluate `scaled_error_norm` from the 5a6d87b core on them in four ways: eagerly; under `jax.jit` alone; under `jax.jit` inside a `lax.while_loop` of one iteration; and inside a `lax.while_loop` that also carries an unrelated output.
- Report each value to 17 significant digits, against V0's …527 and V1's …525.
- **Reading:** if identical inputs and the same source give different values in different compiled programs, the inference of §2 holds. If every context gives one value, the harnesses must differ in input or code at this point. Then STOP: that is a port defect proper.

**D2, against moljax's own driver.** Full runs to T = 100, sequentially in the same job:
- (a) moljax's `adaptive_integrate` at 5a6d87b;
- (b) the port on 5a6d87b, which is V1, run in full;
- (c) moljax's `adaptive_integrate` at fcdc38c;
- (d) the port at fcdc38c, which is V2, run in full.

Compared, for (a) against (b), and (c) against (d): status, accepted, rejected, final time and endpoint SHA-256. V0's full run (6,293 / 6,171, endpoint `583fa5f10d3d…`) is compared with (a) for the record.

**Decisions,** fixed now:
- **R1, the port is faithful.** (b) = (a) and (d) = (c). The S0.1b stop is reclassified as "harness-program rounding". The PC-M2 harness's trajectories are then a rounding-level variant of moljax's own driver, and the port is not.
  - **The base.** If also (b) = (d), the 1.3.2 changes leave this run bitwise unchanged, and 1.3.2 is confirmed. If (b) ≠ (d), report the first differing attempt between them and the path facts there, and STOP for Claude.
- **R2, otherwise.** STOP for Claude, with the first difference of each failing comparison.

## 4. S0.1c′: the kept gates and the realization spread (replaces A1 §4; after R1 with (b) = (d))
**The runs.** One hosted job per 64² K0 seed-42 cell (four jobs). Each job runs:
- moljax's `adaptive_integrate` at fcdc38c;
- the port at fcdc38c, instruments on, with dt₀ = 0.01;
- the port with dt₀ one ulp and two ulps above 0.01 (`np.nextafter` applied once and twice). These are realizations that differ only at the rounding level, with model and code identical. **This replicate design is Claude's choice, stated now.**
- the PC-M2 harness at 5a6d87b.

**Gates:**
- in every cell, the port at dt₀ = 0.01 equals moljax's driver in status, accepted, rejected, final time and endpoint SHA-256;
- the PC-M2 run equals its frozen stream SHA-256;
- **S0.6:** in the CN rtol 1e-4 job, the port at dt₀ = 0.01 is repeated, and the full streams are byte-identical.

**Reported per cell, descriptive and with no threshold,** over the four realizations (port ×3, PC-M2 ×1):
- attempts, accepted, S, E and JVPs: the values, and the relative range;
- the S-cause shares (S_aux, S_pri, S_both);
- the gap-1 share, and the median anchor ratio;
- the endpoints' per-field relative ∞-difference from the port at dt₀ = 0.01.

Stage 1 sets its decision thresholds from this spread, by a rule fixed in Stage 1.

**The report-only comparison** of the logged pre-hook dt with PC-C0's reconstruction runs on every port stream, as in A1 §6.

## 5. Then, as registered
Waves 2, 3a and 3b run as in v0.2 after S0.1c′ passes its gates. S0.1's bitwise gate between harnesses is withdrawn. It is replaced by the gate against moljax's own driver: §3 R1 and §4.

## 6. Recorded now for Stage 1 (not executed in Stage 0)
- **One compiled program for every arm.** Arm parameters are runtime values, not static arguments, so B and the arms run the same compiled program and differ only through the rule.
- **Rounding-level replicates.** The dt₀-ulp replicates of §4, or a successor fixed in Stage 1, estimate the realization spread for each cell.
