# PC-C1 Stage 0, amendment A3: the R2 stop, what it shows, and fidelity checks that tolerate rounding

**Status.** For registration next to protocol v0.2 (d95d36a), its errata, A1 (9e9cc85) and A2 (2ce9455). Claude wrote it on 21 Dec 2026, after D1 and D2 (hosted run 50685568650, `driver_fidelity.json` at d10d9e7) and before any run it specifies.

**Revision 1** (21 Dec, before registration). This revision follows Codex's pre-registration audit. It makes two changes:
- §5.1 states how RL treats the checksum fields in the projection;
- §2 marks the attempt-2 values of the two plain drivers as inferred.

Nothing else changes.

The conflict rule applies:
- a **blocking conflict** stops the work;
- a **wording-only conflict** goes into `PROTOCOL_ERRATA.md`.

## 1. The recorded A2 outcome
**D1.** On V1's attempt-2 inputs (hashes matching A1), `scaled_error_norm` gave 70.354398487155265 eagerly and under `jax.jit`, and 70.354398487155251 inside both one-iteration `lax.while_loop` contexts. These are adjacent binary64 values, one ulp apart. Codex's A2 erratum ("one ulp", not two) is accepted.

**D2.** Cell 64² CN, rtol 1e-4, seed 42, K0; one AMD EPYC 9V74 runner.

| Run | Status | Accepted / rejected | Endpoint SHA-256 prefix |
| --- | --- | ---: | --- |
| (a) moljax `adaptive_integrate`, 5a6d87b | SUCCESS | 6,293 / 6,171 | `583fa5f10d3d` |
| (b) port, 5a6d87b | SUCCESS | 6,050 / 5,908 | `982fa2e150bc` |
| (c) moljax `adaptive_integrate`, fcdc38c | SUCCESS | 6,050 / 5,908 | `982fa2e150bc` |
| (d) port, fcdc38c | SUCCESS | 6,050 / 5,908 | `982fa2e150bc` |

V0 = (a), (c) = (d) and (b) = (d) in all five registered fields, and the streams of (b) and (d) are byte-identical. (a) ≠ (b), so the decision was **R2**.

## 2. What the code shows (checked by Claude at d10d9e7)
- **The port clones the driver of whichever core is imported.** `pc_c1_observer.build_driver` takes `stepping._build_adaptive_driver`'s source with `inspect.getsource` and applies anchor-checked edits. The edits add solve outputs, callbacks, a carry and the hook. With `arm=None` the hook leaves the step size unchanged.
- **So (b) ran 5a6d87b's driver plus the port's edits.** `pc_c1_a2.py` ran it in a 5a6d87b worktree, with that worktree on `PYTHONPATH` and the pins relaxed there only. It did not run 1.3.2 code.
- **At both revisions** the driver is `jax.jit(run)` around a `lax.while_loop`, and dt₀ is a traced argument of `run(y0, t0, t_end, dt0)`.

So five compiled programs ran this cell, and at attempt 2 each gave one of two adjacent values:
- **one value** from moljax at 5a6d87b and from the PC-M2 harness;
- **the other** from the port on either core and from moljax at 1.3.2.

The attempt-2 values were read only from the PC-M2 harness (V0) and the port (V1, V2). The two plain moljax drivers record no attempt stream; D2 measured only their five final fields. Their attempt-2 values are therefore inferred from the five-field matches: (a) = V0 and (c) = (b).

## 3. Established, inferred and open
**Established:**
1. On fixed inputs, `scaled_error_norm` returns one of two adjacent binary64 values, depending on the compiled program around it (D1).
2. The port on 1.3.2 reproduces moljax 1.3.2's own driver bitwise over the full run in this cell ((c) = (d)).
3. The port's full stream is byte-identical on both cores ((b) = (d)). So in the port's program the 1.3.2 changes alter no value in this cell.
4. The PC-M2 harness reproduces moljax 5a6d87b's own driver in the five fields (V0 = (a)).
5. moljax's own driver gives different full runs at 5a6d87b and at 1.3.2 in this cell ((a) ≠ (c)). Both end in SUCCESS at T = 100: 6,293 / 6,171 against 6,050 / 5,908.

**Inferred.** Item 5 is a change of rounding, not of semantics.
- (a) = V0 and (c) = (b) in the five fields, the endpoint SHA-256 included.
- A1 found V0 and V1 bitwise identical in every primary, auxiliary and error-estimate vector through attempt 10, first differing by one ulp in this scalar.
- The link is the five-field equality, because moljax's own driver records no attempt stream.

**Open, and not pursued:**
- **Which 1.3.2 change** moved moljax's own driver into the other rounding outcome. No decision depends on it.
- **Whether one one-ulp perturbation alone** gives a different run. S0.1 compared two programs, which differ in many evaluations, not one (Codex's A2 erratum). The dt₀ replicates of §5 test exactly this, within one program.

**Claude's error.** R1 required (b) = (a): that adding the port's edits leaves the norm in the same rounding outcome.
- D1, which A2 made the condition for continuing, says that cannot be assumed. R1 therefore contradicted A2's own reading.
- A fidelity test that does not depend on rounding luck has two parts:
  - (i) equality with moljax's own driver at the base the study uses. It holds here ((c) = (d)).
  - (ii) a check of the port's edits that tolerates rounding. This part is new, in §5.

## 4. Decisions (made after D1 and D2, and stated as such)
- **Reclassified.** The S0.1, S0.1b and R2 stops are reclassified as harness-program rounding.
- **The base.** 1.3.2 is confirmed. The instrument for Stages 0 and 1 is the port on 1.3.2.
- **The PC-M2 and PC-C0 streams** are a rounding-level realization of the 5a6d87b driver.
  - They remain valid descriptions of those runs, and count as realizations in the spread.
  - They are never a bitwise reference for 1.3.2 runs.
- **No bias toward any arm.** No arm has run, and every result so far is baseline-only, so these decisions cannot favour an arm.

## 5. S0.1c′, revised (replaces A2 §4)
### 5.1 The rounding-level rule RL
Two attempt streams X and Y of one cell are compared on the PC-M2 projection.
- **Identical:** the projections are byte-identical.
- **Rounding realization:** at the first differing attempt k*, both of these hold:
  - (a) every non-float field agrees exactly: stage, accepted, cause, status, terminal status, and every integer, boolean, string and null field of both solves;
  - (b) t, h, h_prev, error_ratio, raw_error_ratio and h_rho each agree within relative 1e-10, or are equal (null included).

  The solves' float fields, such as residual norms, are reported and not tested. Near convergence they are differences of nearly equal numbers, so they amplify rounding.

  **Checksum fields.** Every string field that is a digest of other values counts as a checksum field. Examples are `primary_stats_sha256` and `auxiliary_stats_sha256`, which hash the solve statistics, `final_res_norm` included.
  - They count when locating k*, and their values at k* are reported.
  - They are excluded from condition (a), so that solve float fields are not required to agree indirectly through their checksums.
  - A checksum field present in one row at k* and absent from the other is reported and does not by itself fail (a).
- **Otherwise: STOP.**

**Rationale** (Claude's choice, stated now). A first difference that comes from rounding sits in the last digits; in A1 it was 2e-16 relative. A semantic change shows as a changed count, flag or cause, or as a value difference of tolerance size or larger. 1e-10 sits orders of magnitude from both.

### 5.2 The runs
Each cell gets one hosted job: the four 64² K0 seed-42 cells, CN and BDF2 at rtol 1e-4 and 1e-6.
1. **moljax's `adaptive_integrate` at fcdc38c.**
2. **The port at fcdc38c, instruments on, in one process,** at three dt₀ values: 0.01, then one and two ulps above (`float(np.nextafter(·, inf))`, applied once and twice).
   - dt₀ is passed as a Python float all three times, so that all three run one compiled executable.
   - **Check:** the driver's lowered text has a single SHA-256 for the three calls.
3. **The PC-M2 harness at 5a6d87b.**
4. **The port at 5a6d87b,** instruments on, dt₀ = 0.01. It runs in a scratch worktree with the pins relaxed there only, as in A2.
5. **S0.6, in the CN rtol 1e-4 job only:** run 2 at dt₀ = 0.01, repeated in a fresh process.

**Also:**
- **The runner.** The runner CPU model is recorded for each job.
- **Splitting.** If a job would exceed the hosted time limit, Codex may split one cell's runs across jobs. Runs 3 and 4 stay in one job.

### 5.3 The gates
- **G1, PC-M2 reproducibility.** Run 3's stream equals its frozen SHA-256.
  - If it does not, apply RL against the frozen stream: a rounding realization passes, recorded as a cross-host realization.
  - Otherwise STOP.
- **G2, S0.6.** In the CN rtol 1e-4 job, the two runs are byte-identical.
- **G3, the port's edits.** Apply RL between run 4 and run 3. They share the core and the job, and differ only in the harness.
- **G4, one executable.** Run 2's three calls compile once (§5.2 check).

### 5.4 Reported, with no gate
- **Run 1 against run 2 at dt₀ = 0.01:** the five fields, and whether they agree bitwise.
- **Run 4 against run 2:** identical, or k* with its differing fields. The 1.3.2 changes are moljax's intended behaviour, so a difference here is not a port defect.
- **The distinct realizations** per cell among runs 1–4, by endpoint SHA-256, and which runs coincide.
- **The spread**, in two groups:
  - (i) within one program: run 2's three dt₀ values;
  - (ii) all distinct realizations.

  For each group:
  - attempts, accepted, S, E and JVPs, where a stream exists (run 1 gives only the five fields);
  - the S-cause shares, the gap-1 share and the median anchor ratio;
  - each endpoint's per-field relative ∞-difference from run 2 at dt₀ = 0.01.
- **The pre-hook dt comparison** on every port stream, as in A1 §6.

## 6. Then, as registered
- **Waves 2, 3a and 3b** run as in v0.2 after G1–G4 pass.
- **The analysis job** follows A1 §6.

## 7. Recorded for Stage 1 (adds to A2 §6)
- **One program.** Every arm, B included, runs one compiled program. Arm parameters and dt₀ are traced values of a fixed type, checked as in §5.2.
- **The replicate.** The unit is a rounding-level perturbation within that program. Stage 1 fixes how many, and which perturbation, from §5.4(i).
- **No pairing.** Replicates of different arms are not paired: the trajectories diverge, so pairing carries no information. Stage 1 compares arms through each arm's distribution over replicates.
- **Hosts.** The runner CPU model is recorded per run. Cross-host differences are realizations of the same kind.
