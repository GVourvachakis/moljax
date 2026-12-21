# PC-C1 Stage 0, amendment A4: the G1 stop, trajectory comparison in place of RL, and S0.1c″

**Status.** For registration next to protocol v0.2 (d95d36a), its errata, A1 (9e9cc85), A2 (2ce9455) and A3 revision 1 (50a5773). Claude wrote it on 21 Dec 2026, after hosted run 50700047879 (results at 23f5842) and before any run it specifies.

**Revision 1** (21 Dec, before registration) follows Codex's summary audit. It corrects:
- §2.2: the confirmed controller facts;
- §2.3: the replay matches PC-M2's D4 record and WP3's Xeon record, not the frozen D1 run;
- §2.5 and §7: the CN rtol 1e-6 JVP range;
- §3: Claude's two further errors.

No decision, run or gate changes.

The conflict rule applies:
- a **blocking conflict** stops the work;
- a **wording-only conflict** goes into `PROTOCOL_ERRATA.md`.

## 1. The recorded A3 outcome
**G1 failed** in the 64² BDF2 cell at rtol 1e-4, at attempt k* = 0.
- **The two rows.** The frozen row (AMD EPYC 7763) and the replay row (AMD EPYC 9V45) give `error_ratio` 157.4086339639162 against 157.40862922706015. That is 3.0e-8 relative, above RL's 1e-10.
- **The other jobs.** The default fail-fast matrix then cancelled the other three jobs.
- **What ran:**
  - every cell: run 1 (moljax 1.3.2) and run 2 at dt₀ = 0.01;
  - two cells: G4.

  G2, G3, run 4, the pre-hook comparison and waves 2–3 did not run.

## 2. What the evidence shows (checked by Claude at 23f5842 and in earlier records)
1. **Attempt 0 is a failed, S-rejected attempt.** Attempt 0 is the BDF2 start-up attempt, whose primary is CN, and both of its solves failed in both runs.
   - **Counts and flags agree:** 10 Newton iterations, 600 Krylov iterations, Krylov budget exhausted, `converged` false, cause S.
   - **Only float values differ:**
     - the primary residual, by 1.3e-5 relative;
     - the auxiliary residual, by 1.1e-4;
     - the error ratio, by 3.0e-8.
2. **The controller discards that difference.** With the `PIDParams` defaults, the rejection factor is 0.9·r^(−0.35): safety 0.9, kI 0.7 divided by order 2, floored at `min_factor` 0.2.
   - It is at its floor for every r ≥ 73.5058, and r ≈ 157.4 in both runs.
   - Codex confirmed that the cell uses these defaults, and that both recorded streams cut h from 0.01 to 0.0005 after attempt 0. That is 0.2, times the failed-solve shrink of 0.5, times the driver's halving of 0.5.
   - So the attempt-0 difference does not reach the next step.
3. **The replay is a different realization from the frozen D1 run.** It matches two other recorded runs of this cell.

| 64² BDF2, rtol 1e-4 | Accepted / rejected | Endpoint SHA-256 prefix |
| --- | ---: | --- |
| Frozen PC-M2 D1 (AMD EPYC 7763), the stream G1 used | 7,655 / 7,635 | `90f5e465fb08` |
| A3 replay of PC-M2 (AMD EPYC 9V45) | 7,579 / 7,554 | `7650e16345d3` |
| PC-M2 D4 record; WP3 CPU counts on an Intel Xeon 6975P-C (`cpu_seed42_counts.json`, record 3) | 7,579 / 7,554 | `7650e16345d3` |

   - D1's 15,290 attempts are the row count S0.2 used for this cell.
   - **The runs part later.** Since both runs take the same step after attempt 0, the replay and D1 part at a later attempt. §5's comparison locates where.
   - **How it reads.** The same harness and the same cell already gave more than one realization within PC-M2's own records (D1 against D4). That fits A3 §4's reading of the frozen streams as one realization among several.
4. **The port reproduces moljax 1.3.2 in every Stage 0 cell.** Run 1 = run 2 in all five fields in all four 64² cells: CN and BDF2, rtol 1e-4 and 1e-6, on AMD EPYC 9V74 and 9V45. With A2's (c) = (d), this is the fidelity result. It makes G3, the port on 5a6d87b against PC-M2, redundant for its purpose.
5. **A single one-ulp perturbation changes the run.**
   - **One executable verified** (G4), in CN rtol 1e-6 and BDF2 rtol 1e-4: each one-ulp dt₀ shift gave a distinct run.
   - **One executable not verified**, in the other two cells: the one-ulp shift run was also distinct.
   - **The ranges over the port runs (23f5842):**

| Cell | Port runs | Accepted | Rejected | JVPs |
| --- | ---: | --- | --- | --- |
| CN 1e-4 | 2 | 6,050–6,179 (2.1%) | 5,908–6,049 (2.4%) | 3,877,580–4,284,730 (10.5%) |
| CN 1e-6 | 3 | 10,483–11,511 (9.8%) | 5,029–6,138 (22.1%) | 3,933,884–4,539,716 (15.4%) |
| BDF2 1e-4 | 3 | 7,712–8,039 (4.2%) | 7,697–8,049 (4.6%) | 3,867,037–4,172,682 (7.9%) |
| BDF2 1e-6 | 2 | 12,982–13,333 (2.7%) | 7,717–8,095 (4.9%) | 4,068,464–4,069,344 (0.02%) |

## 3. Claude's error
RL's condition (b) rested on "a first difference that comes from rounding sits in the last digits". That holds only where the first difference arises in a direct computation, as in A1.
- **Here it arose inside two failed iterative solves.** Ten Newton iterations and 600 Krylov iterations amplified a host-level rounding difference to 1e-5–1e-4 in the residuals and 3e-8 in the error ratio.
- **The general lesson.** In this system, no magnitude threshold separates rounding from semantics.
- **What does separate them:** whether the controller made the same decisions, and whether the result is the same. That means the trajectory and the endpoint, not the diagnostics of failed solves.

**Two further errors in the first draft of A4,** both caught by Codex's audit:
- **The wrong record.** §2.3 quoted the counts of PC-M2's D4 record as those of the frozen D1 run, without checking that the record was the run behind G1's stream.
- **A truncated read.** §2.5 gave the CN rtol 1e-6 JVPs as "not in the table", from a cut-off read of the tables. This repeats the truncated-grep lesson.

## 4. Decisions (made after this stop, and stated as such)
- **Withdrawn:** RL (A3 §5.1) and gates G1 and G3. Run 4 is dropped.
- **Trajectory comparison.** The trajectory comparison TC (§5.1) replaces RL wherever streams are compared. It is a report, not a gate.
- **Fidelity** rests on the full-run five-field equality of run 1 and run 2 in all four cells (§2.4) and on A2's (c) = (d). S0.1c″ reports it again.
- **Matrix jobs** run with `fail-fast: false`. A gate failure in one cell is recorded and blocks waves 2–3, but cancels no other cell.
- **No bias toward any arm.** No arm has run, so these decisions cannot favour an arm.

## 5. S0.1c″ (replaces A3 §§5.1–5.4)
### 5.1 Trajectory comparison TC (report only)
For two streams of one cell, the trajectory of each attempt is: id, stage, accepted, cause, status, terminal status, t and h. It is compared exactly, together with the endpoint SHA-256 wherever both runs have one. There are two outcomes.
- **Same trajectory:** every attempt's trajectory fields are equal, and so are the endpoints. Report:
  - the number of rows whose other fields differ, and which fields;
  - each float field's largest relative difference;
  - how many differing rows are accepted attempts, and how many have both solves converged.
- **Different realization:** report the first diverging attempt and its fields.

### 5.2 The runs
Each 64² K0 seed-42 cell gets one hosted job, in a matrix with `fail-fast: false`.
1. **moljax `adaptive_integrate` at fcdc38c.**
2. **The port at fcdc38c, instruments on, in one process,** at dt₀ = 0.01, then one and two ulps above, passed as Python floats (as in A3).
3. **The PC-M2 harness at 5a6d87b.**
4. **K1** (`NKParams(restart=50)`): moljax at fcdc38c, and the port at dt₀ = 0.01.
5. **S0.6, in the CN rtol 1e-4 job only:** run 2 at dt₀ = 0.01, repeated in a fresh process.

Record the runner CPU model, and the cell's `PIDParams` (safety, kI, controller order, min_factor), per job.

### 5.3 The gates
- **G2:** the S0.6 pair is byte-identical.
- **G4:** run 2's three calls have one lowered-text SHA-256, in every cell.

### 5.4 Reported, with no gate
- **Five fields:** run 1 against run 2, and K1 moljax against K1 port.
- **TC:** run 3 against the frozen stream, and run 3 against run 2.
- **The distinct realizations** per cell, by endpoint SHA-256, and which runs coincide.
- **The spread** as A3 §5.4 defines it, in two groups:
  - (i) within one program: run 2's three dt₀ values;
  - (ii) all distinct K0 realizations.
- **The pre-hook dt comparison** on every port stream, as in A1 §6.

## 6. Then, as registered
- **Waves 2, 3a and 3b** run as in v0.2 after G2 and G4 pass.
- **The analysis job** follows A1 §6.

## 7. Recorded for Stage 1 (adds to A2 §6 and A3 §7)
- **The spread is large.** In CN rtol 1e-6, where one executable was verified, one-ulp dt₀ shifts moved JVPs by 15.4% and rejections by 22.1% (§2.5). In CN rtol 1e-4, where one executable was not verified, JVPs moved by 10.5%.
  - Stage 1 sets its replicate count, and judges any arm effect, against the spread that S0.1c″ measures.
  - Effects smaller than the spread are reported as not resolved.
- **What is compared.** Arms are compared on trajectories, work and accuracy, never on diagnostic values of failed solves.
