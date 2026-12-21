# PC-C1 Stage 1 protocol v0.4: the online test of the step-size rules

**Status.** Protocol v0.4 for registration. It replaces v0.3 (SHA-256 `0968405c…`), v0.2 (SHA-256 `af4e1b19…`), v0.1 (SHA-256 `08414d47…`) and v0 (SHA-256 `7bd86626…`); none was registered. Only the changed passages are re-checked against the code before registration, under the usual rule:
- a **blocking conflict** stops the work;
- a **wording-only conflict** goes verbatim into `PROTOCOL_ERRATA.md`.

**Georgios's decisions (21 Dec):** the accuracy check of §5, a pilot before the full matrix, B/H1/M only at 128², and the controls with one replicate.

**Changes from v0.3.** The pilot pricing formula now states the method used for the recorded projections.

| v0.3 gap | v0.4 | Section |
| --- | --- | --- |
| The accepted-step count and the B6 unit price were not explicit | Round the cap's minimum step count up and price B6's prefix JVPs using the same Stage 0 rtol 1e-6 run's seconds per JVP. B8 remains ten times B6. | §3 |

**Changes from v0.2.** The pre-registration re-check found one blocking gap and one wording error. Both are adopted:

| v0.2 gap | v0.3 | Section |
| --- | --- | --- |
| The split pilot job gives two B6 timings, and §4 did not say which one prices 1b | The larger of the two, after censoring adjustment | §4 |
| G-E's hash was required of every run, the fidelity run included | Every instrumented run | §3 |
| Tool names in the text | Removed | Throughout |

**Changes from v0.1** (carried from v0.2). The pre-registration re-check found five blocking gaps and two wording errors. All are adopted:

| v0.1 gap | v0.2 | Section |
| --- | --- | --- |
| A split job's second half had no fidelity run, so G-F would fail it by design | The fidelity run is in both halves, after each half's B; the pilot split is fixed by name | §2, §3 |
| The carry self-check's direction was unspecified | Raw `relative_inf(coarse, fine)` per field | §5.2 |
| The full output schema was required of the fidelity run, which has no observer | The schema covers instrumented runs; the fidelity run records its five fields, wall time and host | §6, §8 |
| The 1b projection had no rule for a run with zero progress or never started; the seed-42 replicates and over-limit single-treatment jobs were unspecified | Projection unassessable, then HOLD; pilot replicate 0 counts; such jobs run unsplit under the deadlines | §4, §6 |
| §6's completion rule fixed T = 100, which no control has | Completion means the run's registered horizon | §6, §7 |
| The endpoint snapshot was missing from §1; personal attribution in two passages | Corrected in place | §1, §4 |
| (Added) What 1b's approval may look at | Gates, completions and projection only | §4 |

**Changes from v0** (carried from v0.1). The pre-registration audit found nine blocking gaps and four wording errors. All are adopted:

| v0 gap | v0.1 | Section |
| --- | --- | --- |
| Bind counts: a cap that bound cannot be told from a proposal that landed at the cap; terminal attempts unspecified | Strict decreases for H1 and M; at-cap counts for C_fixed; terminal attempts excluded | §6 |
| The hash gate named no expected values | The eight Stage 0 B hashes, by source; a reference hash per program for everything else | §3 |
| B′ came from another job, and could cross host classes | B′ runs to T = 2.5 inside the same job; accuracy is judged at replicate 0 only | §2, §5 |
| The accuracy rules were underspecified: evaluation set, direction, scale, carry, missing points | Each fixed | §5 |
| The L4 diagnostic needed L4 at new times | Dropped | §5 |
| No artifact hand-off | Uploads, checksums, verification and retention fixed | §8 |
| The controls had no setup, and v0's Turing Dv = 0.02 is not a Turing case | moljax's own setups, Turing Dv = 0.10 | §7 |
| Censored timings, multipliers and the trim stop were undefined; the pilot had no job-length rule | Each fixed; run deadlines inside the job | §3, §4 |
| A truncated arm could look like a saving; G-F could pass unassessed | Both runs must finish to the same horizon; G-F must be assessed | §3, §6, §7 |
| Four wording errors | Corrected in place | §2, §4, §5 |

## 0. Question and limits
**The question.** On periodic Schnakenberg (γ = 1000), do the online rules H1, M(0.7, 5, 1.2) and C_fixed(σ\*) change B's work? Does any saving come without an early-transient accuracy loss? Each rule is tested under K0 and under K1.

**What Stage 1 does not do.**
- It changes nothing under `moljax/`, and tunes no rule (the parameters are PC-C0's).
- It makes no claim pooled across host classes or problems.
- **The decision it informs** — whether a design note goes to Pavlov — is Georgios's.

## 1. What carries over from Stage 0
- **Base:** `experiment/pc-c1-online-controller` (Stage 0 closed at `2f1ef38`), on base `fcdc38c`, with Stage 0's packages: Python 3.12.3; jax and jaxlib 0.11.2; NumPy 2.5.4; SciPy 1.18.1; CPU; x64. Upstream's PR #30 (`c5f180e`) is not merged in.
- **The problem, the cells and the NK settings are v0.2 §2's.** A Schnakenberg cell is (N, method, rtol, seed, NK). atol = 0.01·rtol throughout.
- **B** is the port harness with every hook off (`arm=None`), through B's existing observer path, the endpoint snapshot included.
- **The hooks** go through `build_driver(..., arm=...)` (`benchmarks/pc_c1_observer.py`), as checked in S0.2. A new Stage 1 entry point passes the arm, dt₀ and `PIDParams` through; `run_baseline` is unchanged.
  - **H1** = `Arm(hold=True)`;
  - **M** = `Arm(memory=(0.7, 5, 1.2))`;
  - **C_fixed(σ\*)** sets `PIDParams.dt_max = σ*/27,700` for σ\* ∈ {90, 150, 250, 400}, with every hook off. `dt_max` is captured in the compiled driver, so each cap is its own program. The hook's floor is `pid.dt_min` = 1e-12.
- **The instruments** are Stage 0's, unchanged: the attempt records, the proposal trace before and after the hook, the snapshots at t\* ∈ {0.25, 0.5, 1, 2, 5, 10, 20, 50}, and the endpoint snapshot at the run's horizon.
- **The alignment operator** is A5 §3's (`compare(target, candidate)` in `benchmarks/pc_c1_alignment.py`). The metric is aligned (R-T).
- **ETDRK4** is the single step of `benchmarks/pc_c1_reference.py`. It is used only for the carry of §5.2.

## 2. Arms, replicates and jobs
**Arms:** B, H1, M, C90, C150, C250 and C400, each under K0 and K1.

**Replicates.** Replicate k ∈ {0, 1, 2} starts from dt₀,k = d − k ulps (binary64 neighbours below d), with d = min(0.01, `dt_max`):
- for B, H1, M and C400, d = 0.01;
- for C90, C150 and C250, d is the cap σ\*/27,700.

The runner receives the bounded value d − k ulps as a Python float (weak type). Both the requested and the attempted first step are recorded. Replicate 0 is the nominal run.

**Jobs.** One hosted job holds every arm of one (cell, replicate), except where §3 or §4 splits a job. The CPU model and the `avx2`, `avx512f`, `avx512dq`, `avx512vl` and `fma` flags are recorded on every record.

**The comparator, B′.** It is B at rtol/100 (atol 0.01 × that), run to T = 2.5, inside the replicate-0 job of the cell. In a split job, every half carries its own B′.
- For an rtol 1e-4 cell, B′ is **B6** (rtol 1e-6).
- For an rtol 1e-6 cell, B′ is **B8** (rtol 1e-8).
- **Exception: 128² rtol 1e-6 cells carry no B8.** At 128², a B8 to T = 2.5 is projected at about 0.98–4.7 hours: the audit's 51,910–58,250 attempts × Stage 0's 0.068–0.288 s per attempt in those cells. That does not fit beside the arms in every cell, and a B′ from another job is excluded. Their accuracy verdict is NOT ASSESSED.

**The order inside a job (or a half):** B, then the fidelity run where there is one, then B′ where §2 requires it, then the arms in the order H1, M, C400, C250, C150, C90.

## 3. Stage 1a, the pilot
**The matrix.** Replicate 0 of the eight 64² seed-42 (method, rtol, NK) combinations. Each job holds:
- the seven arms;
- B′;
- the fidelity run: moljax's own adaptive driver on B's configuration.

**The job-length rule** applies before launch. Each job is projected by the audit's method, with B, the fidelity run and B′ included: B at its Stage 0 time; H1 and M priced at B; each C_fixed arm at its minimum accepted-step count `ceil(T/cap)` × B's seconds per accepted step (the higher, "accepted-step" pricing); the fidelity run at the A4 core time; B6 at the matching Stage 0 rtol 1e-6 run's JVP count through the first accepted step reaching or passing t = 2.5 × that same run's seconds per JVP, and B8 at ten times that.
- **Any job projected above 270 minutes is split in two.** Both halves carry B, and also the fidelity run and B′ wherever the unsplit job had them. The arms are divided to balance the projection.
- **By the audit's projection, only CN 1e-4 K1 crosses** (302.8 minutes). Its split is fixed now:
  - {H1, M, C90}, projected at 153.9 minutes;
  - {C400, C250, C150}, projected at 163.4 minutes.
- The projections and splits are recorded in `pilot.json` before launch.

**The gates.**
- **G-F, fidelity, per job (each half of a split job is a job).** B equals moljax's driver in all five fields (status, accepted, rejected, final time, endpoint SHA-256).
  - If B or the fidelity run is missing or incomplete, G-F is unassessed.
  - An unassessed G-F fails the pilot like a mismatch. STOP after the pilot report.
- **G-E, one program per arm.** Each instrumented run's `lowered.as_text()` SHA-256 is recorded.
  - **B's text must equal Stage 0's** for the eight 64² seed-42 programs: the four K0 values in `gate.json` (G4) and the four K1 values in A5's `yardstick.json` artifacts (run 50788290652). Their prefixes:

    | Cell | K0 (`gate.json`) | K1 (A5 `yardstick.json`) |
    | --- | --- | --- |
    | CN 1e-4 | `6367fd8dd9e7` | `ca1f988acf2c` |
    | CN 1e-6 | `649473773a60` | `743c473d2ca4` |
    | BDF2 1e-4 | `59bf3182ca30` | `cd5dc6de7de2` |
    | BDF2 1e-6 | `0869f0eeaedc` | `e84f72438f04` |

  - **For every other (N, seed, method, rtol, NK, run),** the first recorded hash is its reference. Every later job's hash must equal it.

**Deadlines inside a job.**
- The job timeout is 355 minutes. Each run has its own wall deadline: the earlier of its start + 300 minutes and job start + 320 minutes.
- No run starts after 280 minutes; such a run is recorded as not started.
- A run stopped by its deadline is incomplete, with its simulated time and rate recorded.
- The uploads (§8) run with `if: always()`.

**After the pilot,** the analysis job computes §5 and §6 on the pilot data; the results are reported, and the work HOLDs.

## 4. Stage 1b, the full matrix, by a rule fixed now
**The matrix.** Every job carries B; replicate-0 jobs also carry B′ (§2).
- **64² seed 42:** replicates 1 and 2, all seven arms.
- **64² seeds 43 and 44:** replicates 0, 1 and 2, all seven arms, K0 and K1.
- **128² seed 42:** B, H1 and M only, replicates 0–2.
  - Under K0, each (cell, replicate) is split into {B, H1} and {B, M}: three 128² K0 runs come near the job time limit.
  - Under K1, one job runs {B, H1, M}.
- **The controls** (§7): 6 jobs.

**The projection,** from cost only, never from arm results.
- **Per 64² (method, rtol, NK) and run (each arm, and B′):** the pilot's ratio of the run's wall time to its job's B, times B's Stage 0 wall time for that (N, seed, method, rtol, NK).
  - Seeds 43 and 44 have no Stage 0 K1 run. Their K1 B time is their K0 time × the seed-42 K1/K0 time ratio.
- **For 128²,** Stage 0's 128² B times, times the same 64² ratios for H1 and M. B6 at 128² is the pilot's 64² B6 time × the 128²/64² B time ratio of its cell.
- **Where a pilot job was split** (CN 1e-4 K1), each half gives its own B6 timing. After the censoring adjustment below, the 64² projection uses the larger of the two halves' B6/B time ratios, and the 128² projection uses the larger of the two B6 wall times. If either half's B6 timing is unassessable, the projection is unassessable.
- **A censored run** (stopped by a deadline) is priced at its elapsed time × (its horizon / its simulated time reached).
- **If any pilot run reached zero simulated time or never started,** that formula has no value. The 1b projection is then unassessable; this is reported, and the work HOLDs.
- **The total** counts every run in every job: duplicated B in split jobs, B′ where §2 requires it, and the controls.
  - Each control run is priced at 2 × B's Stage 0 wall time for 64² seed 42, K0, rtol 1e-4, same method. The controls have no Stage 0 timing, so this factor is a guess, not a measurement.

**The trims.**
- **If the total is at most 250 runner-hours,** 1b runs as listed.
- **Otherwise these are dropped, in order, until it fits:**
  1. replicate 2 at 128²;
  2. replicate 2 at seeds 43 and 44;
  3. seed 44.
- **If it still exceeds 250, STOP** and report.

**The job-length rule** of §3 applies to every 1b job. A job that already holds a single treatment (B and one arm) and is still projected above 270 minutes runs unsplit, under §3's deadlines. It is flagged in the report. If an arm is cut by its deadline, its ratio is missing (§6).

Georgios approves 1b after the pilot report. The rule decides its content. The approval looks only at the gates, the completions and the projection; the pilot's work ratios and accuracy verdicts are not grounds to approve or refuse it.

## 5. Accuracy: the reference-free check (A5 §5)
### 5.1 The evaluation set
**Accuracy is judged at replicate 0 only,** at t\* ∈ {0.25, 0.5, 1, 2}, in both fields, in the aligned metric. Replicates 1 and 2 are for work only.

**Why one replicate is enough.** In Stage 0, B's early errors against L4 agreed across realizations (max/min ≤ 1.000025 through t\* = 1, and ≤ 1.162 at t\* = 2). Those are error norms; the state distance between realizations was not measured.

**Why only early targets.** The shift between solutions changes little after t\* = 0.25 (≤ 0.32% of its length), and settled times carry no accuracy information here.

The comparator is B′ (§2), not the ETDRK4 reference. No L4 diagnostic is computed in Stage 1.

### 5.2 The common time and the carry
**The comparison group:**
- for an unsplit job: B, B′ and the job's arms;
- in a split job: that half's B, B′ and arms.

**The common time.** At each target, t_c = the latest snapshot time in the group. Each snapshot is the end of the run's first accepted step at or past t\*.

**The carry.** Each run X with t_X < t_c is carried from t_X to t_c by the ETDRK4 step, from the same input state:
- a coarse carry with n = ⌈(t_c − t_X)/3.125e-5⌉ substeps;
- a fine carry with 2n substeps.

Substep times come from the interval, so the last substep lands on t_c. A run at t_c is not carried. The fine carry feeds every distance.

**The self-check, per carried state and field:** the raw (unaligned) `relative_inf(coarse[field], fine[field])` must be at most 1e-3 × m for that field at that target (§5.3).

### 5.3 Distances, the guard and the verdict
`compare(target, candidate)` aligns the candidate to the target, and divides by the target's ∞-norm. With the fine carries at t_c:
- **d_A** = `compare(target=B, candidate=A)`, aligned, per field;
- **m** = `compare(target=B′, candidate=B)`, aligned, per field;
- **e_A** = `compare(target=B′, candidate=A)`, aligned, per field (descriptive).

e_B = m.

**A point** is one (arm, target, field). It is **valid** when:
- A, B and B′ each have a snapshot at that target;
- every carried state among them passes the self-check;
- m > 0.

An incomplete B8 can still supply every target its snapshots reached.

**The verdict per (cell, NK, arm),** at replicate 0:
- **FAIL** if any valid point has d_A > 2m. A FAIL takes precedence.
- **PASS** if all eight points (four targets, two fields) are valid and each has d_A ≤ 2m.
- **INCONCLUSIVE** otherwise.
- **NOT ASSESSED** where the cell has no B′ (128² rtol 1e-6).

**What the guard is.** It is a pairwise guard, with no proved error bound in this metric: each pair is aligned with its own shift, and the distances are scaled by different targets.
- **Its motivation [informal]:** in a common norm, err(A) ≤ err(B) + d_A. If err(B′) ≪ err(B), then m ≈ err(B), and d_A ≤ 2m allows an arm that is as accurate as B but errs in another direction.
- **The assumption err(B′) ≪ err(B)** is not verified. Its only Stage 0 support is post hoc: 29 of 48 rtol 1e-4 (run, t\*) pairs, and none at seed 43.
- **B8's caveat.** B8 completing does not show it to be 100× more accurate: Newton's stopping test is an absolute flattened 2-norm of 1e-8, unlike the integrator's WRMS test. As a descriptive check, the m of each rtol 1e-6 cell is reported beside the m of the rtol 1e-4 cell with the same (N, seed, method, NK).
- **The ratio e_A/e_B** is reported per point, and is undefined when e_B = 0.

## 6. Work: the outcome and its decision rule
**The work metric is JVPs.** For arm A and replicate k, the paired ratio is r_k = JVP(A)/JVP(B), from the same job (the same half of a split job).
- **A run is complete** when it ends with status 0 at its registered horizon: T = 100 for Schnakenberg, T = 2.5 for B′, and §7's T for each control.
- **A ratio exists only if** both runs are complete.
- An arm that ends with a non-zero status, or short of its horizon, is reported as a failed or incomplete run. Its ratio is missing.

**The verdict per (cell, NK, arm),** after 1b:
The replicates are those run for the cell: three, or two after a §4 trim. For 64² seed 42 they are the pilot's replicate 0 and 1b's replicates 1 and 2.
- **Saving:** every replicate's ratio exists and is ≤ 0.85.
- **Cost:** every ratio exists and is ≥ 1/0.85.
- **Within noise:** every ratio exists, otherwise.
- **Unassessable:** any of those ratios is missing.

In the pilot (one replicate) the ratios are reported only.

**Why 0.85.** B's own JVP range across rounding realizations reaches 15.5%, so two B realizations can differ by a ratio of about 0.87. A verdict needs every replicate beyond that.

**The bind counts** come from the proposal trace, over non-terminal attempts only (those with a next attempt), from the hook's own inputs and outputs:
- **H1 and M:** the number of attempts where the hook's output is strictly below its input.
- **C_fixed:** the at-cap count, the number of attempts whose controller proposal after core's clip equals `dt_max`. Core clips before the trace, so this cannot separate a cap that bound from a proposal that landed on it.

**Reported with it,** per instrumented run (B, B′ and the arms):
- attempts, accepted, S, E and residual evaluations;
- the termination-cause shares;
- PC-C0's cycle statistics (the gap-1 share and the median anchor ratio);
- the bind counts;
- status, final time, wall time, CPU model and flags.

**The result table** has one row per (N, seed, method, rtol, NK, arm): the work verdict, the r_k, the accuracy verdict and the median valid e_A/e_B. An arm "saves work without an accuracy loss" in a cell when it has Saving and PASS. Counts are reported per arm, under K0 and K1 separately. There is no pooled test.

## 7. The controls
**The setups** are moljax's own, all periodic and at 64², under K0, with CN and BDF2, rtol 1e-4 (atol 1e-6), replicate 0, and B, H1 and M:

| Control | Domain and initial condition | T | dt₀ | `dt_max` | Source |
| --- | --- | ---: | ---: | ---: | --- |
| Gray–Scott, factory defaults (Du 0.16, Dv 0.08, F 0.04, k 0.06) | [0, 2.5]²; q = exp(−8((x − 1.25)² + (y − 1.25)²)), u = 1 − 0.5q, v = 0.25q | 1 | 0.05 | 1.0 | `benchmarks/controller_work_precision.py` `make_gray_problem` (there on 8²) |
| Brusselator, Hopf: `HOPF_REGIME` (a 1, b 3.4, Du 0.01, Dv 0.02) | [0, 5]²; `_initial_state`, perturbation 1e-3, seed 20260821 | 50 | 0.1 | 1.0 | `moljax/experimental/brusselator_conditioning.py`; `benchmarks/brusselator_conditioning.py` |
| Brusselator, Turing: `TURING_REGIME` (a 1, b 1.8, Du 0.01, **Dv 0.10**) | as Hopf | 200 | 0.1 | 1.0 | as Hopf |

- `dt_max` = 1.0 is the PID default. dt₀ = 0.1 for the Brusselator borrows the conditioning screen's fixed spacing.
- **Each control is one job,** with the deadlines of §3.
- **Reported:**
  - the work ratios, under §6's completion rule, with the control's T as its horizon;
  - the H1 and M bind counts (zero means the rule is inert there);
  - the status;
  - for pairs where both runs are complete, the aligned distance between each arm and B at T.

  No accuracy verdict.

## 8. Order, stops and outputs
**Order:**
1. Register this protocol.
2. Code and unit tests. Fork CI is dispatched on the commit, because its push trigger covers only `main`.
3. The pilot, its analysis job, the report, HOLD.
4. After Georgios's approval, 1b by §4, its analysis job, the report, HOLD.

**STOP on:**
- G-F failing or unassessed;
- G-E failing;
- a hook or arm definition that differs from §1;
- §4's final trim stop;
- the Pavlov-first rule;
- any departure that would change an input, a computation, a gate, a threshold or the job order.

Wording-only conflicts go verbatim into `PROTOCOL_ERRATA.md`.

**Tests** (in `tests/`, on CI):
- **the replicate rule:** every dt₀,k ≤ d, the three values distinct, and the first attempted step equal to the requested one in a short run;
- **the arm configurations** and the entry point's pass-through, with B's path unchanged;
- **the carry:** zero length is the identity; the last substep lands at t_end; coarse against fine on a manufactured case;
- **the bind counters,** on synthetic traces;
- **the verdict functions** on synthetic inputs: FAIL precedence, PASS, INCONCLUSIVE, NOT ASSESSED, Unassessable, and m = 0.

**Uploads, per job,** with `if: always()`:
- for each instrumented run, its snapshot `.npz` files and `snapshots.json`, its attempt stream (`.jsonl.gz`), its progress log, and its metadata (arm, dt₀ requested and attempted, status, final time, wall time, lowered-text hash, CPU model and flags);
- for the fidelity run, its five G-F fields, wall time, CPU model and flags;
- a `SHA256SUMS` over all of them.

The analysis job verifies every checksum before computing, and STOPs on a mismatch. Artifact retention is 90 days.

**Results,** on `experiment/pc-c1-online-controller`, under `benchmarks/results/pc_c1/stage1/`:
- `pilot.json`, `stage1b.json`, `accuracy.json` and `controls.json`;
- the manifests and SHA-256 sums;
- `STAGE1_TABLES.md`, generated from the JSON.

The workflow runs on `run/pc-c1-stage1`.

## 9. Pitfalls
- **Host class.** Work ratios and accuracy comparisons are within one job. Replicates may land on either class, and the class is reported with each.
- **The cap and dt₀.** Perturbing upward at a binding cap would be clipped back, so replicates go below d (§2).
- **B′ is an assumption,** not a reference. §5.3 states what the guard does and does not show.
- **Settled times are not used for accuracy.** At t\* = 5, Stage 0's B realizations were within 5.37e-11 to 8.12e-8 of L4 after alignment, a level that says nothing about the rules.
- **Upstream moved.** #30's driver is not tested here. Whether any result carries over to upstream main is a separate question.
