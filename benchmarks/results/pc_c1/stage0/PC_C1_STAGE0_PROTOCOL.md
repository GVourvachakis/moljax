# PC-C1 Stage 0 protocol v0.2: the online harness on 1.3.2, the base-equality gate, the reference and the budget

**Status.** For registration (Claude, 20 Dec 2026). It replaces v0.1 (SHA-256 `e1795acd…`) and v0 (SHA-256 `3a6a4181…`); neither was registered. Codex checks it against the code before building, under the same conflict rule:
- a **blocking conflict** stops the work;
- a **wording-only conflict** goes verbatim into `PROTOCOL_ERRATA.md`.

**Changes from v0.1.** Codex's second audit (20 Dec, 20:55) found two blocking gaps and one wording error. Claude checked them against the code and adopts all three, and added one report-only item.

| v0.1 item | Change in v0.2 | Section |
| --- | --- | --- |
| C1: S0.2(b) used "dt from the logged trace", but the PC-M2 streams carry no pre-hook dt | Both implementations are fed the same reconstructed dt from PC-C0's `proposal()` (19ef6ea), on every row including the last. `hooks.json` labels it as reconstructed. | S0.2(b) |
| C2: the S0.4b projection was underspecified | Wave 3 is split by spacing into two dependent sub-waves. Each job times one unit at its own spacing after a compiled warm-up, and projects the time × 100. | §5, wave 3 |
| Wording, §3.5 | The comparison is with the original PC-M2 harness, observer included, without the Stage 0 instruments. | §3.5 |
| §3.3 | The "attempted next" field is null on the final attempt. | §3.3 |
| Claude, report-only | On wave 1's side (ii), the logged pre-hook dt is compared with the PC-C0 reconstruction on the same records, to validate both the trace and the reconstruction. | S0.1 |

**Changes from v0** (carried from v0.1). Codex's first audit found four blocking conflicts and six wording errors; Claude adopted all ten and added two items.

| v0 item | Change made in v0.1 | Section |
| --- | --- | --- |
| B1: hook floor | The hook is a transcription of PC-C0's `apply_caps`, so the final floor `max(dt_min, ·)` is kept. | §4 |
| B2: S0.2(b) compared "caps" | The comparison is of the final proposal on identical inputs, with the memory transitions checked separately, hold consumption after the proposal included. | §5, S0.2 |
| B3: shadow start-up undefined | Per-field availability rules are set. The raw Euler candidate and the guard's fallback are logged separately. | §3.4 |
| B4: job order against same-job checks | Job structure is now in waves. Non-intrusion follows from the S0.1 pass. The stops are defined: a step timeout of 300 minutes, and the S0.4 instability trigger. | §5 |
| Proposal trace | The core stages are named, the driver halving included. | §3.3 |
| `cause` against the guard flag | They are kept distinct. | §3.1 |
| Six wording errors | Corrected in place: replicates, Krylov iterations against JVPs, cycle conditions, the scope of "whatever the step sequence", the reference indicator against a bound, the short run in S0.2. | §1, §5 |
| Claude: RHS identity | Before any reference run, the ETDRK4 semi-discrete system must equal the MOL model's. | S0.4a |
| Claude: B runs at seeds 43 and 44 | Listed explicitly; v0 used them without listing them. | S0.3b |

## 0. Purpose and limits
**Stage 0 builds and measures; it compares no step-size rule.** It produces five things:
- **(a)** a harness on moljax 1.3.2 that reproduces the PC-M2 baseline exactly;
- **(b)** online hooks, checked decision by decision against the PC-C0 definitions on logged histories;
- **(c)** a reference solution with an error indicator, and the transient on which accuracy can be measured;
- **(d)** the baseline's budget on hosted runners;
- **(e)** non-intrusive L1 shadow logging.

**No arm is run to a trajectory.** Stage 1's metric, targets, thresholds and matrix are fixed from these baseline-only data, before any arm runs.

## 1. Prior evidence
- **PC-M2** produced the attempt streams in run 47703751061, at 5a6d87b71bdd290ce01aac475d0ded88253acc03 (fork `run/pc-m2`).
  - The eight primary stream SHA-256 values are those of `PC_C0_PROTOCOL.md` §2, and both repeats matched their primaries byte for byte.
  - The 128² repeat ran on a different CPU model from its primary.
  - The 25% cross-run spread cited in PC-C0 spans library versions, not only hosts.
- **The PC-M2 harness** clones core functions through source anchors. It checks `CORE_SHA256` pins on `newton_krylov.py` and `stepping.py`.
  - All 23 trajectory anchors, and both exact-solve anchors, match exactly once at 5a6d87b and at fcdc38c, and the replaced block is byte-identical.
  - Only the pins change. `newton_krylov.py`: `938e230f…` → `70ee286b…`. `stepping.py`: `860a9084…` → `7257c39d…`.
- **Core, 5a6d87b → fcdc38c.**
  - `dt_policy.py` is byte-identical.
  - The other changes are: the triangular-solve safeguard after a breakdown; predictor and residual dtype casts; positive finite dt₀ validation and clipping; the rejected-step `dt_min` test; and zero-error handling in WRMS.

  S0.1 is the test of trajectory equality.
- **PC-C0** (19ef6ea).
  - **The registered outcome:** "replay not valid", from G1 failing in all four folds.
  - **The cycle.** It is 0.225 → ×5 → 1.125 when the clamps are inactive and PI growth saturates.
  - **The failures are Krylov-limited:** every failing solve exhausted its 60 Krylov iterations on the first correction.
  - **The definitions.** `apply_caps` and the memory transitions in `simulate` define the hooks here.
- **The #23 docstring** of `create_schnakenberg_periodic_fft` (1.3.2, from PC-M3 Stage B trajectory comparisons):
  - With `NKParams(restart=max_krylov_iters)`, 80–93% of solver failures disappear and the runs use 0.12–0.29 of the default JVPs.
  - **The endpoints.** The interior endpoints of the two compared settings agree to 4.3e-11 relative. On those trajectories the pattern at T = 100 is the same, so endpoint error is not a usable accuracy metric. S0.4 measures the transient.
  - **The other models.** Gray–Scott and the Brusselator ran 1.3–2.3 times slower under that setting, with the same step counts.
- **The estimator guard** `_error_estimate_converged` is not touched.

## 2. Base, problems and the baseline
- **Branch** `experiment/pc-c1-online-controller`, from upstream main fcdc38c. Nothing under `moljax/` changes.
- **Packages on every job:** Python 3.12.3; jax and jaxlib 0.11.2; NumPy 2.5.4; SciPy 1.18.1; CPU; x64.
- **The harness** is `benchmarks/pc_c1_*.py`, ported from the PC-M2 commit with the code reused. The new pins are recorded.
- **Schnakenberg.**
  - Periodic; Du = 1, Dv = 40, a = 0.1, b = 0.9, γ = 1000; domain [0, 1]²; T = 100.
  - The initial condition is (1.0, 0.9) plus 0.01-scaled noise drawn for the two fields in order from `np.random.RandomState(seed)`, as in `pc_mean_field_study.Problem`.
  - Seeds {42, 43, 44}, with the seed as a harness parameter.
  - N ∈ {64, 128}; CN or BDF2; rtol ∈ {1e-4, 1e-6}; atol = 0.01·rtol.
  - dt₀ = 0.01; `dt_max` = 1.0; the FFT diffusion preconditioner.
- **NK settings.** Both have `max_krylov_iters` = 50, `max_newton_iters` = 10, Newton and Krylov tolerances 1e-8 and 1e-6, damping 1, backtrack factor 0.5, eight backtracks and minimum decrease 1e-4.
  - **K0** = `NKParams()`, restart 20: 3 cycles and 60 Krylov iterations, at most 64 JVPs per linear solve with the residual products.
  - **K1** = `NKParams(restart=50)`: 1 cycle and 50 Krylov iterations, at most 52 JVPs.
- **B** is the 1.3.2 controller unchanged. A cell is (N, method, rtol, seed, NK).

## 3. Instruments
### 3.1 The PC-M2 record and the guard flag
- Every PC-M2 attempt field is kept, with its name, its meaning (terminal rejections included, labelled `O-terminal` before S classification) and its canonical JSON. The **PC-M2 projection** is that subset, in order.
- **A new boolean `estimate_guard_failed`** records whether `_error_estimate_converged` was False on the attempt. It is distinct from `cause`.
- **S, for the hooks,** is a rejected attempt with `estimate_guard_failed` = True. On every non-terminal attempt this coincides with PC-M2's `cause` = S; S0.2 checks that.

### 3.2 New per-solve fields (primary and auxiliary)
- **Termination cause:** converged, Newton limit, stagnation exit, non-finite, or other (named).
- **The Newton residual norm** at entry and after each iteration (at most 11 values).
- **Per Newton correction:** Krylov iterations, cycles, JVPs, and the final relative residual on core's stopping norm.

No full GMRES histories are logged.

### 3.3 New per-attempt fields
- **The proposal trace.** Every stage, in core's order.
  - **After an accepted attempt:**
    - the PI controller output (`pid_controller_dt`);
    - the `implicit_robustness_dt` output;
    - the value after the clip to [`dt_min`, `dt_max`].
  - **After a rejected attempt:**
    - the rejection controller output (`handle_rejected_step`);
    - the `implicit_robustness_dt` output;
    - the value after the clip;
    - the driver's halving, max(0.5·dt, `dt_min`).
  - **Then, on both paths:**
    - the hook output, which in Stage 0 equals its input;
    - the step actually attempted next, after the clip to T − t. It is null on the final attempt.
  - The controller and the limiter apply their own bounds internally. The trace records each function's return value as core computes it, with no extra RHS evaluation or solve.
- **Transient snapshots.** On the first accepted step whose end time is ≥ t\* for t\* ∈ {0.25, 0.5, 1, 2, 5, 10, 20, 50}, record its exact end time and the interior state (per field). The endpoint at T is recorded too. Snapshots only read the state; they never clip a step.

### 3.4 The L1 shadow
These are logged on attempts whose primary converged, in core's WRMS norm with the controller's weights. A field that is undefined is null, never zero.
- **CN path:**
  - `ee_raw`: W(y_CN − y_EE), with y_EE = y + h·F(y), the raw Euler candidate before the guard;
  - `ee_guard_fallback`: whether `_predictor_is_valid` rejected y_EE, so that Newton started from y;
  - `incr`: W(y_CN − yₙ);
  - **`ab2`:** W(y_CN − y_AB2).
    - The AB2 predictor is yₙ + (Δtₙ/2)·[(2 + Δtₙ/Δtₙ₋₁)·u̇ₙ − (Δtₙ/Δtₙ₋₁)·u̇ₙ₋₁].
    - u̇ follows the TR recursion u̇ₖ₊₁ = 2(yₖ₊₁ − yₖ)/Δtₖ − u̇ₖ over accepted steps, from u̇₀ = F(y₀).
    - It is null on the attempts of the first step, and defined from the attempts of the second step on.
- **BDF2 path:**
  - `bdf2_pred`: W(y_BDF2 − y_pred), with core's `_bdf2_predictor` before its guard. It is null on the start-up step, whose primary is CN;
  - `pred_guard_fallback`;
  - `incr`;
  - **on the start-up attempts only,** `ee_raw` and `ee_guard_fallback`, as for CN.
- **Cost.** y_EE and y_pred come from core's own computation where the clone exposes them. Any extra RHS evaluation, including u̇₀, is counted separately and excluded from the work.

### 3.5 Non-intrusion
The instruments must not change the trajectory. This is established by S0.1: side (ii) runs with every instrument on and must match the original PC-M2 harness, observer included, without the Stage 0 instruments.

## 4. Rule hooks (unit level only in Stage 0)
**The hooks are a transcription of PC-C0** (`benchmarks/pc_c0_replay.py` at 19ef6ea), applied online to the driver's final next-dt: after the driver's rejection halving, and before the clip to T − t.
- **`apply_caps`, in its order:**
  - **H1.** If the attempt was accepted and the previous attempt was rejected: dt ← min(dt, h).
  - **M(β, N_hold, η_post).** While holds > 0, dt ← min(dt, bound). The bound is min(β·anchor, η_post·h) after an accepted attempt, and β·anchor after a rejected one.
  - **C_fixed.** dt ← min(dt, cap). Online this is `PIDParams.dt_max` = σ\*/(27.7·1000), which also clips dt₀. Its unit check is S0.2(c).
  - **Finally,** dt ← max(dt_min, dt).
- **The memory transitions, in `simulate`'s order.**
  - On an S: anchor ← h (the attempted step after the clip to T − t), and holds ← N_hold. This comes before `apply_caps`.
  - After `apply_caps`: holds ← max(holds − 1, 0) if the attempt was accepted.
- **h** is the attempted step after the clip to T − t.

Hook state is carried in the `lax.while_loop` state. The other PC-C0 arms (G, C_ρ, K) are not implemented.

## 5. Steps, gates and stops
**Wave 1: one hosted job.**
- **S0.1, the base-equality gate.** The four 64² cells at seed 42 under K0, run sequentially:
  - **(i)** the PC-M2 harness at 5a6d87b71bdd, unmodified;
  - **(ii)** the ported harness at fcdc38c, with every instrument on.
  - **Pass** requires, for every cell:
    - the PC-M2 projections of (i) and (ii) are byte-identical;
    - the endpoint SHA-256 values are equal;
    - side (ii) equals core's own driver at fcdc38c in status, accepted, rejected, final time and endpoint SHA-256.
  - **Reported with no gate:**
    - whether (i) reproduces the frozen PC-M2 SHA-256 values;
    - the CPU model;
    - on side (ii), the logged pre-hook dt against PC-C0's `proposal()` reconstruction on the same records. Report agreement counts, and the attempts and fields of every mismatch. This is done in post-processing, not in the job.
  - **On failure:** in the same job, run side (ii) with every instrument off on the first failing cell, to attribute the difference to the port or to the instruments. Report the first differing attempt and field, and STOP.
- **S0.6, determinism,** only after S0.1 passes, in the same job. Repeat one side-(ii) cell: 64² CN at rtol 1e-4. The full streams, not only the projection, must be byte-identical; otherwise STOP.

**S0.2, the hook checks** (laptop; no step-size rule runs on a trajectory).
- **(a) Hooks off.** With every hook off, a short run (T = 0.06, PC-M2's `short` mode) gives a PC-M2 projection byte-identical to B.
- **(b) Against PC-C0.** For each frozen 64² stream, walk the logged decisions, every row including the last. At each one, give the online `apply_caps` and PC-C0's `apply_caps` identical inputs, for H1 and M(0.7, 5, 1.2). The inputs are dt, h, accepted, previous-rejected, anchor and holds.
  - **dt** is the reconstruction by PC-C0's `proposal()` (`benchmarks/pc_c0_replay.py` at 19ef6ea), from the logged h, error ratios, previous accepted error ratio, acceptance and solve validity.
  - The frozen streams carry no pre-hook dt, so this is the only defined input. `hooks.json` labels it as reconstructed.
  - The check is of the hook functions on identical inputs, not of the reconstruction. PC-C0's G0b recorded 13 reconstruction mismatches, all after accepted steps.
  - The final proposals must agree exactly.
  - Separately, the online memory transitions must reproduce `simulate`'s, decision by decision, hold consumption after the proposal included.
  - Check that S as defined in §3.1 equals `cause` = S on every non-terminal attempt.
- **(c) C_fixed.** For each σ\* ∈ {90, 150, 250, 400}, `dt_max` and the dt₀ clip match §4 to the last bit.
- **What is committed:** the check script and `hooks.json`. The test suite carries unit tests on synthetic histories and does not read the frozen streams.
- **STOP** on any disagreement.

**Wave 2: one job per run, after wave 1 passes.**
- **S0.3a, the budget.** B for every (N, method, rtol) at seed 42, under K0 and K1: 16 runs.
  - **Recorded per run:**
    - wall time and CPU model;
    - attempts, accepted, S and E;
    - JVPs (the work metric) and residual evaluations;
    - termination-cause shares;
    - final time and status;
    - snapshots and shadow fields.
  - **The cross-job repeat.** The four 64² K0 runs repeat wave 1's side (ii): report stream equality and the wall-time spread.
- **S0.3b, the extra seeds.** B for the 64² K0 cells at seeds 43 and 44: 8 runs, recorded as in S0.3a.
- **The stop.** Each run step has a 300-minute step timeout inside a 350-minute job. A progress log (simulated time, attempts and elapsed time every 1,000 attempts) is uploaded with `if: always()`. A run that times out is reported as incomplete, with its rate.

**Wave 3: the reference.** It is run for the four (N, seed) pairs that have B snapshots: (64, 42), (64, 43), (64, 44) and (128, 42). It is split by spacing into two dependent sub-waves inside the same workflow run, so each job runs one fixed-step integration.
- **Wave 3a** is four jobs, one per (N, seed), at dt_r = 5e-4. They need only wave 1 to have passed, so they may run alongside wave 2.
- **Wave 3b** is four jobs, one per (N, seed), at dt_r/2 = 2.5e-4. Each needs its wave-3a job and the wave-2 artifacts of its (N, seed).
- **S0.4a, RHS identity,** at the start of every wave-3 job, before any reference step.
  - On 10 random states (seeded) and the initial condition, the MOL model's interior RHS must equal the ETDRK4 path's L·u + N(u) (Laplacian symbol and reaction) to 1e-12 relative per field.
  - Report the largest difference. If it fails, STOP: the reference would solve a different semi-discrete system.
- **S0.4b, timing,** in every wave-3 job.
  - After one compiled warm-up step at the job's spacing, time the integration over t ∈ [0, 1] at that spacing.
  - The projection is that time × 100 (T = 100). STOP the job if it exceeds 300 minutes, and report the rate.
  - The step timeout is 300 minutes inside a 350-minute job, with an `if: always()` upload.
  - The archived 256² timing (256 s for 200,000 steps) was on `cuda:0`, so it does not transfer to hosted CPU.
- **S0.4c, the integrations,** from the same initial condition.
  - **Each job records:**
    - ‖F(u)‖ on a 0.5 grid;
    - the state at each t\* and at T;
    - ‖u(t) − u(T)‖ at each t\*.
  - **Wave 3b** also evaluates its reference at each B snapshot's exact end time, from the wave-2 artifacts of its (N, seed). It takes a partial ETDRK4 step from the last fixed-grid point, and the fixed-grid run continues from that point.
  - **The instability trigger:** any non-finite value, or any field's maximum norm above 1e3, at a 0.5-grid check. It stops the job; do not change dt_r. The archived 256² run stays within [0.13, 4.43] for u.
- **S0.4d, errors,** computed in the wave-3b job from its own output and the wave-3a artifact.
  - **The indicator.** At each t\*, e_ref(t\*) is the per-field relative ∞-difference between the dt_r and dt_r/2 states. It is an error indicator, not a bound. A target e\* may use t\* only where e_ref(t\*) ≤ e\*/10.
  - **B's error.** The per-field relative ∞-error of every B snapshot and of the endpoint, against the dt_r/2 reference at the same time.
  - **The settling curves** go to Stage 1. Stage 0 sets no settling threshold: ‖F(u₀)‖ is dominated by the diffusion of the initial noise.

**S0.5, shadow logging.** Values are logged in every side-(ii) and wave-2 run and committed. They are not analysed in Stage 0. Their non-intrusion is part of S0.1.

## 6. Outputs
Everything goes on `experiment/pc-c1-online-controller`, results by Git commit, and the workflow on `run/pc-c1-stage0`.
- **Code:** `benchmarks/pc_c1_*.py` and `tests/test_pc_c1_*.py`.
- **Results,** in `benchmarks/results/pc_c1/stage0/`:
  - `gate.json`, `hooks.json`, `budget.json`, `reference.json`, `transient_errors.json` and `shadow_manifest.json`;
  - the streams and progress logs as `.jsonl.gz`, with SHA256SUMS;
  - `STAGE0_TABLES.md`, generated from the JSON.

## 7. What Stage 1 registration needs from Stage 0
Claude writes the Stage 1 protocol from these outputs, before any arm runs. It fixes:
- **the accuracy metric,** for example the maximum per-field relative ∞-error over valid t\* before settling, and the targets e\*;
- **the paired design:** all arms of a cell in one job;
- **the arms:** B, H1, M(0.7, 5, 1.2), and C_fixed at σ\* ∈ {90, 150, 250, 400}, each under K0 and K1;
- **the matrix,** trimmed to the measured budget;
- **the work–precision rule and the decision thresholds;**
- **the controls:** Gray–Scott and the Brusselator in its Hopf and Turing regimes, for H1 and M.

## 8. Pitfalls
- **The pins.** A moved pin can hide a semantic change. The S0.1 gate is the guard, and a projection match with a different endpoint is a fail.
- **The endpoint** is a settled pattern; it is reported, never the metric.
- **K1's budget** is 50 Krylov iterations against K0's 60. That is the documented setting, kept.
- **The ETDRK4 reference** treats the reaction explicitly. S0.4a ensures it solves the same semi-discrete system.
- **Host variation.** The CPU model is on every record. No gate pools runs across hosts.
- **Shadow fields** are null where undefined. A zero means a measured zero.
