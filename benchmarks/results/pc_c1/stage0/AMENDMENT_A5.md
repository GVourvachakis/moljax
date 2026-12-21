# PC-C1 Stage 0, amendment A5: reference adequacy (S0.7), before Stage 1

**Status.** For registration next to protocol v0.2 (d95d36a), its errata, and amendments A1 (9e9cc85), A2 (2ce9455), A3 revision 1 (50a5773) and A4 revision 1 (b0a2db2). Claude wrote it on 21 Dec 2026, after Stage 0's results at 6badc0d and before any run it specifies.

**Revision 1** (21 Dec, before registration). It follows Codex's audit and adopts its three blocking items, with Claude's wording:
- §2 and §4.3: the yardstick's exact times;
- §5.2: R-ref's population;
- §4.5: the pre-hook row convention.

It also corrects §1's ratio range and settling statement, and §7.3's K1 sentence. No rule threshold or run, other than the yardstick-time evaluations, changes.

**Scope.** It runs baseline-only measurements, and no arm runs.

The conflict rule and the summary-audit rule apply:
- a **blocking conflict** stops the work;
- a **wording-only conflict** goes into `PROTOCOL_ERRATA.md`.

## 1. Why: the registered accuracy rule admits no useful target
**The rule.** v0.2 S0.4d admits a target e\* at t\* only where e_ref(t\*) ≤ e\*/10, with e_ref the dt_r against dt_r/2 ETDRK4 difference. v0.2 §7 leaves the aggregation over valid t\* to Stage 1's registration; the maximum over valid pre-settling t\* is its example.

**What Stage 0 found** (`transient_errors.json`, checked by Claude):
1. **The rule rules out every useful target.** At every t\* ≤ 2 in every (N, seed), the smallest admissible e\* (10·e_ref) is 10–86 times the largest B error at that t\*. At those t\*, every B run (K0 or K1, CN or BDF2, at either rtol) is about 0.09–0.99 times e_ref. So up to t\* = 2, the reference pair disagree with each other more than any B run disagrees with the fine reference.
2. **e_ref stops falling.** It is near a constant level by t\* = 5 and stays there to T = 100. In u, that level is:

| (N, seed) | e_ref in u at t\* ≥ 5 |
| --- | ---: |
| (64, 42) | 1.516e-3 |
| (128, 42) | 1.388e-2 |
| (64, 43) | 1.092e-2 |
| (64, 44) | 8.479e-3 |

   Yet both references settle:
   - ‖u(5) − u(T)‖ is at most 1.12e-5;
   - ‖u(50) − u(T)‖ is at most 8.99e-11;
   - ‖F(u(100))‖ is 4.23e-9 to 3.37e-8.

   So, from t\* = 5 on, the constant level is a difference between two (nearly) settled states, not a time-discretization error that is still evolving.
3. **B's errors do not fall with the tolerance.** The rtol 1e-6 mean error at t\* = 2 is between 14% lower and 87% higher than the rtol 1e-4 mean, in the four (N, seed). The error against the reference is therefore not controlled by B's tolerance. It is dominated by the reference, by a component that no tolerance controls, or by both.

**Hypothesis H_T** (Claude's; untested).
- **The symmetry.** moljax's periodic Laplacian is the second-order central-difference symbol −4 sin²(k·dx/2)/dx² (`fft_solvers.py` at fcdc38c). So the semi-discrete Schnakenberg system is exactly equivariant under whole-grid translations, and nearly neutral under sub-grid ones.
- **The claim.** Settled patterns from different integrators, or from different realizations, then differ mainly by a small translation. That translation is fixed during the transient and no error control acts on it afterwards.
- **The consequence.** If H_T holds, a pointwise error against any reference measures the phase as much as the shape, and the transient metric should be computed after alignment.

**Second hypothesis** (also untested). The reference itself is too coarse in the stiff early transient: the explicit reaction loses order there.

S0.7 tests both, and decides the Stage 1 accuracy design by rules fixed here.

## 2. S0.7a: a finer reference ladder
- **Levels.** L0 = 5e-4 and L1 = 2.5e-4 are the existing wave-3 levels. The new levels are L2 = 1.25e-4, L3 = 6.25e-5 and L4 = 3.125e-5.
- **The integration.** The same ETDRK4 path, initial condition and instability trigger as S0.4c, for the four (N, seed) pairs. S0.4a's RHS identity check runs at the start of every job.
- **The order.** The yardstick runs of §4.3 complete before L4 runs, so that every snapshot time L4 needs is known.
- **The horizon.** The new levels run to T = 6. That covers every wave-2 B snapshot with t\* ≤ 5 (the latest at t = 5.7426) and every retained A4 yardstick snapshot with t\* ≤ 5 (the latest at t = 5.1322). If a selected yardstick snapshot with t\* ≤ 5 lies beyond t = 6, STOP.
- **Recorded:**
  - the states at t\* ∈ {0.25, 0.5, 1, 2, 5};
  - at L4, the reference at every snapshot's exact time with t\* ≤ 5, by a partial step as in S0.4c. The snapshots are those of the 24 wave-2 B runs and of every realization selected for §4.3.
- **L0 and L1.** Their states come from the wave-3 artifacts. If the artifacts are no longer available, L0 and L1 are rerun to T = 10.
- **Missing B snapshots.** If the wave-2 B snapshot states are not available, STOP.

## 3. S0.7b: the alignment operator
For two states X and Y of one (N, seed), A(X, Y) aligns Y to X by a periodic shift.
- **The shift.** It finds s ∈ [−N/2, N/2)², in grid units, minimizing Σ over u and v of ‖X_f − S_s Y_f‖₂², where S_s is the band-limited Fourier shift by s.
  - **The start:** the integer peak of the phase correlation of u.
  - **The refinement:** a 2-D minimization over s.
- **Reported:** s, |s|, and the aligned per-field relative ∞-difference ‖X_f − S_s Y_f‖∞ / ‖X_f‖∞.
- **Tests,** before any use:
  - a known sub-grid shift of a smooth periodic field is recovered to ≤ 1e-8 grid units;
  - the aligned difference of a pure shift is ≤ 1e-10 relative;
  - A(X, X) gives s = 0.

## 4. S0.7c: what is computed
Every quantity is reported raw and aligned, per field.
1. **The ladder.**
   - **The indicators:** e_k(t\*) between L_k and L_{k+1}, for k = 0–3, with the shift |s|.
   - **The observed orders:** p_k(t\*) = log2(e_k/e_{k+1}).
   - **At t\* = 5 and 10:** the existing L0–L1 pair, aligned.
2. **B's errors against L4:** for every wave-2 B snapshot with t\* ≤ 5, at its exact time.
3. **The realization yardstick,** for each 64² seed-42 cell under K0 and K1.
   - **The realizations:** at least three distinct B realizations with snapshots per cell and NK setting.
     - **Use what exists first:** the wave-2 B runs and the retained A4 port snapshot sets. Realizations are distinct by endpoint SHA-256.
     - **Otherwise** run the port with instruments on at dt₀ = 0.01 plus one and two ulps, as Python floats in one executable, as in A3. Use one job per cell, K0 and K1.
   - **Report,** at each t\* ≤ 5:
     - each realization's error against L4, at its own exact snapshot time;
     - the minimum, maximum and max/min ratio across realizations.
4. **Host class.** Every S0.7 job records the CPU model and the `avx2`, `avx512f`, `avx512dq`, `avx512vl` and `fma` flags from `/proc/cpuinfo`.
5. **Report only: the pre-hook mismatches.** The 3,348 mismatches of A4's pre-hook comparison are joined to the committed attempt streams by stream and attempt id. `proposal.pre_hook` on row i is produced by attempt i, for attempt i + 1.
   - **By outcome:** each mismatch is classified by row i's `accepted` (the attempt that produced it), and cross-tabulated against row i − 1's `accepted`, with "first attempt" for i = 0.
   - **By size:** |logged − reconstructed| / |logged|, binned in order as ≤ 1e-15, ≤ 1e-12, ≤ 1e-6, or larger.

## 5. The decision rules (fixed now)
1. **R-T, translation.** H_T holds if, in every (N, seed), at t\* = 5 and at t\* = 10, the aligned L0–L1 difference is at most 1/100 of the raw one, for both fields.
   - The Stage 1 metric M is aligned if R-T holds, and raw otherwise.
2. **R-ref, resolution.** Work in metric M, for both fields.
   - **When L4 resolves B.** Take a t\* ∈ {0.25, 0.5, 1, 2} in an (N, seed), and each field separately. L4 resolves B for that field if e_3(t\*) ≤ (1/10) × the smallest error against L4 among the §4.2 wave-2 B runs of that (N, seed) at t\*. The yardstick realizations of §4.3 do not enter. A t\* resolves only if both fields do.
   - **The reference-based branch.** If two or more of the four t\* resolve in every (N, seed), Stage 1 uses a reference-based accuracy metric. Its reference is L4, and its valid t\* are the resolved ones. Stage 1's registration fixes the aggregation over them (v0.2 §7).
   - **The reference-free branch.** Otherwise Stage 1 uses a reference-free accuracy guard, which the Stage 1 protocol defines from §4.3.
3. **Recorded:** the branch, metric M, and every quantity in §4.

## 6. Gates and stops
- **STOP** on any of these:
  - S0.4a failing;
  - the instability trigger;
  - an alignment test failing;
  - missing B snapshot states;
  - a job failing.
- **No other gate.** The rules in §5 produce labels, not stops.
- **Matrix jobs** run with `fail-fast: false`.

## 7. For Stage 1 (recorded now, from Stage 0)
1. **Two host classes,** observed. Runs of one program at one dt₀ agreed bitwise in endpoint and counts across AMD EPYC 9V74 and 9V45 and Intel Xeon 6975P-C and Platinum 8573C, in 8 of 8 comparisons.
   - **The 7763 differs.** The AMD EPYC 7763 differed from that group in 14 of 14 comparisons: the port at K0 and K1 and at dt₀ + 1 and + 2 ulps, and PC-M2. One same-model 7763 comparison, PC-M2 BDF2 1e-6, agreed.
   - **The mechanism is inferred, not tested:** vector-width-dependent code generation, AVX2 on the 7763 against AVX-512 on the others. §4.4 records the flags.
   - **Consequences:**
     - all arms of a (cell, replicate) run in one job;
     - the host class is recorded;
     - analysis treats the job as the block.
2. **Replicates are deterministic.** The unit is dt₀ = 0.01 + k ulps. A realization is reproducible given the program, dt₀ and the host class.
3. **The spread** across 4–6 distinct K0 realizations per 64² seed-42 cell:
   - JVPs: CV 0.5–5.1%, range up to 15.4%;
   - accepted attempts: CV 1.1–4.4%;
   - rejected attempts: CV 2.0–7.2%.
   - **K1:** three cells have two distinct cross-class realizations, with JVP differences of 4.1–11.3%. BDF2 1e-4 has one distinct realization across its two AVX-512 runs.
4. **K1 against K0** (64² seed 42, all realizations): the K1/K0 JVP ratio is 0.131–0.141 (BDF2 1e-4), 0.176–0.193 (BDF2 1e-6), 0.275–0.346 (CN 1e-4) and 0.289–0.348 (CN 1e-6).
