# Amendment A1 to the mean-field preconditioner protocol

Registered 2026-12-04, before any registered GMRES, field-of-values or apply-cost measurement. Preliminary data from cost pilots and a harness check exist; they are disclosed under Status and excluded from every evaluation. It changes none of the following:
- hypotheses H1–H7, their thresholds and the decision rule;
- systems, grids, integrators and tolerances;
- step-size sets and right-hand sides;
- the GMRES settings of the registered measurement: right preconditioning, unrestarted, relative physical residual 1e-8, cap 400. The integrators' own Newton–Krylov solves inside trajectory generation keep moljax's settings.

## Status at registration
- 11 trajectories (110 states) are completed and archived with SHA-256 manifests on the laptop. The registered GMRES, FoV and apply-cost sweep has not started.
- Preliminary data exist and are excluded:
  - GMRES iteration counts from cost-pricing pilots: Brusselator Hopf, periodic, N = 64, 4 state-step cells;
  - aggregate pricing timings: Brusselator Turing, periodic, N = 64, 2 cells;
  - a harness check: Brusselator Hopf, periodic, N = 8, with 1 state-step cell, 2 FoV probes and 4 apply-timing groups.
  The executing agent produced them only to price the sweep and to check the code. They are archived with SHA-256, are never pooled with or substituted for registered measurements, and enter no hypothesis test. The pilot cells belong to registered configurations, which the registered sweep measures in full on its own states (A1.8). The harness check (N = 8) lies outside the registered grids and remains a code check only.
- Before this amendment was drafted:
  - the project lead had seen progress messages giving a pilot duration and an approximate range of iteration counts pooled over arms;
  - the advisor who drafted it had seen the projected pricing total, and may have seen the same messages;
  - neither had seen any per-arm, per-state or mean-field-versus-FFT result.
- The authors also saw the following from the trajectory stage (H5 is descriptive):
  - Schnakenberg CN, N = 64, rtol 1e-4 reached a visited h·ρ(J̄) of 45.45, with 9 of 10 snapshots at or above 1.
  - Brusselator Turing crossed h·ρ(J̄) = 1 on both the periodic and the Neumann grid, contrary to the expectation stated under H5. That expectation stays as registered; the observation will be reported against it.

## Reasons
1. On 2026-12-04 the laptop had three out-of-memory events (01:21, 01:47 and 01:52 local time). At 01:21 and 01:47, up to three trajectory workers, each planned at about 2 GB of arrays, ran beside pilot or test work. The 01:52 event interrupted the serial, memory-limited retry. A priced subset came to 6.83 h for two grids, above the 6-h cap. The registered sweep cannot run on that host as specified.
2. Yuan & Zegeling (arXiv:2610.27262, 2026, preprint, §4.4) use a spatially constant approximation of the reaction Jacobian in a per-mode preconditioner: the midrange of the diagonal entries for scalar reactions, a structured block for FitzHugh–Nagumo, and a diffusion-only fallback when a shifted Fourier-mode matrix fails a nonsingularity check. A1.1 extends the scalar midrange entrywise to systems, and A1.2 makes the fallback test explicit.
3. Standard GMRES theory gives a checkable bound for the mean-field arm (A1.4).

## A1.1 Added arm: mean-field-midrange (periodic grids)
J̃ is the entrywise midrange of the pointwise blocks, (min_x J_ij(x) + max_x J_ij(x))/2. It is applied like mean-field. It is descriptive only: no hypothesis uses it.

## A1.2 Nonsingularity guard (mean-field, midrange and trigonometric variants)
For each mode k, M_k = I − γh(λ_k D + J̄\_k). If σ_min(M_k) < 1e-10·max(1, ‖M_k‖₂), that mode uses I − γhλ_k D instead. Each cell records its number of fallback modes. Cells with any fallback are flagged. H1 and H2 are evaluated as registered, flagged cells included, and are also reported without the flagged cells.

## A1.3 Added covariates per (state, h) (periodic grids unless stated)
- e_max = max_x ‖J_R(x) − J̄‖₂ and e_rms = (mean_x ‖J_R(x) − J̄‖\_F²)^(1/2). ẽ_max is e_max with J̃ in place of J̄.
- δ̂\_MF(h) = γh · e_max · max_k ‖M_k⁻¹‖₂, an upper bound for ‖γh(J_R − J̄)P_MF⁻¹‖₂.
- δ̂\_FFT(h) = γh · max_x ‖J_R(x)‖₂ · max_k ‖(I − γhλ_k D)⁻¹‖₂.
- r\_∞ = e_max · max_k ‖(λ_k D + J̄)⁻¹‖₂, computed in floating point; it is recorded as infinite if any block inverse is non-finite.
- A state is "mean-field-stable" if every eigenvalue μ of every block λ_k D + J̄ satisfies Re μ ≤ 1e-12·max(1, ‖λ_k D + J̄‖₂).
- min_k σ_min(M_k).
- On DCT grids: max_k ‖J̄\_k − J̄‖₂, the distance of the weighted per-mode means from the plain mean. δ̂ is not defined there.
- γ is the integrator's own: 1/2 for CN, and 1/α₀ for variable-step BDF2, with α₀ = (1 + 2r)/(1 + r) and r = h/h_prev (CN for the starting step), as moljax's Newton–Krylov step defines it.

## A1.4 H8 (added; registered before any registered GMRES data)
- **H8a, consistency (backed by a theorem).** The registered measurement starts GMRES from a zero initial guess. With right preconditioning, A·P_MF⁻¹ = I − γh(J_R − J̄)P_MF⁻¹, so choosing p(z) = (1 − z)^k in the GMRES minimization gives ‖r_k‖ ≤ δ̂\_MF^k ‖b‖ for the right-hand side b. For every periodic mean-field cell with no fallback and δ̂\_MF < 1, define k\* = 0 if b = 0, k\* = 1 if δ̂\_MF = 0, and k\* = ⌈ln(1e-8)/ln δ̂\_MF⌉ otherwise. The iteration count must not exceed k\* + 1. A censored solve (A1.5) violates H8a if k\* + 1 ≤ 400 and is unassessable otherwise. Defective records (A1.5) are listed as defects. A violation is reported as an implementation or rounding defect, not as a scientific result.
- **H8b, saturation (prediction).** The prediction covers visited periodic states that are mean-field-stable and have r\_∞ < 1. On them, the median mean-field iteration count at h·ρ(J̄) = 10 is at most 1.25 times the median at h·ρ(J̄) = 3, while the median FFT count at 10 is at least 1.25 times the median at 3.
  - H8b is supported if this holds for every (system, N) with at least 5 qualifying states.
  - No prediction is made for other states. They are reported descriptively, as iterations against γh·e_max and against r\_∞.

## A1.5 Censored and defective solves
Every solve record is classified, in this order, and no record is dropped:
1. **defective**: a breakdown without reported convergence, a non-finite physical residual, or a disagreement between the convergence flag and the independently measured physical residual. The actual iteration count is kept in the records, and each defective record is listed individually.
2. **valid**: the solver reports convergence and the physical residual meets the tolerance, including convergence at exactly the cap and a breakdown at which both hold (for example the first-iteration breakdown expected at homogeneous states).
3. **censored**: the solve exhausts the cap without reported convergence, with a finite physical residual above the tolerance. The stored count is the cap (400), a lower bound on the true count.
Any record that fits none of these is defective.

A median is "censored" if it equals the cap, or if any value entering it is censored: the middle value, or either of the two middle values for an even count. A censored median is reported as a lower bound, "≥ m", where m is the median of the stored counts. Every reported median states how many censored and defective records entered it.

In every hypothesis evaluation, a defective record enters with the value least favourable to that hypothesis: +∞ or 0 iterations (or time to solution), whichever weakens the claim. The rules for censored records:
- **H2.**
  - A cell whose mean-field solve is censored, or with any defective arm, counts as MF > FFT and enters the ratio median as +∞, whatever the FFT count.
  - A ratio with only the FFT solve censored enters with the stored count; it is an upper bound on the true ratio.
- **H3.** If either median compared is censored, or either set contains a defective mean-field record, H3 is not supported for that comparison.
- **H4.** If the FFT median of a set is censored, H4 is not supported for that set. Otherwise the splitting median is computed from the stored counts and compared with the FFT median.
- **H6.** A censored mean-field solve enters H6 with an infinite time to solution.
- **H8b.** If the mean-field median at h·ρ(J̄) = 3 or 10, or the FFT median at h·ρ(J̄) = 3, is censored, H8b is not supported for that (system, N). The FFT median at h·ρ(J̄) = 10 enters with its stored count, a lower bound.

Each rule can only make the hypothesis it touches harder to support than under the registered analysis. None can make a verdict more favourable than the true, uncensored counts would.

## A1.6 No early caps
Every registered solve runs until convergence, breakdown or the registered cap of 400. The optional splitting-arm cap of earlier drafts is withdrawn: a solve stopped early cannot reveal a later breakdown, so its classification under A1.5 would not be the full-cap one.

## A1.7 Hosts
Iteration counts depend on the host only through floating-point evaluation order. Registered counts may come from any x86-64 CPU host that runs the same pinned Python, jax, jaxlib, numpy and scipy versions. GitHub-hosted runners are included. Every record stores the package versions and the CPU model.
- **Canary set.** The canary set is fixed and written to the repository before any registered measurement:
  - for each system at N = 64 (the four periodic systems and the DCT case), its homogeneous state at h·ρ(J̄) = 1 and 10;
  - 5 seeded-random visited states per system at their visited h;
  - the seeded Gaussian right-hand side;
  - the FFT and mean-field arms.
  Every measurement job runs the whole canary set first.
- **Gate G-host.** The counts of a job, or of another host, are pooled with those of the reference job (the first job in the workflow's matrix order) only if, on the canary set:
  - the H1 cells are identical;
  - |Δ iterations| ≤ max(1, 0.02·iterations) in at least 95% of the other cells;
  - the A1.5 classification (valid, censored or defective) agrees in every cell.
  Otherwise its counts are reported separately, by CPU model, and never pooled.
- Apply-cost timing (H6) is measured on the laptop only, under its run-safety rules, and is never mixed with timings from other hosts.

## A1.8 Budget, trajectories and states
- The 6-h cap applies per measurement session on the laptop and per job on any other host.
- The registered drop order (first Gray–Scott N = 128, then the rtol 1e-6 states) and the per-integration time limits below are the only scope reductions allowed without a further amendment registered before measurement.
- Trajectories may record states with bounded memory: sparse accepted-index recording, or segmented integration that carries the controller state across segments. If the accepted-step sequence then differs from an unsegmented run, that is reported as a deviation for the runs affected.
- The historical laptop archives used a 20-minute elapsed-time limit per configuration, covering all passes, and did not record process CPU time separately. GitHub-hosted runners use a 120-minute elapsed-time limit per integration pass (a configuration may need a count-only pass and a sparse replay within the job's 6 hours) and record process CPU time separately. Configurations skipped by a limit are recorded with the host and the elapsed time, and on runners also the CPU time.
- Each configuration's measured states come from a single trajectory-generation run. If a configuration is generated again on another host, the new archive is used for all of that configuration's measurements. The earlier archive is kept for a descriptive cross-host comparison only.
- The laptop's run-safety rules are kept in a separate operational note, outside this protocol.
