# Amendment A2 to the mean-field preconditioner protocol

Registered 2026-12-04, after the runner states stage (GitHub Actions run 47361488409) and before any registered GMRES, field-of-values or apply-cost measurement. It changes no threshold of H1–H8, no system, grid, integrator, tolerance, step size, right-hand side or GMRES setting, and no A1 rule except where A2.3 says how A1.7 and A1.8 apply to more than one runner run.

## Status at registration
- States: 36 visited-state trajectories (360 states) and 10 homogeneous states were generated on GitHub-hosted runners (A1.8). The four Schnakenberg N = 256 trajectories reached the 120-minute A1.8 limit in their count pass and are recorded as skipped. N = 256 enters the study only through its homogeneous state.
- The authors have seen:
  - the triage: the registered descriptors, the A1.3 covariates, H5 and the H8b eligibility counts;
  - a descriptive comparison of runner and laptop trajectory counts;
  - a reconstruction of the FoV probe selection from the archived descriptors.
  No registered GMRES, FoV or apply-cost value exists.
- Trajectory settings, not fixed by the protocol and recorded here:
  - moljax's adaptive driver, with initial step 0.01, atol = 0.01·rtol, and dt_max = 1.0 (5.0 for Gray–Scott);
  - moljax's step acceptance, which rejects a step whose error ratio exceeds 1 or whose Newton–Krylov solve fails;
  - for CN and BDF2, an error estimate that compares with a backward-Euler solution, whose solve must also converge and be finite.
  Visited step sizes are bounded by dt_max, so H5 is conditional on these settings.

## A2.1 Consequences of the states stage (no rule changes)
- H3 for Schnakenberg is assessed from N = 64 to 128 only.
- H8b: in each of the eight periodic system/grid groups, 0 of 40 visited states are mean-field-stable with r\_∞ < 1. No group reaches the 5 qualifying states that H8b requires, so H8b is reported as not assessable and enters no decision. An empty set of groups is never read as support.
- H5: h_visited·ρ(J̄) ≥ 1 occurs only for Schnakenberg, and for Brusselator Turing at rtol 1e-4; Hopf and Gray–Scott never reach 1. The decision rule is unchanged, but each system's H2 verdict is reported with the number of its visited states and the number with h_visited·ρ(J̄) ≥ 1, so that support at forced step sizes the solver never visits is not mistaken for practical benefit.

## A2.2 H6 sessions
The laptop apply-cost stage runs in two separate sessions, at least 30 minutes apart, each in a fresh process with the arms in a seeded random interleaved order. H6 is evaluated in each session and holds only if it holds in both. Both sessions are reported.

## A2.3 Measurement execution
- The registered cells and FoV probes are enumerated before the first solve, and their number and checksum are recorded.
- FoV probes: for each system and basis, the visited state with the largest relative fluctuation and the homogeneous CN state of the same system, grid and basis, at h·ρ(J̄) = 1 and 3. The probe states are selected once, at enumeration, with the registered descriptor calculation, and recorded with the enumeration; no job or later run selects them again. Some candidates differ only at round-off level.
- Measurement runs on GitHub-hosted runners in jobs that each stay within the A1.8 6-hour cap. Sharding keeps every job within the cap, so the A1.8 drop order is not triggered and no registered cell is dropped.
- Every job runs the A1.7 canary set first, then appends one record per completed cell to a checkpoint that is uploaded even when the job stops early.
- A cell or probe is complete when a job that passes G-host has recorded it, and a complete cell is never measured again.
- Later runs of the same measurement code schedule exactly the planned cells and probes that are not complete: those never reached, those interrupted, and those recorded only by jobs that fail G-host. Apart from the canary, through G-host, no recorded result determines whether a cell is scheduled again. Records from jobs that fail G-host are kept and reported separately, as A1.7 requires.
- Across runs, the G-host reference is the first job, in matrix order, of the first measurement run that completed the canary set.
- If cells remain incomplete after three measurement runs, each hypothesis that uses them is reported as incomplete, and no decision is drawn.

## A2.4 Descriptive additions (no hypotheses)
- Accepted and rejected steps per trajectory configuration.
- Iterations against min_k σ_min(M_k), δ̂\_MF and r\_∞, per arm.
