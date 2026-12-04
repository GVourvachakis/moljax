# Mean-field reaction-aware preconditioner: pre-registered protocol

This protocol was fixed before any measurement. Later changes go in the change log with their reason.

## Question
moljax's FFT diffusion preconditioner P_D = I − γh·D·L inverts only the constant-coefficient diffusion part of the Newton matrix A = I − γh(D·L + J_R(u)). So P_D⁻¹A = I − γh·P_D⁻¹J_R leaves the reaction stiffness unpreconditioned on the low Fourier modes.

This study asks whether the mean-field preconditioner P_MF = I − γh(D·L + J̄) reduces GMRES work on the states moljax's own adaptive integrators visit, at what cost, and how robustly. Here J̄ is the spatial mean of the pointwise reaction-Jacobian blocks, and P_MF needs one s×s solve per Fourier mode.

On periodic grids P_MF is the Frobenius-optimal block-circulant approximation of A (T. Chan's optimal circulant construction applied blockwise). On DST/DCT grids the corresponding optimal per-mode block is the weighted mean J̄_k = Σ_j Q_jk² J(x_j).

## Systems, states and step sizes
- Systems: Brusselator Hopf (b = 3.4) and Turing (b = 1.8), Schnakenberg (γ = 1000) and Gray–Scott. Periodic FFT models at N = 64 and 128, and 256 for Schnakenberg; one DCT case if supported.
- States: 10 accepted states per run of moljax's adaptive CN (and BDF2 where available) at rtol 1e-4 and 1e-6, plus the homogeneous steady state.
- Step sizes: the accepted h at each state, and the forced grid h·ρ(J̄) ∈ {0.1, 0.3, 1, 3, 10}.
- Right-hand sides: the actual Newton residual, a seeded Gaussian vector and a seeded smooth field.

## Preconditioners
Identity (N = 64), FFT diffusion, pointwise block-Jacobi (N = 64), multiplicative splitting in both orders, and mean-field.

## Measurements
- Right-preconditioned, unrestarted GMRES (cap 400) to a relative physical residual of 1e-8. Record iterations, the physical residual and flags.
- Stiffness descriptors per state: ρ(J̄), max local ρ(J − J̄), λ_max(sym J̄), max local λ_max(sym J) and ‖J − J̄‖_F/‖J‖_F.
- Apply cost on the laptop CPU: warmup, block_until_ready, median ± IQR over 50 calls.
- Field-of-values diagnostics of A·P⁻¹ for two states per system.

## Hypotheses and decision rule (thresholds fixed here)
- H1 Exactness: at homogeneous states, ‖A − P_MF‖_F ≤ 1e-12‖A‖_F, and GMRES with P_MF converges in at most 2 iterations for every h.
- H2 Benefit: on visited states, in every cell with h·ρ(J̄) ≥ 1, the median over states and right-hand sides of iters(MF)/iters(FFT) is ≤ 0.6, and MF ≤ FFT in at least 90% of (state, h, rhs) cells.
- H3 Mesh: at fixed h·ρ(J̄), the median MF iteration count changes by at most 25% from N = 64 to 128 (and to 256 for Schnakenberg).
- H4 Negative control: at h·ρ(J̄) ≥ 3, the multiplicative splitting (either order) needs more iterations than FFT diffusion (median).
- H5 Relevance (descriptive): the distribution of h_visited·ρ(J̄) per system and tolerance. Expectation: Schnakenberg γ = 1000 reaches h·ρ ≥ 1 at rtol 1e-4; the Brusselator regimes do not.
- H6 Cost: MF apply time ≤ 1.5 × FFT apply time (median), and the estimated time to solution, iterations × (apply + matvec), of MF ≤ FFT wherever H2 holds.
- H7 Geometry (descriptive): for states where MF at least halves the iterations, the distance of the FoV of A·P⁻¹ from the origin, for FFT and for MF.

Decision: if H1, H3 and H6 hold and H2 holds on at least two systems, the next step is a design note to the moljax author proposing a state-aware preconditioner protocol and the mean-field preconditioner, plus the mean-field integrator study. Otherwise the outcome is written up as a negative result, and the integrator study proceeds only for systems where H2 held.

## Scope
CPU only (laptop CPU (AMD Ryzen 7 5800H)). Iteration counts are the primary evidence; wall-clock times are secondary. No change to moljax core in this study.

## Change log
- 2026-12-04: Amendment A1 (PC_MF_AMENDMENT_A1.md), registered before the registered GMRES, FoV and apply-cost measurements; preliminary pilot and harness-check data are disclosed there and excluded.
- 2026-12-04: Amendment A2 (PC_MF_AMENDMENT_A2.md), registered after the runner states stage and before any registered GMRES, FoV or apply-cost measurement.
