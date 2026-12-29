# PC-D1: which diagnostic tells in advance whether a preconditioner is enough?

**Status.** To be registered before any run.

## 1. Question
A user runs a stiff problem with the FFT preconditioner. Before paying for the whole run, or before writing a better preconditioner, the user wants to know
- whether the solves will fail at core's budget of 50 Krylov iterations,
- which budget is enough,
- how much a better preconditioner would save.

Three readings are compared. All use Newton systems that the solver visits.

| Reading | What it is | Cost per system |
| --- | --- | --- |
| Field of values | ν, the smallest eigenvalue of (A + Aᵀ)/2. The origin lies outside W(A) exactly when ν > 0, because A is real | about 25 to 50 products with A and as many with Aᵀ |
| Reaction size | σ = c · max‖R′(x₀)‖₂ over the grid points | none |
| Trial solve | k, the iterations of GMRES without a restart to 1e-6 | k products with A |

A = P⁻¹(I − c(DΔ + R′(x₀))) on the interior points, with x₀ the Newton start and c the step coefficient of the solve. k_F and ν_F are for the FFT preconditioner, k_M and ν_M for mean-field.

`benchmarks/pc_d1_measures.py` (attached) implements the readings and three of the problems.

## 2. Cells
64², `restart` = `max_krylov_iters` in every arm, `newton_tol` 1e-8.

| Problem | Seed | Methods | rtol | T | First step |
| --- | ---: | --- | --- | ---: | ---: |
| Schnakenberg, as in PC-M12 | 60 | CN, BDF2 | 1e-4 | 100 | 0.01 |
| Rescaled Brusselator, as in PC-M12 | 60 | CN, BDF2 | 1e-4 | 100 | 0.01 |
| Three fields, as in PC-M12 | 60 | CN, BDF2 | 1e-4 | 100 | 0.01 |
| Gierer–Meinhardt | 60 | CN, BDF2 | 1e-4 | 100 | 0.01 |
| Lengyel–Epstein | 60 | CN, BDF2 | 1e-4 | 100 | 0.01 |
| FitzHugh–Nagumo | 60 | CN, BDF2 | 1e-4 | 100 | 0.01 |
| Gray–Scott, Hopf, Turing, as in PC-M12 | 42 | CN | 1e-6 | as in PC-M12 | as in PC-M12 |

That is 15 cells, 12 stiff and 3 controls. The last three stiff problems are, on the unit square with γ = 1000:
- **Gierer–Meinhardt:** u_t = Δu + γ(0.1 − u + u²/v), v_t = 40Δv + γ(u² − v), from (1.1, 1.21) with 1% noise.
- **Lengyel–Epstein:** u_t = Δu + γ(12 − u − 4uv/(1 + u²)), v_t = 13.5Δv + 2.7γ(u − uv/(1 + u²)), from (2.4, 6.76) with 1% noise.
- **FitzHugh–Nagumo:** u_t = Δu + γ(u − u³ − v), v_t = 20Δv + γ(3u − 2v), from noise of size 0.01 around zero.

## 3. Runs per cell
All runs are counted. No times are measured.

| Run | Preconditioner | Budget | Use |
| --- | --- | ---: | --- |
| F150 | FFT | 150 | truth for the gain |
| M150 | mean-field | 150 | truth for the gain, and the source of the systems |
| F50 | FFT | 50 | truth for the failures. It stops after 3,000 attempts if T is not reached |
| M50 | mean-field | 50 | reported |
| FB | FFT | B, from §4 | truth for the budget |

**Recording.** A second M150 run records x₀, c and the first residual b of every s-th solve. s is the largest odd number with at least 150 recorded solves, or 1. An odd s takes both solves of a step in turn. Systems with b = 0 are left out. The attempts and accepted steps of the recording run must equal those of the counted run.

## 4. The early state
It is the Newton start of the first CN or BDF2 solve at t ≥ 0.02 T in the recording run, recorded in addition. The trial solves there use c = 0.5 and c = 1 (core's largest step is 1) and three right-hand sides, `RandomState(q).randn(size)` for q = 0, 1, 2. K is the largest k_F of these six solves, with a cap of 300. **B = ⌈1.25 K⌉**, at least 50.

The early state is taken from the mean-field run. This does not favour the prediction: before t = 0.02 T, FFT with a budget of 150 visits the same states up to the solver tolerance.

## 5. Questions and limits
A solve that reaches the cap counts as 301 iterations.

| | Question | Holds if |
| --- | --- | --- |
| Q1 | Is "origin outside" safe? | k_F ≤ 50 in every recorded system with ν_F > 0 |
| Q2 | Does "origin inside" show that 50 iterations are too few? | at least 80% of the recorded systems with ν_F ≤ 0 have k_F > 50 |
| Q3 | Does the field of values separate the preconditioners? | the signs of ν_F and ν_M differ in at least half of the recorded systems with k_F > 50 and k_M ≤ 50 |
| Q4 | Do trial solves predict the gain? | Σk_F / Σk_M over the recorded systems is within 25% of the ratio of the Krylov iterations of F150 and M150, in at least 13 of 15 cells |
| Q5 | Does the early state predict failure at 50? | "K > 50" agrees with "F50 loses more than 1% of its attempts to solver failures" in at least 14 of 15 cells |
| Q6 | Does the early state predict a sufficient budget? | FB reaches T and loses at most 1% of its attempts in at least 14 of 15 cells |

Q1 to Q3 pool the systems of all cells, and are also reported per problem. A cell with a missing or incomplete run counts against Q4, Q5 and Q6, except that F50 may stop at its limit.

**What the outcomes mean.**
- **Q1 holds, Q2 and Q3 fail:** the field of values is a safe sign that the solves do not need help. It does not show when they do, and it does not choose between preconditioners.
- **Q2 and Q3 hold:** the field of values decides by itself, and the exploratory finding was wrong.
- **Q4 holds:** trial solves on visited systems show what a better preconditioner can save, before it is built into the solver.
- **Q5 and Q6 hold:** one early state is enough to choose the budget.
- **Any of Q4, Q5 or Q6 fails:** the procedure is described without that step.

**Reported without a verdict:**
- the same forecast as in Q5 from ν_F ≤ 0 and from σ > 100, on the same six systems without the right-hand sides;
- the rank correlation of −ν_F and of σ with k_F;
- the relative residual after 50 iterations, for both preconditioners;
- the cells in which k_M exceeds 50 and M50 still loses at most 1% of its attempts;
- the products that each reading needs.

## 6. What has been seen
Exploratory, with other seeds. Two groups:

**728 systems of eight problems,** all of the above except FitzHugh–Nagumo, CN, rtol 1e-4.
- Q1: 507 systems with ν_F > 0, largest k_F 19.
- Q2: 88 of 221 systems, that is 40%.
- Q3: the signs differ in 2 of 76 systems.
- Q5, one cell per problem: K > 50 on the five stiff problems and K ≤ 39 on the three controls. F50 fails on Schnakenberg and on both Brusselator problems. F50 was not run for Gierer–Meinhardt and Lengyel–Epstein.

**The 20 cells of PC-M12 at 64²,** predicted after its counts were known. The prediction has no free parameter.
- Q4: errors from −18.5% to +3.1%, with a median of −7.5%.
- Early state, 12 cells at rtol 1e-4: K is 84 to 163. The largest later k_F of the sampled systems is between 0.68 and 1.08 times K.
- k_M exceeds 50 in 15 of the 20 cells, and M50 loses at most one attempt there. So a count above the budget does not always mean failure.

FitzHugh–Nagumo was run once with seed 1 to check that it forms a pattern and finishes: 86,526 JVPs with F150 and 51,010 with M150. No reading was taken there.

## 7. Price
Free hosted runners. Expected: 5 to 8 runner-hours in 15 parallel jobs. The ceiling is 10. If the price is above it, F50 stops after 1,500 attempts.

**Not covered:** grids other than 64², the GPU, float32, non-periodic boundaries.
