# Ghost rows at matched interior accuracy: GMRES iterations on the 105 frozen systems (protocol v1)

**Status.** Version 1, registered before any run. A wording conflict found before the run goes verbatim into `PROTOCOL_ERRATA.md`. A conflict in an input, a computation, a gate or an output stops the work.

## 1. Question
Pavlov asked for this number before he decides on a ghost-row correction in core (email, 22 Dec 2026). The question: on the 105 frozen Newton systems, how many GMRES iterations does the padded system need, compared with the interior system, to reach the same interior accuracy?

**What is already known.**
- **Core's Krylov stopping test** is relative to the whole padded right-hand side. The ghost entries make that norm 3.2 to 9.1 times the interior norm (group medians, up to 237).
- **At core's stop,** the interior relative residual is above 1e-6 on 69 of the 105 systems (PC-P1 follow-up E1, `benchmarks/results/pc_p1/followups.json`).
- **Pavlov's measurement, not ours** (email, 20 Dec):
  - at 64², the stored ghost values grow roughly linearly in time, about 4,566 per time unit;
  - a mask on the residual's ghost rows lowered CN's solver-failure rejections from 6,240 to 4,621, against a noise band of 5,583 to 6,240 for the unchanged library.

**Scope.** This study measures the linear solve only. The ghost rows also enter the Newton norm and the line search; those effects, and any trajectory effect, are not measured here.

## 2. Systems and host
**The systems.** The 105 systems of the PC-P0 attribution study:
- 71 come from failing attempts and 34 from accepted ones;
- together they come from 40 sampled attempts of the four 64² trajectories (CN and BDF2, rtol 1e-4 and 1e-6).

They are rebuilt by the existing loaders (`benchmarks/pc_p0_krylov_flags.py`, `benchmarks/pc_p1_levers.py` `FrozenSystem`) from the saved attempt states and the replay archive, as in PC-P0 and PC-P1. The operator is J, left-preconditioned by P0, core's FFT diffusion preconditioner.

**The systems are clustered.** The 105 systems come from 40 attempts, so they are not independent. Every summary is also given per attempt.

**The host.** The laptop CPU (AMD Ryzen 7 5800H), where PC-P0 and PC-P1 rebuilt the systems.
- No per-iterate digest was recorded, so this is the one host on which the same systems can be expected.
- It runs under the laptop admission rules: at least 6 GiB available, at most 256 MiB of swap, inside `systemd-run --user --scope -p MemoryMax=1536M -p MemorySwapMax=0`, from a plain terminal, one process.
- The run is not timed.
- Package versions are recorded and compared with PC-P1's provenance.

## 3. Gates
- **G-R, reproduction.** For every system, arm S0 (§4) under setting U, which is E1's own configuration (P0, unrestarted, cap 400, as recorded in `followups.json`), must reproduce E1's record:
  - the same iteration count;
  - the interior relative residual at the stop within 1e-8 relative.

  If any system fails, STOP and report it. A mismatch means the rebuilt systems are not the recorded ones.
- **G-S, structure.** The matched-accuracy definition needs the interior rows to be independent of the ghost entries. On every system:
  - perturb the ghost entries of a random vector x by a random vector of the same norm;
  - the interior part of P0·J·x must change by at most 1e-13 relative.

  If any system fails, STOP: the interior residual would then not be a common measure across the arms.

## 4. Arms and settings
**The arms.** All use left preconditioning by P0 and core's CGS2 Arnoldi with Givens rotations.

| Arm | System | Right-hand side | Stopping test |
| --- | --- | --- | --- |
| S0 | padded | as built | core's: ‖P0(b − Jx)‖₂ / ‖P0·b‖₂ ≤ 1e-6 over the padded vector |
| S1 | padded | as built | interior: ‖(P0(b − Jx))_I‖₂ / ‖(P0·b)_I‖₂ ≤ 1e-6 |
| S2 | padded | ghost rows set to zero (the residual mask, at the linear level) | interior, as S1 |
| S3 | interior only (PC-P1's reduced operator: embed in zero padding, apply, restrict) | interior part | interior, as S1 |

**Why the interior measure is common to the arms.** By G-S, (P0·J·x)_I depends on x_I alone. So the interior residual, and the interior solution x\*_I of J_II·x_I = b_I, are the same in S1, S2 and S3.

**The Krylov settings,** for every arm:
- **K0:** restart 20, at most 60 iterations, core's default cycle rule;
- **K1:** restart 50, at most 50 iterations;
- **U:** unrestarted, capped at 400 iterations, as in E1.

**The reference.** For each system, x\*_I comes from an unrestarted S3 solve to an interior relative residual of 1e-13, capped at 1,000 iterations. The residual reached is recorded.

## 5. Measurements
**Per system, arm and setting:**
- the iterations to reach the stopping test, or "not reached" at the setting's limit;
- the interior relative residual at exit;
- the interior forward error at exit, ‖x_I − x\*_I‖₂ / ‖x\*_I‖₂.

**Per system:**
- the ratio ‖b_G‖₂ / ‖b_I‖₂;
- the attempt's time t, method, rtol, outcome (failing or accepted) and solve role;
- S0's interior residual (the E1 reproduction).

**Summaries:**
- per group (method × rtol × outcome): the median and range of the iterations per arm and setting, and the number of systems that reach the stop within K0's and within K1's limit;
- the paired differences S1 − S3 and S2 − S3 in iterations (U setting), and S1 − S3 in the number that reach the stop under K0 and K1;
- the same, per attempt (the median over each attempt's systems);
- ‖b_G‖ / ‖b_I‖ against t, as data.

No threshold or recommendation is registered. The decision on a core correction is Pavlov's.

## 6. Outputs
On branch `experiment/ghost-matched-interior`, cut from `experiment/pc-p0-krylov-flags` at 864ca09:
- `benchmarks/results/ghost_matched/ghost_matched.json`;
- `benchmarks/results/ghost_matched/GHOST_MATCHED.md`, tables only, generated from the JSON;
- the provenance: the commit, the script SHA-256, this protocol's SHA-256, the package versions and the CPU model.

No host names, user names or absolute paths are recorded.

## 7. Order
1. Register this protocol byte for byte.
2. The script and a smoke test on a small synthetic padded system, checking G-S and the arms' stopping tests. Fork CI by `workflow_dispatch`.
3. The laptop run: admission, then G-R and G-S, then the arms.
4. The results commit, then the report.
