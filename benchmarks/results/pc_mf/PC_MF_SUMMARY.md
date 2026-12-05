# PC-M1 Stage summary

On the visited states sampled by this study, mean-field preconditioning met the registered iteration-benefit test for Brusselator Turing only. The mesh criterion failed, so the design-note gate was not met. Under the registered rule, any follow-on integrator study would be restricted to Turing.

Source: `pc_mean_field_study.json`, `/hypotheses/decision`.

## Method and provenance

The [protocol](../PC_MF_PROTOCOL.md), [Amendment A1](../PC_MF_AMENDMENT_A1.md) and [Amendment A2](../PC_MF_AMENDMENT_A2.md) define the study. It uses periodic FFT grids at N = 64 and 128 for Brusselator Hopf, Brusselator Turing, Schnakenberg and Gray–Scott, with a Neumann/DCT Turing case at N = 64. The four Schnakenberg N = 256 trajectories reached the elapsed limit in the count pass. Only the homogeneous state entered at N = 256. The completed runners supplied ten accepted snapshots per CN or variable-step BDF2 trajectory at rtol 1e-4 or 1e-6.

Source: `pc_mean_field_study.json`, `/trajectory_inventory`.

The tested steps were the visited step and the five forced values of h·ρ(J̄) 0.1, 0.3, 1, 3 and 10 (homogeneous states have the forced values only). The right-hand sides were the Newton residual, a seeded Gaussian vector and a seeded low-pass field. The arms were FFT diffusion, mean-field, both multiplicative orders, identity and pointwise block-Jacobi (the last two at N = 64 only), and the descriptive midrange arm (periodic only). The DCT mean-field arm uses weighted per-mode blocks.

Source: `enumeration.json`, `/items`.

The registered solves used unrestarted right-preconditioned GMRES from zero, at relative physical residual 1e-8 with cap 400. The classifications and median rules are those of A1.5.

Source: `publication_manifest.json`, `/methods/gmres`.

[States run 47361488409](https://github.com/GVourvachakis/moljax/actions/runs/47361488409) supplied 36 visited trajectories (360 states) and ten homogeneous states. [Measurement run 47429103216](https://github.com/GVourvachakis/moljax/actions/runs/47429103216) pooled all 40,650 planned solves and 40 probes without a resume. [Summary run 47469577508](https://github.com/GVourvachakis/moljax/actions/runs/47469577508) computed the hosted result before the two existing laptop H6 files were used to finalise it. The enumeration and probe choices, including the runners-up, are pinned in `enumeration.json` and `frozen_probes.json`.

Source: `publication_manifest.json`, `/methods`.

Source: `pc_mean_field_study.json`, `/counts`.

Source: `enumeration.json`, `/frozen_probes`.

## G-host and solve classifications

The reference was matrix job 0 of run 47429103216. All 47 jobs completed the 90-solve canary. The counts below are over jobs except for the within-band column, which counts non-homogeneous canary solves. The per-job census is in `checkpoint-census.csv`.

Source: `pc_mean_field_study.json`, `/G_host`.

| CPU model | Jobs | H1 identical | Within band | Classification agreement | Pooled |
| --- | --- | --- | --- | --- | --- |
| AMD EPYC 7763 64-Core Processor | 10 | 10/10 | 500/500 | 10/10 | 10/10 |
| AMD EPYC 9V45 96-Core Processor | 7 | 7/7 | 350/350 | 7/7 | 7/7 |
| AMD EPYC 9V74 80-Core Processor | 7 | 7/7 | 350/350 | 7/7 | 7/7 |
| INTEL(R) XEON(R) PLATINUM 8573C | 1 | 1/1 | 50/50 | 1/1 | 1/1 |
| Intel(R) Xeon(R) 6975P-C | 22 | 22/22 | 1100/1100 | 22/22 | 22/22 |

Source: `pc_mean_field_study.json`, `/G_host/jobs`.

| Arm | Valid | Censored | Defective |
| --- | --- | --- | --- |
| FFT after pointwise | 5790 | 990 | 0 |
| FFT diffusion | 6218 | 562 | 0 |
| Identity | 3008 | 742 | 0 |
| Mean field | 6314 | 466 | 0 |
| Mean-field midrange | 5526 | 504 | 0 |
| Pointwise after FFT | 5756 | 1024 | 0 |
| Pointwise block-Jacobi | 2436 | 1314 | 0 |
| Total | 35048 | 5602 | 0 |

Source: `pc_mean_field_study.json`, `/classifications`.

## Registered results

**H1, homogeneous exactness — supported.** 300 mean-field solves over 100 homogeneous state–step cells had no failures. The largest relative Frobenius defect was 1.10947e-16 (limit 1e-12), and the largest count was 1 (limit 2). There were no fallback modes.

Source: `pc_mean_field_study.json`, `/hypotheses/H1`.

**H2, iteration benefit — Turing only.** At h·ρ(J̄) ≥ 1, every group median must be at most 0.6 and mean field must use no more iterations in at least nine of every ten matched pairs. The DCT row is reported separately and is not a second system in the decision. Visited counts provide the A2.1 scope for the forced-step comparisons.

Source: `pc_mean_field_study.json`, `/hypotheses/H2`.

| System | Supported | Median groups ≤ 0.6 | MF no more than FFT | Visited | Visited h·ρ ≥ 1 |
| --- | --- | --- | --- | --- | --- |
| Gray–Scott | No | 4/6 | 579/720 | 80 | 0 |
| Brusselator Hopf | No | 0/6 | 325/720 | 80 | 0 |
| Schnakenberg | No | 6/8 | 894/894 | 80 | 58 |
| Brusselator Turing | Yes | 8/8 | 762/762 | 80 | 14 |
| Brusselator Turing (DCT) | Yes | 4/4 | 387/387 | 40 | 9 |

Source: `pc_mean_field_study.json`, `/hypotheses/H2/by_system`.

| System | N | Forced h·ρ or visited | Least-favourable median MF/FFT | n |
| --- | ---: | --- | ---: | ---: |
| Gray–Scott | 64 | 1.0 | 0.611 | 120 |
| Gray–Scott | 64 | 3.0 | 0.436 | 120 |
| Gray–Scott | 64 | 10.0 | 0.250 | 120 |
| Gray–Scott | 128 | 1.0 | 0.750 | 120 |
| Gray–Scott | 128 | 3.0 | 0.553 | 120 |
| Gray–Scott | 128 | 10.0 | 0.290 | 120 |
| Brusselator Hopf | 64 | 1.0 | 1.000 | 120 |
| Brusselator Hopf | 64 | 3.0 | ∞ | 120 |
| Brusselator Hopf | 64 | 10.0 | ∞ | 120 |
| Brusselator Hopf | 128 | 1.0 | 1.018 | 120 |
| Brusselator Hopf | 128 | 3.0 | ∞ | 120 |
| Brusselator Hopf | 128 | 10.0 | ∞ | 120 |
| Schnakenberg | 64 | 1.0 | 0.6875 | 120 |
| Schnakenberg | 64 | 3.0 | 0.591 | 120 |
| Schnakenberg | 64 | 10.0 | 0.538 | 120 |
| Schnakenberg | 64 | visited | 0.537 | 87 |
| Schnakenberg | 128 | 1.0 | 0.6875 | 120 |
| Schnakenberg | 128 | 3.0 | 0.583 | 120 |
| Schnakenberg | 128 | 10.0 | 0.544 | 120 |
| Schnakenberg | 128 | visited | 0.540 | 87 |
| Brusselator Turing | 64 | 1.0 | 0.595 | 120 |
| Brusselator Turing | 64 | 3.0 | 0.422 | 120 |
| Brusselator Turing | 64 | 10.0 | 0.367 | 120 |
| Brusselator Turing | 64 | visited | 0.545 | 27 |
| Brusselator Turing | 128 | 1.0 | 0.579 | 120 |
| Brusselator Turing | 128 | 3.0 | 0.415 | 120 |
| Brusselator Turing | 128 | 10.0 | 0.376 | 120 |
| Brusselator Turing | 128 | visited | 0.308 | 15 |
| Brusselator Turing (DCT) | 64 | 1.0 | 0.591 | 120 |
| Brusselator Turing (DCT) | 64 | 3.0 | 0.404 | 120 |
| Brusselator Turing (DCT) | 64 | 10.0 | 0.333 | 120 |
| Brusselator Turing (DCT) | 64 | visited | 0.550 | 27 |

Source: `pc_mean_field_study.json`, `/hypotheses/H2/by_cell`.

**H3, mesh — not supported.** 14 of 20 periodic comparisons meet the rule. The grid pair is N = 64 to 128 throughout, including Schnakenberg. Counts in parentheses are censored and defective records entering the median. An indicated lower bound does not support H3.

Source: `pc_mean_field_study.json`, `/hypotheses/H3`.

| Periodic system | h·ρ | N = 64 median (c,d) | N = 128 median (c,d) | Relative change | Within 0.25 |
| --- | --- | --- | --- | --- | --- |
| Gray–Scott | 0.1 | 6 (0, 0) | 6 (0, 0) | 0 | Yes |
| Gray–Scott | 0.3 | 9 (0, 0) | 8 (0, 0) | -0.111111 | Yes |
| Gray–Scott | 1.0 | 12.5 (15, 0) | 14 (12, 0) | 0.12 | Yes |
| Gray–Scott | 3.0 | 19 (36, 0) | 25.5 (12, 0) | 0.342105 | No |
| Gray–Scott | 10.0 | 25 (42, 0) | 83.5 (24, 0) | 2.34 | No |
| Brusselator Hopf | 0.1 | 11 (0, 0) | 8 (0, 0) | -0.272727 | No |
| Brusselator Hopf | 0.3 | 25.5 (0, 0) | 16 (0, 0) | -0.372549 | No |
| Brusselator Hopf | 1.0 | 223.5 (12, 0) | 199 (39, 0) | -0.10962 | Yes |
| Brusselator Hopf | 3.0 | ≥400 (72, 0) | ≥400 (61, 0) | — | No |
| Brusselator Hopf | 10.0 | ≥400 (72, 0) | ≥400 (69, 0) | — | No |
| Schnakenberg | 0.1 | 6 (0, 0) | 6 (0, 0) | 0 | Yes |
| Schnakenberg | 0.3 | 8 (0, 0) | 8 (0, 0) | 0 | Yes |
| Schnakenberg | 1.0 | 10 (0, 0) | 10 (0, 0) | 0 | Yes |
| Schnakenberg | 3.0 | 14 (0, 0) | 14 (0, 0) | 0 | Yes |
| Schnakenberg | 10.0 | 24 (0, 0) | 24 (0, 0) | 0 | Yes |
| Brusselator Turing | 0.1 | 6 (0, 0) | 6 (0, 0) | 0 | Yes |
| Brusselator Turing | 0.3 | 8 (0, 0) | 7 (0, 0) | -0.125 | Yes |
| Brusselator Turing | 1.0 | 11 (0, 0) | 10 (0, 0) | -0.0909091 | Yes |
| Brusselator Turing | 3.0 | 17 (0, 0) | 16 (0, 0) | -0.0588235 | Yes |
| Brusselator Turing | 10.0 | 33 (0, 0) | 32 (0, 0) | -0.030303 | Yes |

Source: `pc_mean_field_study.json`, `/hypotheses/H3/comparisons`.

**H4, splitting negative control — not supported.** At h·ρ(J̄) ≥ 3 the two splitting medians exceed FFT for four of the five system/basis groups. Both comparisons fail the registered rule for Hopf because its FFT median is censored.

Source: `pc_mean_field_study.json`, `/hypotheses/H4`.

| System | FFT median (c,d) | Pointwise after FFT median (c,d) | FFT after pointwise median (c,d) | Orders greater than FFT (of 2) |
| --- | --- | --- | --- | --- |
| Gray–Scott | 141 (136, 0) | 172.5 (219, 0) | 168.5 (219, 0) | 2 |
| Brusselator Hopf | ≥400 (348, 0) | ≥400 (390, 0) | ≥400 (389, 0) | 0 |
| Schnakenberg | 43 (0, 0) | 209 (114, 0) | 179 (82, 0) | 2 |
| Brusselator Turing | 63.5 (0, 0) | 104 (76, 0) | 92 (75, 0) | 2 |
| Brusselator Turing (DCT) | 76 (0, 0) | 101 (39, 0) | 93 (39, 0) | 2 |

Source: `pc_mean_field_study.json`, `/hypotheses/H4/by_system`.

**H5, visited-step relevance — descriptive.** The h·ρ(J̄) distributions below pool the two integrators and the available grids within each basis and tolerance. Schnakenberg crosses 1 at both tolerances. Turing crosses 1 only at rtol 1e-4. These values are conditional on the trajectory settings, in particular the dt_max cap described in A2.

Source: `pc_mean_field_study.json`, `/hypotheses/H5/by_trajectory`.

| System | rtol | States | Min | Median | Max | ≥1 | ≥3 | ≥10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gray–Scott | 0.0001 | 40 | 0.00048571 | 0.299967 | 0.457088 | 0 | 0 | 0 |
| Gray–Scott | 1e-06 | 40 | 0.000198282 | 0.0181911 | 0.299967 | 0 | 0 | 0 |
| Brusselator Hopf | 0.0001 | 40 | 0.00094435 | 0.00839668 | 0.0460009 | 0 | 0 | 0 |
| Brusselator Hopf | 1e-06 | 40 | 0.000249688 | 0.00082752 | 0.00425388 | 0 | 0 | 0 |
| Schnakenberg | 0.0001 | 40 | 3.01659e-05 | 20.831 | 64.3883 | 36 | 36 | 33 |
| Schnakenberg | 1e-06 | 40 | 2.21715e-06 | 9.04198 | 63.3893 | 22 | 21 | 20 |
| Brusselator Turing | 0.0001 | 40 | 0.000530841 | 0.35408 | 1.17545 | 14 | 0 | 0 |
| Brusselator Turing | 1e-06 | 40 | 3.48506e-05 | 0.0254457 | 0.342697 | 0 | 0 | 0 |
| Brusselator Turing (DCT) | 0.0001 | 20 | 0.00265735 | 0.620061 | 1.17858 | 9 | 0 | 0 |
| Brusselator Turing (DCT) | 1e-06 | 20 | 0.000191275 | 0.0241693 | 0.420068 | 0 | 0 | 0 |

Source: `pc_mean_field_study.json`, `/hypotheses/H5/by_trajectory`.

**H6, apply cost and estimated time to solution — supported in both sessions.** On the laptop CPU (AMD Ryzen 7 5800H), arms were randomly interleaved after warmup. The 118 rows of `apply_costs.csv` give medians and IQRs over 50 calls, and `h6_order.csv` gives all 1,000 seeded rounds. The time-to-solution clause is not vacuous. It applies to the H2-supported Turing comparisons, including the DCT case.

Source: `pc_mean_field_study.json`, `/apply_cost_sessions`.

The session start times were 31 min 22.49 s apart.

Source: `pc_mean_field_study.json`, `/apply_cost_sessions`.

| Session | Seed | Median apply MF/FFT | Apply ≤1.5 | Estimated-time MF/FFT | Cells ≤1 | Time clause |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 42 | 1.15395 | Yes | 0.348668–0.661733 | 12/12 | Yes |
| 2 | 43 | 1.153 | Yes | 0.347624–0.656155 | 12/12 | Yes |

Source: `pc_mean_field_study.json`, `/hypotheses/H6/sessions`.

**H7, field of values — descriptive.** The 40 frozen probes give 20 paired FFT/mean-field comparisons. The median paired MF/FFT iteration ratio is at most 0.5 in 12 of these comparisons. The separation is sampled, not a certificate. `fov.csv` also retains disk centres, radii, support residuals and boundary points.

Source: `pc_mean_field_study.json`, `/hypotheses/H7`.

| Frozen state / step | At least halved | FFT separation | MF separation | Both flags on both arms |
| --- | --- | --- | --- | --- |
| gray_scott_64_periodic_bdf2_1e-06_3377/1.0 | No | 0 | 0 | Yes |
| gray_scott_64_periodic_bdf2_1e-06_3377/3.0 | No | 0 | 0 | Yes |
| gray_scott_64_periodic_cn_steady/1.0 | Yes | 1.11484 | 1 | Yes |
| gray_scott_64_periodic_cn_steady/3.0 | Yes | 1.20425 | 1 | Yes |
| hopf_64_periodic_bdf2_0.0001_7294/1.0 | No | 0 | 0 | Yes |
| hopf_64_periodic_bdf2_0.0001_7294/3.0 | No | 0 | 0 | Yes |
| hopf_64_periodic_cn_steady/1.0 | Yes | 0 | 1 | Yes |
| hopf_64_periodic_cn_steady/3.0 | Yes | 0 | 1 | Yes |
| schnakenberg_64_periodic_bdf2_0.0001_5895/1.0 | No | 0 | 0.408595 | Yes |
| schnakenberg_64_periodic_bdf2_0.0001_5895/3.0 | No | 0 | 0.16658 | Yes |
| schnakenberg_64_periodic_cn_steady/1.0 | Yes | 0.440697 | 1 | Yes |
| schnakenberg_64_periodic_cn_steady/3.0 | Yes | 0 | 1 | Yes |
| turing_64_dct_bdf2_0.0001_368/1.0 | No | 0 | 0.242036 | Yes |
| turing_64_dct_bdf2_0.0001_368/3.0 | Yes | 0 | 0 | Yes |
| turing_64_dct_cn_steady/1.0 | Yes | 0.524746 | 1 | Yes |
| turing_64_dct_cn_steady/3.0 | Yes | 0 | 1 | No |
| turing_64_periodic_bdf2_1e-06_2857/1.0 | No | 0 | 0.255123 | Yes |
| turing_64_periodic_bdf2_1e-06_2857/3.0 | Yes | 0 | 0 | Yes |
| turing_64_periodic_cn_steady/1.0 | Yes | 0.524853 | 1 | Yes |
| turing_64_periodic_cn_steady/3.0 | Yes | 0 | 1 | Yes |

Source: `pc_mean_field_study.json`, `/hypotheses/H7`.

**H8a, consistency.** The periodic mean-field check recorded 2,253 passes, 0 violations, 0 unassessable, 0 defective and 3,777 ineligible solves.

Source: `pc_mean_field_study.json`, `/hypotheses/H8a/counts`.

Counting zero right-hand sides first, those passes comprise 50 zero right-hand sides (0 iterations), 60 other homogeneous solves with δ̂ = 0, and 2,143 remaining solves.

(Descriptive, not registered) For the 2,143 remaining solves, iterations divided by k* = ⌈ln(1e-8)/ln δ̂⌉ had median 0.444 and maximum 1.000.

Source: `pc_mean_field_study.json`, `/hypotheses/H8a/by_solve`. Derived using `pc_mf_solves.csv.gz` and the state keys in `enumeration.json`.

**H8b, saturation — not assessable.** All eight periodic system/grid groups had 0 of 40 visited states satisfying both mean-field stability and r∞ < 1. No group met the minimum of five qualifying states.

Source: `pc_mean_field_study.json`, `/hypotheses/H8b/eligible_states`.

259 of 320 periodic visited states were mean-field-stable, but 0 of 320 had r∞ < 1. The minimum r∞ was 5.15 and the median was 44.3.

Source: `enumeration.json`, `/steps`. The stability flags and r∞ values are from `pc_mf_solves.csv.gz` at each visited step.

**Registered decision.** H1 and H6 pass, H3 fails, and only one of the four periodic systems supports H2 (Turing). The design-note gate is not met. Any follow-on integrator study under this protocol is restricted to Turing.

Source: `pc_mean_field_study.json`, `/hypotheses/decision`.

## Anomalies and deviations

There were 60 records with σ_min below 1e-4, all at Gray–Scott N = 128 and h·ρ(J̄) = 3. The smallest value was 8.62935e-06. There were no defective solves, fallback modes or H8a violations.

Source: `pc_mean_field_study.json`, `/anomalies`.

The PC-M1.3 laptop test scope exited 137 at an observed peak of about 426 MiB. No OOM event was found and the cause remains unexplained. Fork CI served as the test gate. This was not a measurement failure.

Source: `publication_manifest.json`, `/deviations/local_test_exit`.

The committed A2 text adds three Markdown escapes relative to the supplied text (`r\_∞` on line 20 and `δ̂\_MF` and `r\_∞` on line 38). They do not alter the rendered text or a rule.

Source: `publication_manifest.json`, `/deviations/A2_markdown_escapes`.

The original CSV writer consumed generators while collecting columns. The fix materialises them once, without changing analysis. The old analysis-file SHA-256 is `3ff3e8b2366a469f9d829896aede44a7c25e3bb5e171998156969c2d3d5538ae` and the corrected SHA-256 is `1d65f00b75cd3689f70895b5a97a771a0745339dd407d7d6069ff5b20928d8ea`. Both replayed JSONs were byte-identical to their archived counterparts before those two provenance fields were added. The review solve table also includes the raw step key, homogeneous Frobenius defect and fallback counts for independent replay.

Source: `pc_mean_field_study.json`, `/provenance/analysis_script_sha256`.

Source: `publication_manifest.json`, `/replay_identity`.

The attempted PNG export reached the memory cap and was stopped without an OOM. The review copy instead uses SVGZ, which expands byte for byte to the original SVG. The original vector is also retained in the raw archive. No new solve or timing was used.

Source: `publication_manifest.json`, `/deviations/covariate_figure`.

## Reproduction

The review tables require no Actions download to inspect. Join `pc_mf_solves.csv.gz` on `step_id` to `enumeration.json` /steps, and from there to /states. The FoV table joins by the same step key (the part of its ID before `/probe/`). The laptop sessions are embedded in the study JSON. Check `SHA256SUMS` in this directory and compare the inflated solve stream with the hash in the publication manifest.

Source: `publication_manifest.json`, `/uncompressed_solves`.

Source: `pc_mean_field_study.json`, `/apply_cost_sessions`.

For an exact replay of the archived inputs, use the registered Python 3.12.3, JAX/jaxlib 0.11.2, NumPy 2.5.4 and SciPy 1.18.1 environment. Use the raw archive from the [draft release](https://github.com/GVourvachakis/moljax/releases/tag/untagged-5bf4b117e3da4257758a) if you have access. Set `WORK` to a new scratch directory and `ARCHIVE` to the verified asset. The following commands do not call the measurement or timing entry points.

Source: `publication_manifest.json`, `/archive`.

The replay verifies every registration blob and allows only the byte-checked one-line writer change. It passes the original blob identities to the checkpoint loaders without modifying the plan or relaxing their checks for any other file.

Source: `publication_manifest.json`, `/replay_identity`.

```bash
mkdir -p "$WORK/raw" "$WORK/matplotlib"
tar -xJf "$ARCHIVE" -C "$WORK/raw"
(
    cd benchmarks/results/pc_mf
    sha256sum -c SHA256SUMS
    gzip -dc pc_mf_solves.csv.gz | sha256sum
)
export PYTHONPATH=. TMPDIR="$WORK" MPLCONFIGDIR="$WORK/matplotlib"
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=true MPLBACKEND=Agg
python -B - "$WORK/raw/runner" "$WORK" "$WORK/raw/laptop/h6" <<'PYTHON'
"""Reproduce the registered outputs with the verified one-line CSV fix."""
import subprocess
import sys
from pathlib import Path

from benchmarks import pc_mean_field_reporting as reporting
from benchmarks import pc_mean_field_runner as runner

history, work, h6_root = map(Path, sys.argv[1:4])
runs = [47429103216]
plan_root = history / str(runs[0]) / "pc-plan"
runner.verify_sums(plan_root)
registered = runner.load(plan_root / "enumeration.json")["code_blobs"]
current = runner.code_blobs()
file = "benchmarks/pc_mean_field_analysis.py"
assert current == registered | {file: current[file]}
old = subprocess.check_output(["git", "cat-file", "blob", registered[file]])
before = b"def write_rows(path, rows):\n"
assert old.count(before) == 1
assert Path(file).read_bytes() == old.replace(before, before + b"    rows = list(rows)\n", 1)
runner.code_blobs = lambda: registered

for mode in ("hosted", "finalized"):
    assert not (work / mode).exists()
    h6 = [h6_root / f"h6-session-{session}.json" for session in (1, 2)] if mode == "finalized" else None
    reporting.summarize(history, runs, work / mode, h6)
PYTHON
cmp "$WORK/raw/runner/47469577508/pc-summary/pc_mean_field_study.json" \
    "$WORK/hosted/pc_mean_field_study.json"
cmp "$WORK/raw/laptop/finalized/pc_mean_field_study.json" \
    "$WORK/finalized/pc_mean_field_study.json"
```

The `cmp` commands compare the replays before the publication-only hash fields are added. The manifest lists the archive SHA-256 and each member SHA-256. It also names the original state artifacts separately, since replay of measurements does not regenerate trajectories.

Source: `publication_manifest.json`, `/replay_identity`.

Source: `publication_manifest.json`, `/state_assets`.

## Interpretation (not registered)

The mean-field blocks are exact to rounding at the homogeneous states tested under H1.

Source: `pc_mean_field_study.json`, `/hypotheses/H1`.

The small-σ records coincide with the Gray–Scott N = 128, h·ρ(J̄) = 3 H3 failure group.

Source: `pc_mean_field_study.json`, `/anomalies/small_sigma`.

Source: `pc_mean_field_study.json`, `/hypotheses/H3/comparisons/gray_scott~13.0~164-128`.

Hopf's H2 groups and the Hopf H3 comparisons at h·ρ ≥ 1 begin at about 22 times its largest visited h·ρ (0.046), and H4 starts at 3. H3 also compares the lower forced levels 0.1 and 0.3, which are still above the visited maximum.

Source: `pc_mean_field_study.json`, `/hypotheses/H2/by_cell`.
Source: `pc_mean_field_study.json`, `/hypotheses/H3/comparisons`.
Source: `pc_mean_field_study.json`, `/hypotheses/H4/by_system/hopf`.
Source: `pc_mean_field_study.json`, `/hypotheses/H5/by_trajectory`.

Schnakenberg's visited-step groups meet the 0.6 threshold (0.537 and 0.540). It fails H2 only at forced h·ρ = 1 (0.6875 on both grids).

Source: `pc_mean_field_study.json`, `/hypotheses/H2/by_cell`.

All 4 small-σ states are mean-field-unstable. They are the first saved state of each Gray–Scott N = 128 trajectory.

Source: `pc_mean_field_study.json`, `/anomalies/small_sigma`. State offsets are in `enumeration.json` and stability flags are in `pc_mf_solves.csv.gz`.
