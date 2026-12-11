# Reproduce the τ-blend benchmarks

The README and facts sheets can be rendered from the committed JSON without
repeating any measurement. Run the commands from the repository root in an
environment with JAX CPU or GPU as appropriate, JAX x64, NumPy, SciPy and the
development extras. Use a disposable checkout or pass `--output` to a scratch
path for new measurements. Do not mix results across different BLAS thread
counts without recording both counts.

## Mask and certificate study

| Order | Command | Purpose and rough cost |
| --- | --- | --- |
| 1 | `python benchmarks/tau_blend_mask_analysis.py` | Generate the PME states, masks and measured counts. Cost depends on the state and grid, especially at N = 1024. |
| 2 | `python benchmarks/tau_blend_cfl_fidelity.py` | Check the backward-Euler runs with the selected masks and tolerances. This includes trajectories, not just single solves. |
| 3 | `python benchmarks/tau_blend_lemma_checks.py` | Check the discrete identities and inequalities on both residual conventions. The archived job took about 2 minutes. |
| 4 | `python benchmarks/tau_blend_active_block.py --resume` | Compute the active and regularized certificates. Use the script's output and case switches for new runs. The per-case estimate is capped at 4 hours. Resume is a no-op on a complete archive. |
| 5 | `python benchmarks/tau_blend_reference_count.py` | Vary the number of references and assess the qualifying active blocks. The archive took about 5 minutes. |
| 6 | `python benchmarks/tau_blend_cn_replay.py` | Do the bounded CN fidelity check. The archived invocation took about 2 seconds. |
| 7 | `python benchmarks/tau_blend_reproducibility.py` | Compare the delivery and reproduction records. The archived job took about 2 minutes. |

Sources: `tau_blend_active_block.json`, `/configuration/case_cap_seconds`;
`tau_blend_{lemma_checks,reference_count,cn_replay,reproducibility}.json`,
`/provenance/wall_seconds`. Exact archive settings are given in the README
and each script's `--help`. A full certificate replay may need substantially
more memory than the initial mask study.

## Single-reference baseline study

The order reflects data dependencies. Stateless phases at the same order are
independent. Times are approximate and refer to the recorded full phase unless
the row says otherwise.

| Order | Command | Purpose and rough cost |
| --- | --- | --- |
| 1 | `python benchmarks/pme_dst_tau_blend_poc.py` | Smoke comparison of coefficients, transforms and counted GMRES, about 2 minutes. |
| 2 | `python benchmarks/pme_dst_tau_blend_validation.py --resume` | Earlier validation sweep, about 31 minutes. |
| 2 | `python benchmarks/pme_dst_tau_blend_stage1_validation.py --resume` | Stage 1 matched work and measured solves, about 25 minutes. |
| 3 | `python benchmarks/pme_dst_tau_blend_spectral_analysis.py` | Materialise and describe the preconditioned spectrum, about 2 minutes. |
| 3 | `python benchmarks/pme_dst_tau_blend_inexact_newton.py` | Inexact-Newton step traces, about 5 minutes. |
| 4 | `python benchmarks/pme_dst_tau_blend_single_reference_baselines.py --resume` | Baselines at multiple tolerances and on evolved states, about 2 hours in the last archived invocation. |
| 4 | `python benchmarks/pme_dst_tau_blend_pseudospectral_criterion.py` | Dense pseudospectral assessment using spectral and Stage 1 inputs, about 4–7 minutes in the two archives. |
| 5 | `python benchmarks/pme_dst_tau_blend_pseudospectral_runtime_estimator.py` | Sparse path estimator using the archived timing and dense rows, about 1 minute in the legacy archive. |
| 5 | `python benchmarks/pme_dst_tau_blend_batching_audit.py` | Compare batch and sequential applies and solves. Select CPU/GPU and the archived inputs with the command's options; cost scales with warmups and repetitions, and the archive does not give a total. |

Sources: the corresponding `pme_dst_tau_blend_*.json` files,
`/runtime_seconds` or `/runtime_seconds_latest_invocation`. The two dense
archival timings come from `pme_dst_tau_blend_pseudospectral_criterion.json`
and `pme_dst_tau_blend_pseudospectral_criterion_current.json`.

## Render from committed files

| Order | Command | Cost |
| --- | --- | --- |
| 1 | `python -m benchmarks.make_tau_blend_mask_facts` | JSON reads and Markdown formatting, seconds. |
| 1 | `python -m benchmarks.make_tau_blend_baseline_facts` | JSON reads and Markdown formatting, seconds. |
| 2 | `python -m benchmarks.make_tau_blend_readme` | Merge the evidence into the README, seconds. |
| 3 | `python -m benchmarks.make_tau_blend_table_csvs` | Export every displayed table and its index. This keeps the displayed precision; source JSON has full precision. |
| 3 | `python -m benchmarks.make_tau_blend_figures` | Draw the existing figures without re-solving, seconds to tens of seconds. |

`benchmarks/tau_blend_benchmark_support.py` is an import-only provenance and
JSON helper. It has no separate command or compute stage.

The sampled `sigma_min_grid` values in `tau_blend_reference_count.json` are
kept as audit evidence with their real and imaginary axes. They preserve the
sampled surface used for the connectivity assessment, so it can be inspected
without repeating a dense SVD at every grid point. The current README uses
summary fields, not those surfaces. The separate figure generator reads the
surfaces in the dense single-reference criterion records.

To check the spectrum-relative domain option without resampling the archived
surfaces, run `python benchmarks/tau_blend_scale_dry_run.py --output PATH` with
a scratch output path. The committed inventory records the initial grid for
each archived assessment under both domain rules. At least one grid changes,
so `spectrum_relative_domain` remains off by default. This is a grid audit,
not a new certificate or an updated verdict.

Source: `tau_blend_scale_dry_run.json`, `/rows`.

## Optional origin-refinement budget

`assess_targeted_pseudospectral_connectivity` defaults to
`origin_propack_operator_budget=None`. This preserves PROPACK's existing
limits and the archived calling convention. For large operators, pass a
positive integer to cap the total forward and adjoint products, including
the final residual check. An exhausted call returns the reason code
`origin_refinement_budget_exhausted`.

The capped replay on the four archived PME operators covered eight
connectivity calls (exact spectrum and matrix-free Ritz spectrum). Each
used 255 forward and 257 adjoint products at the 512-product cap and
returned `unresolved` before producing an origin estimate. The separately
archived direct origin validations saved their uncapped product counts.

Source: `pme_dst_tau_blend_pseudospectral_runtime_estimator.json`,
`/records/0` through `/records/3`, and `tau_blend_origin_budget_audit.json`, `/pme/rows`.
