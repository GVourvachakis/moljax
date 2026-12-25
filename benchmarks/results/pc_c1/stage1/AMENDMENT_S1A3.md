# PC-C1 Stage 1: Amendment S1-A3

**Status.** Amends S1-A1 revision 4 and S1-A2 revision 3. Both stay as registered; where they differ from this text, this text governs.

**When it was written.** After wave 1a's trajectories, ladders and 64² seed-42 point analysis were sealed and read (run 51792925635, study commit `f5f9cee`). Before any 1b run. No result of seed 43 or 44, of 128², or of a control has been seen for any Stage 1 arm other than B. §2 rests on the pre-check, which reads Stage 0's B runs only.

It changes no arm, no estimate, no controller, no threshold and no pilot verdict.

## 1. Recovering wave 1a's analysis

**The defect.** In `precheck()` (`benchmarks/pc_c1_stage1_points.py`), the name `levels` holds the JSON metadata that the function returns. Inside the loop over reference jobs it is reassigned to the ladder's NumPy states. The function then returns the states, and the JSON write fails. The pre-check computed its rows, and lost them. Combine then held the wave, because a sealed output was missing.

**What it could affect.** Only the pre-check's own output. The pre-check decides nothing (S1-A1 §1.3). The sealed point analysis does not read it.

**The repair.**
- The loop's states get their own name. The inner loop's states, taken at a snapshot time, get another. Nothing else in the function changes.
- A test runs `precheck()` on small synthetic inputs, and writes and reads its result through the wave's own JSON writer.
- A second test does the same for every analysis task that a wave can run: point, pre-check, controls and combine, for 1a and for 1b.

**The recovery run.**
- **Inputs:** the sealed artifacts of run 51792925635, checked against their GitHub digests and their own `SHA256SUMS`, and the Stage 0 artifacts, checked against the committed manifest.
- **Run:** the pre-check and combine, at the repair commit, with `f5f9cee` as the trajectories' study commit. No trajectory, ladder or point job is rerun. The failed pre-check and combine artifacts are kept, and are not used.
- **Checks:** the verdicts, points and run errors in the assembled files equal those of the sealed `points-64-42` artifact exactly. If not, STOP.
- **Publication:** the files that the workflow's publish step names, committed on `experiment/pc-c1-online-controller` with a `RECOVERY.md`. It gives the run, both commits, the artifact digests, and this section.
- S1-A1 §9 allows one rerun of an analysis job on the same code. This recovery replaces it for wave 1a.

**One more workflow defect.** Wave 1a asked for a 64² seed-44 trajectory matrix that its plan leaves empty, so that group is reported as failed. An empty group is skipped from now on, and its point job with it.

## 2. A finer reference for seed 43

**The finding.** The pre-check applies S1-A1 §2.1 to Stage 0's B snapshots. All pass at (64², 42), (64², 44) and (128², 42). At (64², 43), rtol 1e-6, none of CN's eight points passes, and four of BDF2's eight pass. Those B runs are at K0; Stage 0 has none at K1 for this seed. The cause is the reference: there, the last ladder increment is about as large as B's error, or larger.

**Why it matters.** In those cells no arm could reach PASS-R or PASS-M. S1-A2 §6.5 would then report "does not hold up" for E, because of the reference and not because of E.

**The change, for (64², 43) only.**
- The ladder gains two levels, L9 = 9.765625e-7 and L10 = 4.8828125e-7, uniform on [0, 2], with the same saved times.
- The tests of S1-A1 §2.1 use the three finest increments: e₇ > e₈ > e₉, e₈ ≥ 2e₉, and e₉ ≤ E_B/10. L10 replaces L8 as the target of every error at this seed.
- L4 to L8 are still computed and reported. L8g stays as it is.
- The projected cost is 34 minutes at the pilot's L8 rate, plus the longer marches.
- If a cell still has no reference-valid point, its verdict follows S1-A1 §2.3 unchanged. §3 says how E's summary reads it.

**An exploratory check on another machine,** on B's snapshots only, at t\* ≤ 1:
- L10's last increment is at most 2.58e-9 in u and 1.27e-9 in v, and each increment e₈ is at least 16 times e₉.
- All twelve points checked (CN and BDF2 at rtol 1e-6, t\* = 0.25, 0.5 and 1, both fields) are then reference-valid. The smallest of B's errors there is 7.08e-8.
- t\* = 2 was not run.

## 3. Two clarifications of S1-A2 §6.5
- **A cell whose reference is not valid.** If a retained 64² cell has E as a Saving and its accuracy verdict is PASS-B′, NOT ASSESSED or INCONCLUSIVE only because points are not reference-valid, that cell counts as missing evidence and not as a failure. E's outcome is then at best "not assessed".
- **K0 is already decided.** The pilot has two FAIL verdicts for E at K0: CN and BDF2 at rtol 1e-4, both at t\* = 2. By condition 1, E at K0 does not hold up. 1b cannot change that. Its K0 runs still serve the other arms and the spreads.

## 4. One descriptive table (added)
The K0 failures compare E with B at the same setting. B's steps there are cut by solver failures, so its error at t\* = 2 is smaller than its tolerance needs. For every (N, seed, method, rtol) with both settings, the report gives, per target and field, the errors of B and E at K0 and K1 side by side, with their accepted steps. It decides nothing.

At (64², 42), rtol 1e-4, t\* = 2, field u, the sealed values are:

| Method | B, K0 | E, K0 | B, K1 | E, K1 |
| --- | ---: | ---: | ---: | ---: |
| CN | 2.654e-6 | 6.804e-6 | 1.180e-5 | 9.667e-6 |
| BDF2 | 1.027e-5 | 1.948e-5 | 4.549e-5 | 3.698e-5 |

## 5. 1b
- It runs as registered in S1-A1 §9 and S1-A2 §3, with §§1–4 above, at the commit that holds the recovered pilot and this amendment's code.
- The measured projection from the sealed pilot is 104.66 runner-hours against v0.4's ceiling of 250, and 33.82 against S1-A2's allowance of 100. Nothing is trimmed. §2 adds about 0.6. The plan is regenerated and frozen before launch.
- The control jobs are priced by proxy, so their share is an upper estimate.
- **Two study commits.** 1b's code commit cannot be `f5f9cee`, because §§1–3 change analysis and reference code. The current loader requires the pilot's study commit to equal 1b's, and would stop the wave after its runs. From now on:
  - the launch record names both commits, and the loader compares the pilot with `f5f9cee` and the 1b jobs with 1b's own commit;
  - the launch check requires `moljax/` and the modules that build a trajectory's program, controller or record to be byte-identical at the two commits. A loaded file that has to change, such as the planner, is listed with its diff;
  - G-E compares the program hashes across both waves, as registered. That equality is the binding test.
- **A dry run before launch.** Combine for 1b runs once, end to end, on the recovered pilot and on synthetic sealed 1b artifacts, through the last file that publish copies. The synthetic values are marked as such and are not committed as results.
