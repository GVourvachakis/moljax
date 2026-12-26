# PC-M5: Amendment A2, rounding realizations and a verdict for X1

**Status.** Amends `PC_M5_PROTOCOL.md` and Amendment A1 (SHA-256 `069fd3aa88157aee0712f78913859f91f504c20373d1ec76b18ad298305bc7aa`). Both stay as registered. A1's plan, its running study and its own verdicts do not change.

**When it was written.** After A1's run started (run 51866941027), and before any of its cells was opened.

## 1. What has been seen since A1
All runs below use A1's committed code on another machine, on the already-seen cell (64², seed 42, T = 100). Realization r lowers the first step of 0.01 by r units in the last place. Seed 42 is not confirmatory.

| Cell | Arm | Restart | r | Solver failures | JVPs |
| --- | --- | ---: | --- | --- | --- |
| CN 1e-4 | M0 | 20 | 0–4 | 18, 1, 1, 1, 379 | 78,090; 70,458 three times; 492,092 |
| CN 1e-4 | X0 | 20 | 0–6 | 1 five times, then 0 twice | 33,794 five times; 30,083 twice |
| CN 1e-6 | X0 | 20 | 0–2 | 972, 1,014, 1,014 | 525,545; 509,883 twice |
| BDF2 1e-4 | X0 | 20 | 0–4 | 0 | 16,172 |
| BDF2 1e-6 | X0 | 20 | 0–2 | 0 | 51,514 to 51,664 |
| CN 1e-4 | M1 | 50 | 0–4 | 0 | 42,221 to 42,772 |
| CN 1e-4 | X1 | 50 | 0–4 | 0 | 21,046 |
| CN 1e-6 | X1 | 50 | 0–2 | 0 | 49,128 to 53,670 |

- **M0 at CN 1e-4 depends on rounding.** One run in five has 379 failures of 1,354 attempts. The rehearsal in A1 §1 has 326; it used the earlier form of the inverse, which agrees with the present one to rounding. In the run with 379, every failed attempt includes a failed auxiliary backward-Euler solve, which E does not have.
- **X0 at CN 1e-6 fails often, in every realization.** In realization 0 that is 972 of 7,819 attempts, all after t = 5, and half of all attempts from there on. Verdict 1 allows 1%. If seeds 43 and 44 behave the same, X0's registered decision will be negative.
- **At restart 50 neither problem appears** in these cells.

## 2. Added runs
- **Realizations 1 to 4,** by S1-A1's rule, continued past 2. Realization 0 is A1's run.
- **Cells and arms:**
  - the eight 64² confirmatory cells, `newton_tol` 1e-8: M0, M1, X0 and X1;
  - the two 128² seed-43 cells, `newton_tol` 1e-7: M1, X0 and X1.
- That is 152 runs. They use A1's instrumented programs without change. Each program's hash must equal A1's for the same arm and cell.
- F1 is not repeated. Its realization 0 is the baseline. The controls are not repeated.

## 3. Verdicts over the five realizations
For M1, X0 and X1, each separately:
1. **Failures.** Verdict 1 holds only if it holds in every realization of every cell.
2. **Work.** The arm's largest JVP count over the realizations is at most half of F1's.
3. **Accuracy.** A1 §4 applies to each realization against F1's realization 0, and every realization must pass.
4. **Controls.** As in A1. X1 uses X0's control runs, as M1 uses M0's.

- A realization that does not reach T = 100 fails its cell.
- **X1's decision (new).** It was descriptive in A1. It gets a verdict because of X0's result in §1, before any confirmatory cell has been opened. If 1–4 hold for X1, the design note proposes E and the mean-field option together at restart 50. If X0's also hold, the note proposes the default restart instead.
- **The design note uses these verdicts** for 1–3, in the place of A1's, and reports every negative one. A1's own verdicts are published as they are.
- **M0 is descriptive.** Per cell and realization, report the failures, the JVPs, which solve failed, and the time of the first failure.

## 4. Scope
- A1's plan dropped the 128² cells at rtol 1e-6 under the registered trim. PC-M5 therefore says nothing about 128² at that tolerance, and the design note must say so.
- 128² seed 43 has no reference, so it has no accuracy verdict, as registered.

## 5. Price
Rates and counts as in A1's plan, per run, which gives about 1.6 runner-hours. The ceiling is 4, so that A1 and A2 together stay below the protocol's 12. If the plan exceeds it, HOLD.
