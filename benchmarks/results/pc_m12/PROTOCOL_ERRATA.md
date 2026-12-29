# PC-M12 protocol errata

## Amendment A1 §4

**Old.** “Without its first timed call, V3 holds in 22 of 22 cells, with largest ratios 0.408 (plain) and 0.598 (staged) against 0.70, and V4 holds in 6 of 6, with a largest time ratio of 0.951 against 1.05. With the first timed call included, V3 also holds in 22 of 22 cells, and V4 holds in 2 of 6, because of the compilation.”

**New.** With the first timed call excluded, 22 of 22 cells meet the V3 numerical inequalities and 6 of 6 meet the V4 inequalities on the remaining descriptive times. The largest ratios are 0.408 (plain) and 0.598 (staged) against 0.70, and 0.951 against 1.05. Including the first timed call, the raw workflow summary reports 22 of 22 for V3 and 2 of 6 for V4. The first run supplies no registered verdict for either timing condition.

**Reason.** The repeat requirement was missed. The existing values describe two treatments of the first run's timing records.

## Amendment A1 §5

**Old.** “PC-M11 has 57,522 JVPs there at a budget of 50, and some solves need more than 50 iterations.”

**New.** PC-M11 records 57,522 JVPs for staged mean-field at budget 50 on seed 47, CN, rtol 1e-4. Its plain mean-field arm at restart and budget 50 records 57,470 JVPs. Some solves need more than 50 iterations.

**Reason.** The first figure refers to the staged arm, and the plain arm is the direct comparison for the additional cell.

**Reference counts for the additional cell.** In §2's timing gate, compare the extra cell's timed attempts and acceptances with its own §5 counted run.

**Reason.** The extra cell has no counts from the first PC-M12 run.
