# PC-M12, amendment A1: the timing part again, with one compiled program per arm

**Status.** To be registered before the second run. The first run is complete and published.

## 1. Reason
In the first run, the warm-up passed the end time as a float (0.02) and the timed calls passed an integer (100). JAX compiles one program for each argument type, so the first timed call of every arm compiled again. A check with a compile counter shows it: after a warm-up with 0.02, a call with 0.05 compiles nothing, the first call with 1 compiles once, and later calls compile nothing.

Without the first timed call, each cell has one repeat fewer than §4 requires. V3 and V4 could therefore not be assessed. The counts, V1 and V2 are not affected.

## 2. What is run again
**Only the times.** The 28 cells, the arms, the repeats and their order, the limits and the outcomes of the protocol stay as they are. The counted runs of the first run stay the evidence for V1 and V2.

**Changes in the execution:**
1. The end time is a Python float in the warm-up and in every timed call.
2. A compile counter runs in every job. It listens to the backend-compile events of `jax.monitoring`. The number of events during each timed call is recorded.
3. A test of the study's code calls the timing function on a small grid and requires zero compile events in the timed calls. It also requires that an integer end time is refused.

**Gates.** A cell is assessed only if
- no compile event occurs in any of its timed calls, and
- all timed calls of an arm reach T with the same attempts and accepted steps, and these numbers differ from the counts of the first run by at most 1%. (The processor can differ from the first run, and rounding can then change a few steps.)

A cell that misses a gate counts against its condition, as in §5.

## 3. Decision
V3 and V4 as registered, from the times of this run alone. The times of the first run are not pooled with them. Both sets are published.

## 4. What has been seen
All results of the first run. Without its first timed call, V3 holds in 22 of 22 cells, with largest ratios 0.408 (plain) and 0.598 (staged) against 0.70, and V4 holds in 6 of 6, with a largest time ratio of 0.951 against 1.05. With the first timed call included, V3 also holds in 22 of 22 cells, and V4 holds in 2 of 6, because of the compilation.

## 5. One more cell, without a verdict
The rescaled Brusselator with seed 47, CN, rtol 1e-4, with all five arms, counted and timed like Part B.

**Why.** On the registered cells, a budget of 150 gives the mean-field preconditioner 0.94 to 1.12 times the JVPs of a budget of 50. In an exploratory run on seed 47 it gave 0.75 times. PC-M11 has 57,522 JVPs there at a budget of 50, and some solves need more than 50 iterations. A text that recommends a budget for this preconditioner should know both cases.

## 6. Price
One warm pass over all cells and arms took 1.51 hours in the first run. Expected: 4 to 5 runner-hours on the free hosted runners. The ceiling is 7. There is no trim: above the ceiling, HOLD.
