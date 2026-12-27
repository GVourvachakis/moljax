# PC-E3 protocol errata

## §7. Pricing population and projection

- Old: "If the price from two timed cells is above it, the third repeat of Hopf is dropped, then the second."
- New: "Price both arms for CN at seed 45 and rtol 1e-4 on Schnakenberg, and for CN at rtol 1e-6 on Hopf. Scale the counted, warm-up and timed costs by the published JVP counts within each arm and problem class (Schnakenberg or control). Allow at least 10 seconds per run for counting and warm-up, 120 seconds per measurement job and 240 seconds for workflow overhead, and include the measured cost of the pricing runs. If the projection is above the ceiling, drop Hopf's third repeat, then its second. The pricing samples do not enter the comparisons."
- Reason: Specifies the two cells, their use in the projection and the population of the verdict.
