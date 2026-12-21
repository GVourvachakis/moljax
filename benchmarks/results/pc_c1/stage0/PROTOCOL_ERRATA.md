> S0.2(a), "a short run (T = 0.06, PC-M2's `short` mode)": PC-M2's short mode is T = 0.06 with a cap of 64 accepted steps. At 64² it ends at the cap, near t ≈ 0.0078 with status `MAX_STEPS_REACHED`, before T. The comparison is at that end: status, accepted and rejected counts, final time, PC-M2 projection and endpoint SHA-256 must be identical between the runs compared. Completion is not required.

## Amendment A1

> **`model.py`'s float64-time handling** (87332c1).

Commit `87332c1` implements float64-time handling in `newton_krylov.py` and `stepping.py`. These are the `_rhs_like` residual and predictor casts already listed in the preceding bullet. There is no separate `model.py` time-handling hunk to revert. The `model.py` code diff keys mutable NumPy arrays by content in `static_cache_key`. The two observed harnesses call the driver builder directly.

> **Hunk reversions:** V2 with exactly one candidate hunk of §2 reverted, one variant per hunk.

The rejection branch of the MOL adaptive driver is also on this path. Include one reversion for its `DT_TOO_SMALL` predicate, which changed from `dt_reject <= pid_params.dt_min * 1.1` to `dt_clamped <= jnp.asarray(pid_params.dt_min).astype(dt_clamped.dtype)`. Record whether either predicate is true on a recorded rejection. The separate `_check_dt0` validation is in the public wrapper and is outside the cloned driver used for S0.1b.

## Amendment A2

> It amounts to 2 units in the last place.
>
> A 2-ulp difference in one rejected attempt's error ratio, with every solve identical, leads to a different full run: −3.9% accepted and −4.3% rejected in S0.1.

The logged values are adjacent binary64 numbers, `0x1.196ae76fe055cp+6` and `0x1.196ae76fe055bp+6`. The difference is one ulp. The S0.1 full-run counts differed by the percentages stated. S0.1 did not isolate the effect of intervening on this scalar alone. The registered comparison and decision are unchanged.

> If every context gives one value, the harnesses must differ in input or code at this point. Then STOP: that is a port defect proper.

Equality in the four D1 contexts would show that those evaluations did not reproduce a context-dependent difference. It would leave the cause of the original discrepancy open. The registered STOP still applies.

## Amendment A4 revision 1

> The same harness and the same cell already gave more than one realization within PC-M2's own records (D1 against D4).

PC-M2 D1 and D4 use the same harness, system, grid, method, tolerance and seed. The worker sets `PIDParams.dt_max` from D, so the caps are 1 and 4 respectively. The D4 record corroborates the replay's counts and endpoint. The comparison between records with the D1 cap uses the frozen D1 stream and the A3 replay. This clarification changes no A4 run or gate.

## Amendment A5 revision 1

> ‖u(50) − u(T)‖ is at most 8.99e-11;
>
> ‖F(u(100))‖ is 4.23e-9 to 3.37e-8.

The maxima in `reference.json` are 8.990919738246996e-11 and 3.3719209298282556e-8 respectively. At the stated precision, the upper bounds are 9.00e-11 and 3.38e-8. These are descriptive values from Stage 0.
