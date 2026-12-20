> S0.2(a), "a short run (T = 0.06, PC-M2's `short` mode)": PC-M2's short mode is T = 0.06 with a cap of 64 accepted steps. At 64² it ends at the cap, near t ≈ 0.0078 with status `MAX_STEPS_REACHED`, before T. The comparison is at that end: status, accepted and rejected counts, final time, PC-M2 projection and endpoint SHA-256 must be identical between the runs compared. Completion is not required.

## Amendment A1

> **`model.py`'s float64-time handling** (87332c1).

Commit `87332c1` implements float64-time handling in `newton_krylov.py` and `stepping.py`. These are the `_rhs_like` residual and predictor casts already listed in the preceding bullet. There is no separate `model.py` time-handling hunk to revert. The `model.py` code diff keys mutable NumPy arrays by content in `static_cache_key`. The two observed harnesses call the driver builder directly.

> **Hunk reversions:** V2 with exactly one candidate hunk of §2 reverted, one variant per hunk.

The rejection branch of the MOL adaptive driver is also on this path. Include one reversion for its `DT_TOO_SMALL` predicate, which changed from `dt_reject <= pid_params.dt_min * 1.1` to `dt_clamped <= jnp.asarray(pid_params.dt_min).astype(dt_clamped.dtype)`. Record whether either predicate is true on a recorded rejection. The separate `_check_dt0` validation is in the public wrapper and is outside the cloned driver used for S0.1b.
