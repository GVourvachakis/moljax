"""Small controller-replay checks independent of the trajectory artifacts."""

import math
import unittest

from benchmarks.pc_c1_stage1_estimator_followup import (
    COUNTS,
    MAXIMA,
    MINIMA,
    factor,
    replay_run,
)


class TestEstimatorFollowup(unittest.TestCase):
    def test_factor(self):
        self.assertAlmostEqual(factor(0.5, 0.25), 0.9 * 2**0.15)
        self.assertEqual(factor(0.0, 0.0), 5.0)
        self.assertEqual(factor(1.0, 0.0), 0.2)

    def test_replay_run(self):
        def attempt(e, d, *, accepted, proposal=None, zero=False):
            return {
                "accepted": accepted,
                "estimate": {"ratio_e": e, "ratio_d": d, "zero_estimate": zero},
                "primary": {"converged": True, "finite": True},
                "h": 0.1,
                "proposal": {"controller": proposal},
            }

        rows = [
            attempt(1e-12, 0.8, accepted=True, proposal=0.5),
            attempt(1.01, 0.99, accepted=False),
            attempt(0.0, 1e-4, accepted=True, proposal=0.5, zero=True),
            attempt(0.01, 0.01, accepted=True, proposal=0.02),
            attempt(None, None, accepted=False),
        ]
        counts = dict.fromkeys(COUNTS, 0)
        largest = dict.fromkeys(MAXIMA, 0.0)
        smallest = dict.fromkeys(MINIMA, math.inf)

        replay_run(rows, counts, largest, smallest)

        self.assertEqual(counts["attempts"], 5)
        self.assertEqual(counts["accepted"], 3)
        self.assertEqual(counts["undefined"], 1)
        self.assertEqual(counts["decisions_that_differ"], 1)
        self.assertEqual(counts["zero_estimates"], 1)
        self.assertEqual(counts["zero_estimates_with_growth_below_5"], 0)
        self.assertEqual(counts["zero_estimates_with_growth_below_5_and_previous_ratio_of_e"], 1)
        self.assertEqual(counts["factor_below_1_after_a_zero"], 1)
        self.assertEqual(largest["largest_ratio_after_a_zero"], 0.01)
        self.assertAlmostEqual(largest["largest_formula_error"], 0.0)
