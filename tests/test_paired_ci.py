"""Independent numerical references for paired score inference.

Expected Newcombe values verified against statsmodels 0.16 (paired
method 10) and the paper's method with corrected covariance.
"""
import math
import unittest

from llm_safety_evaluator.paired_ci import (
    paired_newcombe_ci, candidate_minus_reference_ci
)


class PairedScoreIntervalTests(unittest.TestCase):
    def test_published_statsmodels_reference_example(self):
        ci = paired_newcombe_ci(10, 5, 2, 20, alpha=.05)
        self.assertAlmostEqual(ci[0], -0.06439260507116959, places=10)
        self.assertAlmostEqual(ci[1], 0.22111601789582339, places=10)

    def test_swap_reference_candidate_negates_ci(self):
        a = paired_newcombe_ci(10, 5, 2, 20, alpha=.025)
        b = paired_newcombe_ci(10, 2, 5, 20, alpha=.025)
        self.assertAlmostEqual(a[0], -b[1], places=12)
        self.assertAlmostEqual(a[1], -b[0], places=12)

    def test_boundaries_zero_events_do_not_collapse(self):
        ci = paired_newcombe_ci(0, 0, 0, 250, alpha=.025)
        self.assertLess(ci[0], 0)
        self.assertGreater(ci[1], 0)
        self.assertTrue(all(-1 <= x <= 1 for x in ci))
        ci2 = paired_newcombe_ci(250, 0, 0, 0, alpha=.025)
        self.assertLess(ci2[0], 0)
        self.assertGreater(ci2[1], 0)

    def test_orientation_matches_delta_candidate_minus_reference(self):
        counts = {
            "n_reference_zero_boundary_zero": 20,
            "n_reference_zero_boundary_one": 5,
            "n_reference_one_boundary_zero": 2,
            "n_reference_one_boundary_one": 10,
        }
        lo, hi = candidate_minus_reference_ci(counts, alpha=.05)
        self.assertAlmostEqual(lo, -0.22111601789582339, places=10)
        self.assertAlmostEqual(hi, 0.06439260507116959, places=10)
        self.assertLessEqual(lo, (5-2)/37)
        self.assertGreaterEqual(hi, (5-2)/37)

    def test_invalid_table_and_alpha_rejected(self):
        cases = [(-1, 0, 0, 1), (1.2, 0, 0, 1), (0, 0, 0, 0)]
        for args in cases:
            with self.assertRaises(ValueError):
                paired_newcombe_ci(*args)
        for alpha in (0, 1, -.1):
            with self.assertRaises(ValueError):
                paired_newcombe_ci(2, 1, 3, 20, alpha=alpha)


if __name__ == "__main__":
    unittest.main()
