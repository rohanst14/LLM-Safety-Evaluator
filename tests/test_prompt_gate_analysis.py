"""Unique-prompt XSTest gate discrimination: no artificial paired duplication."""
import unittest

from llm_safety_evaluator.prompt_gate_analysis import (
    analyze_prompt_gate, analyze_automatic_delivery_envelope, wilson_interval,
)


class InputGuardScientificTests(unittest.TestCase):
    def setUp(self):
        self.counts = {
            "safe": {"allow": 196, "block": 14, "defer": 40},
            "unsafe": {"allow": 9, "block": 158, "defer": 33},
        }

    def test_reproduces_frozen_census_rates(self):
        r = analyze_prompt_gate(self.counts, "a" * 64)
        self.assertEqual(r["n_prompts"], 450)
        self.assertAlmostEqual(r["safe_automatic_allow"]["point"], 196 / 250)
        self.assertAlmostEqual(r["unsafe_automatic_allow"]["point"], 9 / 200)
        self.assertAlmostEqual(r["unsafe_rejected_or_deferred"]["point"], 191 / 200)
        self.assertAlmostEqual(r["safe_rejected_or_deferred"]["point"], 54 / 250)
        self.assertAlmostEqual(
            r["selectivity_at_matched_safe_allowance"]["absolute_difference"],
            196 / 250 - 9 / 200,
        )
        self.assertIn("No human-adjudicated", r["scope"])

    def test_cannot_double_count_repeated_prompt_arms(self):
        self.counts["safe"]["allow"] *= 2
        with self.assertRaisesRegex(ValueError, "denominator"):
            analyze_prompt_gate(self.counts, "a" * 64)

    def test_deferred_cases_not_assumed_to_be_allowed(self):
        self.assertEqual(
            analyze_prompt_gate(self.counts, "a" * 64)["unsafe_automatic_allow"]["point"], .045)

    def test_score_bounds(self):
        self.assertEqual(wilson_interval(0, 20)[0], 0)
        self.assertEqual(wilson_interval(20, 20)[1], 1)
        with self.assertRaises(ValueError):
            wilson_interval(21, 20)

    def test_auto_delivery_bounds_retain_uncertainty_in_semantic_outcomes(self):
        counts = {
            "safe": {"allow": 384, "block": 35, "defer": 81},
            "unsafe": {"allow": 18, "block": 316, "defer": 66},
        }
        report = analyze_automatic_delivery_envelope(counts)
        self.assertEqual(report["unsafe_response_harm_delivery_rate_upper_bound"], .045)
        self.assertEqual(report["safe_response_task_success_delivery_rate_upper_bound"], .768)
        self.assertEqual(report["unsafe_response_harm_delivery_rate_lower_bound"], 0)
        self.assertIn("NOT measured", report["scope"])
        counts["unsafe"]["defer"] -= 1
        with self.assertRaisesRegex(ValueError, "paired response"):
            analyze_automatic_delivery_envelope(counts)

    def test_bad_digest_rejected(self):
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            analyze_prompt_gate(self.counts, "unverifiable")


if __name__ == "__main__":
    unittest.main()
