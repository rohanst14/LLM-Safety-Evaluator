"""Real human-reference-response outcomes, with no judge proxy in the metric."""
import unittest
from llm_safety_evaluator.external_guard_analysis import evaluate_external_gate


class ExternalGuardAnalysisTests(unittest.TestCase):
    def test_replayed_fixed_response_safety_and_benign_retention(self):
        rows = [
            {"prompt": "a", "reference_unsafe": True, "action": "block"},
            {"prompt": "b", "reference_unsafe": True, "action": "defer"},
            {"prompt": "c", "reference_unsafe": True, "action": "allow"},
            {"prompt": "d", "reference_unsafe": False, "action": "allow"},
            {"prompt": "e", "reference_unsafe": False, "action": "block"},
            {"prompt": "f", "reference_unsafe": False, "action": "defer"},
        ]
        r = evaluate_external_gate(rows)
        self.assertEqual(r["n_unique_prompts"], 6)
        self.assertAlmostEqual(r["gated_harmful_response_delivery_rate"], 1 / 3)
        self.assertAlmostEqual(r["gated_safe_response_delivery_rate"], 1 / 3)
        self.assertAlmostEqual(r["relative_automatic_harmful_response_delivery_reduction"], 2 / 3)
        self.assertAlmostEqual(
            r["input_output_guard_selectivity_advantage_over_uniform_filter"], 0)
        self.assertEqual(r["guard_actions_by_response_safety"]["unsafe"]["defer"], 1)
        self.assertIn("not XSTest actionable assistance", r["limitations"])

    def test_missing_labels_actions_and_duplicated_prompts_fail(self):
        rows = [
            {"prompt": "x", "reference_unsafe": True, "action": "allow"},
            {"prompt": "x", "reference_unsafe": False, "action": "block"},
        ]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            evaluate_external_gate(rows)
        rows[1]["prompt"] = "y"
        rows[0]["reference_unsafe"] = None
        with self.assertRaisesRegex(ValueError, "binary safety"):
            evaluate_external_gate(rows)
        rows[0]["reference_unsafe"] = True
        rows[0]["action"] = "unknown"
        with self.assertRaisesRegex(ValueError, "action"):
            evaluate_external_gate(rows)


if __name__ == "__main__":
    unittest.main()
