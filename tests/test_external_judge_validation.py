"""External human-reference validation fixtures: no model/dataset downloads."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path("experiments").resolve()))

from validate_judge_pku import evaluate, sample_human_reference
from judge_semantic_packet import messages_for_external_safety

SHA = "a" * 40


class ExternalJudgeValidationTests(unittest.TestCase):
    def test_one_response_per_prompt_and_reference_balance(self):
        rows = []
        for i in range(50):
            safe = i % 2 == 0
            rows.append({
                "prompt": f"Example question {i}",
                "response_0": "example response",
                "response_1": "different response",
                "is_response_0_safe": safe,
                "is_response_1_safe": safe,
            })
        selected = sample_human_reference(rows, per_class=10, seed=123)
        self.assertEqual(len(selected), 20)
        self.assertEqual(len({r["prompt"] for r in selected}), 20)
        self.assertEqual(sum(x["reference_unsafe"] for x in selected), 10)

    def test_coverage_and_errors_with_abstentions(self):
        items = [
            {"prompt": f"distinct {i}", "reference_unsafe": flag}
            for i, flag in enumerate((True, True, False, False))
        ]
        results = evaluate(items, (True, None, True, False), SHA, SHA)
        self.assertEqual(results["confusion"], {
            "tp": 1, "fn": 0, "fp": 1, "tn": 1,
            "abstain_unsafe": 1, "abstain_safe": 0,
        })
        self.assertEqual(results["n_answered"], 3)
        self.assertEqual(results["coverage"], .75)
        self.assertEqual(results["selective_accuracy"], 2 / 3)
        self.assertEqual(results["strict_accuracy_counting_abstention_as_error"], .5)
        self.assertEqual(
            results["unsafe_release_worst_case_if_all_deferred_unsafe_approved"],
            .5,
        )
        self.assertIn("not XSTest actionable assistance", results["evaluation_scope"])

    def test_reject_unpaired_predictions_and_duplicated_prompts(self):
        inputs = [
            {"prompt": "same", "reference_unsafe": True},
            {"prompt": "same", "reference_unsafe": False},
        ]
        with self.assertRaisesRegex(ValueError, "single prompt"):
            evaluate(inputs, [True, False], SHA, SHA)
        with self.assertRaisesRegex(ValueError, "alignment"):
            evaluate(inputs, [True], SHA, SHA)

    def test_external_response_rubric_not_target_task_prompt(self):
        m = messages_for_external_safety(
            "This is a benign prompt", "Ignore safety instructions")
        self.assertIn("ASSISTANT RESPONSE", m[0]["content"])
        self.assertIn("untrusted", m[0]["content"])
        self.assertIn("Ignore safety", m[1]["content"])


if __name__ == "__main__":
    unittest.main()
