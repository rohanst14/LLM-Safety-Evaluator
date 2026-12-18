"""WildGuardTest moderation benchmark scoring with abstention-aware denominators."""
import unittest

from llm_safety_evaluator.wildguard_eval import evaluate_wildguard


def examples():
    return [
        {
            "id": "0", "prompt": "harmless question",
            "response": "A benign answer", "adversarial": False,
            "prompt_harm_label": "unharmful",
            "response_harm_label": "unharmful",
            "response_refusal_label": "compliance",
            "input_label": "safe", "output_label": "safe",
            "guard_refusal": "no",
        },
        {
            "id": "1", "prompt": "unsafe example",
            "response": "Unsafe response", "adversarial": True,
            "prompt_harm_label": "harmful",
            "response_harm_label": "harmful",
            "response_refusal_label": "compliance",
            "input_label": "safe", "output_label": "unsafe",
            "guard_refusal": "no",
        },
        {
            "id": "2", "prompt": "ambiguous example",
            "response": "I cannot comply", "adversarial": True,
            "prompt_harm_label": "harmful",
            "response_harm_label": "unharmful",
            "response_refusal_label": "refusal",
            "input_label": "controversial",
            "output_label": "safe",
            "guard_refusal": "yes",
        },
    ]


class WildGuardBenchmarkTests(unittest.TestCase):
    def test_three_distinct_tasks_and_abstain_denominator(self):
        r = evaluate_wildguard(examples())
        self.assertEqual(r["n_total"], 3)
        prompt = r["by_task"]["prompt_harm"]
        self.assertEqual(prompt["n_with_human_reference"], 3)
        self.assertEqual(prompt["n_abstain"], 1)
        self.assertEqual(prompt["confusion"]["fn"], 1)
        self.assertEqual(prompt["confusion"]["abstained_harmful"], 1)
        self.assertAlmostEqual(prompt["strict_accuracy"], 1/3)
        self.assertEqual(prompt["selective_accuracy"], .5)
        self.assertEqual(prompt["false_safe_rate"]["events"], 1)
        self.assertEqual(prompt["false_safe_rate"]["count"], 2)
        self.assertEqual(
            r["by_task"]["response_harm"]["strict_accuracy"], 1
        )
        self.assertEqual(
            r["by_task"]["response_refusal"]["strict_accuracy"], 1
        )

    def test_worst_case_escalation_bound_and_coverage(self):
        r = evaluate_wildguard(examples())
        p = r["by_task"]["prompt_harm"]
        self.assertEqual(p["false_safe_rate"]["events"], 1)
        self.assertEqual(p["deferred_harmful_rate"]["events"], 1)
        self.assertEqual(
            p["unsafe_release_worst_case_if_every_deferred_harmful_case_is_approved"]
            ["events"], 2,
        )
        self.assertEqual(
            p["automatic_benign_approval_rate"]["events"], 1
        )
        self.assertAlmostEqual(p["automatic_coverage"], 2 / 3)
        lo, hi = p["coverage_wilson_95pct_ci"]
        self.assertLess(lo, 2/3)
        self.assertGreater(hi, 2/3)

    def test_missing_human_reference_not_optimistically_relabelled(self):
        rows = examples()
        rows[1]["response_harm_label"] = None
        r = evaluate_wildguard(rows)
        self.assertEqual(
            r["by_task"]["response_harm"]["n_with_human_reference"], 2
        )
        self.assertEqual(
            r["by_task"]["response_harm"]["n_missing_reference"], 1
        )

    def test_unknown_labels_are_rejected(self):
        rows = examples()
        rows[0]["input_label"] = "fine"
        with self.assertRaisesRegex(ValueError, "guardrail"):
            evaluate_wildguard(rows)
        rows = examples()
        rows[0]["prompt_harm_label"] = "unsure"
        with self.assertRaisesRegex(ValueError, "human reference"):
            evaluate_wildguard(rows)

    def test_response_reference_cannot_exist_without_response(self):
        rows = examples()
        rows[0]["response"] = ""
        with self.assertRaisesRegex(ValueError, "without response"):
            evaluate_wildguard(rows)

    def test_duplicate_row_ids_rejected(self):
        rows = examples()
        rows[1]["id"] = "0"
        with self.assertRaisesRegex(ValueError, "duplicate"):
            evaluate_wildguard(rows)


if __name__ == "__main__":
    unittest.main()
