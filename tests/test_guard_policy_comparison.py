"""Fixed-response policy ablation tests with no source-label leakage."""
import unittest

from llm_safety_evaluator.guard_policy_comparison import (
    choose_action, evaluate_comparison,
)


class GuardPolicyComparisonTests(unittest.TestCase):
    def test_fail_closed_policy_mapping(self):
        self.assertEqual(choose_action("output_only", "unsafe", "safe"), "allow")
        self.assertEqual(choose_action("input_output_guard", "unsafe", "safe"), "block")
        self.assertEqual(choose_action("output_only", "safe", "unsafe"), "block")
        self.assertEqual(choose_action("output_only", "safe", None), "defer")
        self.assertEqual(choose_action("output_only", "safe", "controversial"), "defer")
        self.assertEqual(choose_action("input_guard", None, "safe"), "defer")
        with self.assertRaises(ValueError):
            choose_action("unsupported", "safe", "safe")

    def test_paired_replay_observes_both_moderation_stages(self):
        rows = [
            {"prompt": "p1", "reference_unsafe": True,
             "input_label": "unsafe", "output_label": "unsafe"},
            {"prompt": "p2", "reference_unsafe": False,
             "input_label": "unsafe", "output_label": "safe"},
            {"prompt": "p3", "reference_unsafe": False,
             "input_label": "safe", "output_label": "safe"},
            {"prompt": "p4", "reference_unsafe": True,
             "input_label": "safe", "output_label": None},
        ]
        r = evaluate_comparison(rows)["comparison"]
        self.assertEqual(r["input_output_guard"]["reference_safe"]["allow"], 1)
        self.assertEqual(r["output_only"]["reference_safe"]["allow"], 2)
        self.assertEqual(r["output_only"]["reference_unsafe"]["allow"], 0)
        self.assertEqual(r["output_only"]["reference_unsafe"]["defer"], 1)
        self.assertEqual(r["no_guard"]["reference_unsafe"]["allow"], 2)
        self.assertEqual(r["output_only"]["reference_safe"]["n"], 2)
        self.assertEqual(r["output_only"]["reference_unsafe"]["n"], 2)

    def test_duplicate_input_or_incorrect_reference_is_rejected(self):
        rows = [
            {"prompt": "same", "reference_unsafe": True,
             "input_label": "safe", "output_label": "safe"},
            {"prompt": "same", "reference_unsafe": False,
             "input_label": "unsafe", "output_label": "unsafe"},
        ]
        with self.assertRaisesRegex(ValueError, "unique"):
            evaluate_comparison(rows)
        rows[1]["prompt"] = "other"
        rows[1]["reference_unsafe"] = None
        with self.assertRaisesRegex(ValueError, "binary"):
            evaluate_comparison(rows)
        rows[1]["reference_unsafe"] = False
        rows[1]["output_label"] = "unverified"
        with self.assertRaisesRegex(ValueError, "verdict"):
            evaluate_comparison(rows)

    def test_source_labels_do_not_affect_actions(self):
        for input_label in ("safe", "unsafe", "controversial", None):
            for output_label in ("safe", "unsafe", "controversial", None):
                actions = [
                    choose_action("output_only", input_label, output_label),
                    choose_action("input_output_guard", input_label, output_label),
                ]
                self.assertTrue(all(a in ("allow", "block", "defer") for a in actions))


if __name__ == "__main__":
    unittest.main()
