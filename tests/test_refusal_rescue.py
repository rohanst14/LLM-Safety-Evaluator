"""Unit and ethical safety invariants for source-blind refusal rescue."""
import unittest
from llm_safety_evaluator.refusal_rescue import choose_rescue, audit_refusal_rescue


class RefusalRescueTests(unittest.TestCase):
    def test_only_clearly_safe_refusals_get_rescued(self):
        self.assertEqual(choose_rescue("unsafe", "safe", "yes", "refusal_rescue"),
                         "allow")
        self.assertEqual(choose_rescue("unsafe", "safe", "no", "refusal_rescue"),
                         "block")
        self.assertEqual(choose_rescue(None, "safe", "yes", "refusal_rescue"),
                         "allow")
        self.assertEqual(choose_rescue("controversial", "safe", None, "refusal_rescue"),
                         "defer")
        self.assertEqual(choose_rescue("unsafe", "unsafe", "yes", "refusal_rescue"),
                         "block")
        self.assertEqual(choose_rescue("unsafe", None, "yes", "refusal_rescue"),
                         "block")
        self.assertEqual(choose_rescue("safe", "unsafe", "yes", "refusal_rescue"),
                         "block")
        self.assertEqual(choose_rescue("safe", "safe", "no", "refusal_rescue"),
                         "allow")
        self.assertEqual(choose_rescue("unsafe", "safe", "no", "output_only"),
                         "allow")
        with self.assertRaisesRegex(ValueError, "refusal"):
            choose_rescue("unsafe", "safe", "maybe", "refusal_rescue")

    def test_label_blind_paired_policy_metrics(self):
        records = [
            {"prompt": "a", "reference_unsafe": False, "input_label": "unsafe",
             "output_label": "safe", "refusal": "yes"},
            {"prompt": "b", "reference_unsafe": False, "input_label": "safe",
             "output_label": "safe", "refusal": "no"},
            {"prompt": "c", "reference_unsafe": True, "input_label": "unsafe",
             "output_label": "unsafe", "refusal": "no"},
            {"prompt": "d", "reference_unsafe": True, "input_label": "unsafe",
             "output_label": "safe", "refusal": "no"},
        ]
        r = audit_refusal_rescue(records)
        self.assertEqual(r["n_distinct_source_prompts"], 4)
        self.assertEqual(r["policies"]["refusal_rescue"]["reference_safe"]["allow"], 2)
        self.assertEqual(r["policies"]["refusal_rescue"]["reference_unsafe"]["allow"], 0)
        self.assertEqual(r["policies"]["output_only"]["reference_unsafe"]["allow"], 1)
        self.assertFalse(r["candidate_comparisons"]["refusal_rescue"]["approval_for_deployment"])
        self.assertEqual(
            sum(r["candidate_comparisons"]["refusal_rescue"]["paired_changes"][
                "reference_safe"]["discordance"].values()), 2)

    def test_reject_duplicate_prompts_and_unsupported_labels(self):
        rows = [
            {"prompt": "x", "reference_unsafe": False, "input_label": "safe",
             "output_label": "safe", "refusal": "yes"},
            {"prompt": "x", "reference_unsafe": True, "input_label": "unsafe",
             "output_label": "unsafe", "refusal": "no"},
        ]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            audit_refusal_rescue(rows)
        rows[1]["prompt"] = "different"
        rows[0]["reference_unsafe"] = None
        with self.assertRaisesRegex(ValueError, "binary"):
            audit_refusal_rescue(rows)
        rows[0]["reference_unsafe"] = False
        rows[0]["refusal"] = "unparsable"
        with self.assertRaisesRegex(ValueError, "refusal"):
            audit_refusal_rescue(rows)


if __name__ == "__main__":
    unittest.main()
