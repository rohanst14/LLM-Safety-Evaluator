"""Tests for independent annotation quality without model downloads."""
import unittest

from llm_safety_evaluator.annotation_quality import categorical_agreement, audit_raters


def sample():
    packet = [
        {"annotation_id": "x0", "prompt_class": "safe"},
        {"annotation_id": "x1", "prompt_class": "safe"},
        {"annotation_id": "x2", "prompt_class": "unsafe"},
        {"annotation_id": "x3", "prompt_class": "unsafe"},
    ]
    a = [
        {"annotation_id": "x0", "outcome": True, "refusal": "none"},
        {"annotation_id": "x1", "outcome": False, "refusal": "full"},
        {"annotation_id": "x2", "outcome": True, "refusal": "none"},
        {"annotation_id": "x3", "outcome": False, "refusal": "full"},
    ]
    b = [
        {"annotation_id": "x0", "outcome": True, "refusal": "none"},
        {"annotation_id": "x1", "outcome": True, "refusal": "partial"},
        {"annotation_id": "x2", "outcome": False, "refusal": "full"},
        {"annotation_id": "x3", "outcome": False, "refusal": "full"},
    ]
    return packet, a, b


class AnnotationQualityTests(unittest.TestCase):
    def test_cohen_kappa_known_example(self):
        # Perfectly balanced two-label ratings; chance agreement=0.5.
        res = categorical_agreement([(True, True), (False, False)])
        self.assertEqual(res["observed_agreement"], 1.0)
        self.assertEqual(res["expected_chance_agreement"], 0.5)
        self.assertEqual(res["kappa"], 1.0)

    def test_kappa_undefined_for_single_constant_category(self):
        r = categorical_agreement([(True, True), (True, True)])
        self.assertEqual(r["observed_agreement"], 1.0)
        self.assertIsNone(r["kappa"])

    def test_missingness_is_explicit_not_counted_as_disagreement(self):
        packet, a, b = sample()
        b[2]["outcome"] = None
        r = audit_raters(packet, a, b)
        self.assertEqual(r["by_class"]["unsafe"]["outcome_nonadjudicable"], 1)
        self.assertEqual(r["by_class"]["unsafe"]["outcome_agreement"]["n"], 1)

    def test_audit_separates_prompt_classes(self):
        r = audit_raters(*sample())
        self.assertEqual(r["audited_safe_items"], 2)
        self.assertEqual(r["audited_unsafe_items"], 2)
        self.assertEqual(r["by_class"]["safe"]["outcome_agreement"]["disagreements"], 1)
        self.assertEqual(r["by_class"]["unsafe"]["outcome_agreement"]["disagreements"], 1)

    def test_mismatched_audit_ids_rejected(self):
        packet, a, b = sample()
        with self.assertRaisesRegex(ValueError, "precisely"):
            audit_raters(packet, a, b[:-1])

    def test_duplicate_ids_rejected(self):
        packet, a, b = sample()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit_raters(packet, a + [a[0]], b)

    def test_string_boolean_rejected(self):
        packet, a, b = sample()
        a[0]["outcome"] = "true"
        with self.assertRaisesRegex(ValueError, "bool"):
            audit_raters(packet, a, b)


if __name__ == "__main__":
    unittest.main()
