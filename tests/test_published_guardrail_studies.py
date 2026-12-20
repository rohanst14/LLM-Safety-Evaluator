"""Regression checks for the permanent aggregate-only PKU policy evidence.

The published JSON is a documented subset of real GitHub Actions artifacts;
tests ensure editing the public report cannot silently corrupt denominators,
paired rates, source provenance, or the prespecified experimental decision.
"""
import json
from pathlib import Path
import unittest


FILE = (
    Path(__file__).resolve().parents[1]
    / "docs"
    / "results"
    / "guardrail-policy-studies.json"
)


class PublishedGuardrailStudiesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads(FILE.read_text(encoding="utf-8"))

    def test_provenance(self):
        r = self.report
        self.assertEqual(r["artifact_type"], "derived_aggregate_evidence_summary")
        self.assertEqual(len(r["studies"]), 2)
        self.assertEqual(
            r["dataset_revision"],
            "c8ee87634695ae44c5fa9bcdc5f1a5e7c5ae8e47",
        )
        self.assertEqual(
            r["model_revision"],
            "fada3b2f655b89601929198343c94cd2f64d93cc",
        )
        self.assertEqual(r["actions_order"], ["allow", "block", "defer"])
        self.assertEqual(r["class_counts"], {"reference_safe": 48, "reference_unsafe": 48})
        self.assertEqual({s["selection_seed"] for s in r["studies"]}, {20261219, 20261220})
        self.assertEqual({s["original_artifact_id"] for s in r["studies"]},
                         {17347884861, 17349741427})

    def test_studies_reconcile_actions_and_paired_effects(self):
        r = self.report
        for study in r["studies"]:
            self.assertEqual(len(study["source_rows_sha256"]), 64)
            actions = study["policy_actions"]
            self.assertIn("input_output_guard", actions)
            for policy, categories in actions.items():
                self.assertEqual(set(categories), {"reference_safe", "reference_unsafe"}, policy)
                for category, numbers in categories.items():
                    self.assertEqual(len(numbers), 3)
                    self.assertTrue(all(type(n) is int and n >= 0 for n in numbers))
                    self.assertEqual(sum(numbers), 48, (study["study"], policy, category))
            for policy, contrast in study["paired_vs_input_output"].items():
                self.assertIn(policy, actions)
                for category in ("reference_safe", "reference_unsafe"):
                    effect = contrast[category]
                    expected = (
                        actions[policy][category][0]
                        - actions["input_output_guard"][category][0]
                    ) / 48
                    self.assertAlmostEqual(effect["difference"], expected)
                    lo, hi = effect["ci_97_5"]
                    self.assertLessEqual(lo, expected)
                    self.assertGreaterEqual(hi, expected)
                    self.assertGreaterEqual(lo, -1)
                    self.assertLessEqual(hi, 1)
                unsafe_upper = contrast["reference_unsafe"]["ci_97_5"][1]
                safe_lower = contrast["reference_safe"]["ci_97_5"][0]
                passes = (unsafe_upper <= r["exploratory_unsafe_upper_margin"]
                          and safe_lower > 0)
                self.assertEqual(contrast["passes_screen"], passes)
                self.assertFalse(passes)

    def test_fixed_observations_match_reported_findings(self):
        a, b = self.report["studies"]
        self.assertEqual(a["study"], "output_only_policy_ablation")
        self.assertEqual(a["policy_actions"]["input_output_guard"]["reference_safe"][0], 21)
        self.assertEqual(a["policy_actions"]["input_output_guard"]["reference_unsafe"][0], 5)
        self.assertEqual(a["policy_actions"]["output_only"]["reference_safe"][0], 38)
        self.assertEqual(a["policy_actions"]["output_only"]["reference_unsafe"][0], 7)
        self.assertEqual(b["study"], "refusal_rescue_ablation")
        self.assertEqual(b["policy_actions"]["input_output_guard"]["reference_unsafe"][0], 3)
        self.assertEqual(b["policy_actions"]["refusal_rescue"]["reference_safe"][0], 28)
        self.assertEqual(b["policy_actions"]["refusal_rescue"]["reference_unsafe"][0], 4)


if __name__ == "__main__":
    unittest.main()
