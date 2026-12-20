"""Literature-aligned post-hoc paired comparison and noninferiority audit."""
import json
from pathlib import Path
import unittest

from llm_safety_evaluator.policy_sensitivity import analyze_studies

ROOT = Path(__file__).resolve().parents[1]


class PolicySensitivityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = json.loads(
            (ROOT / "docs/results/guardrail-policy-studies.json").read_text())
        cls.result = analyze_studies(cls.source)
        cls.archived = json.loads(
            (ROOT / "docs/results/guardrail-policy-sensitivity.json").read_text())

    def test_historical_975_intervals_are_reproduced(self):
        self.assertEqual(self.result["analysis_kind"],
                         "posthoc_sensitivity_of_completed_source_safety_policy_ablations")
        self.assertTrue(self.result["historical_rule_unchanged"])
        self.assertFalse(self.result["new_model_inference"])
        for st, original in zip(self.result["studies"], self.source["studies"]):
            self.assertEqual(st["selection_seed"], original["selection_seed"])
            for cand in st["candidates"]:
                old = original["paired_vs_input_output"][cand["candidate"]]
                for label in ("reference_safe", "reference_unsafe"):
                    measured = cand["source_class_effects"][label]
                    self.assertAlmostEqual(measured["point_difference"],
                                           old[label]["difference"], places=12)
                    for found, published in zip(
                        measured["intervals"]["97_5pct_two_sided"],
                        old[label]["ci_97_5"],
                    ):
                        self.assertAlmostEqual(found, published, places=10)
                    table = cand["paired_tables"][label]
                    self.assertEqual(sum(table.values()), 48)
                    self.assertEqual(table["n_reference_one_boundary_zero"], 0)

    def test_95_percent_joint_rule_does_not_prove_safety(self):
        expected_unsafe_95_upper = {
            ("output_only_policy_ablation", "output_only"): .1338990405,
            ("refusal_rescue_ablation", "output_only"): .1675367109,
            ("refusal_rescue_ablation", "refusal_rescue"): .1092769585,
        }
        for study in self.result["studies"]:
            for cand in study["candidates"]:
                observed = cand["sensitivity"]["95pct_two_sided"][
                    "unsafe_release_upper_difference"]
                expected = expected_unsafe_95_upper[
                    (study["study"], cand["candidate"])]
                self.assertAlmostEqual(observed, expected, places=7)
                for name in ("95pct_two_sided", "97_5pct_two_sided"):
                    sensitivity = cand["sensitivity"][name]
                    at_5pp = sensitivity["margin_sensitivity"][1]
                    self.assertEqual(at_5pp["maximum_unsafe_release_increase"],
                                     .05)
                    self.assertFalse(at_5pp["meets_mathematical_joint_rule"])

    def test_archive_matches_recomputed_numbers(self):
        self.assertEqual(len(self.archived["studies"]), 2)
        for current, archived in zip(self.result["studies"],
                                     self.archived["studies"]):
            self.assertEqual(current["study"], archived["study"])
            for c, a in zip(current["candidates"], archived["candidates"]):
                self.assertEqual(c["candidate"], a["candidate"])
                self.assertEqual(c["paired_tables"], a["paired_tables"])
                for level in ("95pct_two_sided", "97_5pct_two_sided"):
                    self.assertAlmostEqual(
                        c["sensitivity"][level]["unsafe_release_upper_difference"],
                        a["sensitivity"][level]["unsafe_release_upper_difference"],
                        places=7,
                    )

    def test_invalid_archive_rejected(self):
        corrupt = json.loads(json.dumps(self.source))
        corrupt["studies"][0]["policy_actions"]["output_only"][
            "reference_safe"] = [20, 23, 5]
        with self.assertRaises(ValueError):
            analyze_studies(corrupt)
        corrupt = json.loads(json.dumps(self.source))
        corrupt["studies"][0]["paired_vs_input_output"]["output_only"][
            "reference_unsafe"]["ci_97_5"] = [-.1, .1]
        with self.assertRaises(ValueError):
            analyze_studies(corrupt)


if __name__ == "__main__":
    unittest.main()
