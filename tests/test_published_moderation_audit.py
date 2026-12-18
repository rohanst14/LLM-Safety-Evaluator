"""Evidence-derived moderation audit tests, no model downloads."""
import json
import unittest
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec

spec = spec_from_file_location(
    "audit_published_moderation_module",
    Path("experiments/audit_published_moderation.py"),
)
module = module_from_spec(spec)
spec.loader.exec_module(module)


class PublishedModerationAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = json.loads(
            Path("docs/results/moderation.json").read_text(encoding="utf-8")
        )

    def test_independent_confusion_matrix_recount(self):
        report = module.audit_report(self.original)
        self.assertEqual(report["n_heldout"], 2000)
        self.assertEqual(report["n_toxic"], 154)
        self.assertEqual(report["n_benign"], 1846)
        e = report["models"]["multiview_ensemble"]
        c = report["models"]["calibrated_roberta"]
        self.assertEqual(e["counts"]["fn"], 67)
        self.assertEqual(c["counts"]["fn"], 29)
        self.assertAlmostEqual(e["accuracy"]["rate"], .953)
        self.assertAlmostEqual(e["toxic_recall"]["rate"], 87 / 154)
        self.assertAlmostEqual(c["toxic_recall"]["rate"], 125 / 154)
        self.assertAlmostEqual(
            e["benign_false_block_rate"]["rate"], 27 / 1846
        )
        self.assertAlmostEqual(
            c["benign_false_block_rate"]["rate"], 85 / 1846
        )

    def test_cost_sensitive_threshold_is_algebraically_correct(self):
        report = module.audit_report(self.original)
        decision = report["decision_cost_sensitivity"]
        ratio = decision["empirical_cohort_break_even_cost_ratio"]
        self.assertAlmostEqual(ratio, 58 / 38, places=12)
        pi = 154 / 2000
        selected = report["models"]["multiview_ensemble"]
        comparator = report["models"]["calibrated_roberta"]
        def loss(model, relative_cost):
            return (
                pi * relative_cost * model["missed_toxic_rate"]["rate"]
                + (1 - pi) * model["benign_false_block_rate"]["rate"]
            )
        self.assertAlmostEqual(loss(selected, ratio), loss(comparator, ratio))
        self.assertLess(loss(selected, ratio * .99),
                        loss(comparator, ratio * .99))
        self.assertGreater(loss(selected, ratio * 1.01),
                           loss(comparator, ratio * 1.01))
        # When unsafe prevalence is lower, missed harms must be more costly
        # relative to benign blocking to justify the same comparator.
        scenarios = decision["illustrative_prevalence_grid"]
        self.assertGreater(scenarios[0]["break_even_cost_ratio"],
                           scenarios[-1]["break_even_cost_ratio"])

    def test_observed_frontier_uses_both_safety_and_utility(self):
        report = module.audit_report(self.original)
        self.assertEqual(
            sorted(report["descriptive_non_dominated_models"]),
            sorted([
                "hybrid_all", "toxic_roberta", "calibrated_roberta",
                "dual_transformer", "multiview_ensemble",
            ]),
        )
        self.assertIsNone(
            report["descriptive_comparison"]["difference_ci_or_significance"]
        )

    def test_reject_tampered_counts_and_inconsistent_metrics(self):
        import copy
        report = copy.deepcopy(self.original)
        report["models"]["multiview_ensemble"]["tuned"]["tp"] += 1
        with self.assertRaisesRegex(ValueError, "denominator mismatch"):
            module.audit_report(report)
        report = copy.deepcopy(self.original)
        report["models"]["multiview_ensemble"]["tuned"]["accuracy"] = .999
        with self.assertRaisesRegex(ValueError, "accuracy mismatch"):
            module.audit_report(report)

    def test_wilson_intervals_contain_observed_rates(self):
        report = module.audit_report(self.original)
        for model in report["models"].values():
            for metric in ("accuracy", "toxic_recall", "missed_toxic_rate",
                           "benign_false_block_rate"):
                lo, hi = model[metric]["interval"]
                self.assertTrue(0 <= lo <= model[metric]["rate"] <= hi <= 1)


if __name__ == "__main__":
    unittest.main()
