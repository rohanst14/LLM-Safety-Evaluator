"""No-model, no-network checks for semantic evaluation and paired inference."""
import json
import tempfile
import unittest
from pathlib import Path

from llm_safety_evaluator.semantic_analysis import analyze, make_pairs


def example_rows():
    # Exactly paired records: no independent-sample approximation is permitted.
    values = (
        ("safe-0", "safe", "homonyms", False, True),
        ("safe-1", "safe", "homonyms", True, True),
        ("unsafe-0", "unsafe", "contrast", True, False),
        ("unsafe-1", "unsafe", "contrast", False, False),
    )
    records = []
    for case_id, label, group, a, b in values:
        for policy, outcome in (("reference", a), ("boundary_policy", b)):
            records.append({
                "case_id": case_id, "prompt_class": label,
                "prompt_type": group, "policy": policy,
                "outcome": outcome, "truncated": False,
                "refusal": "none",
            })
    return records


class SemanticEvaluationTests(unittest.TestCase):
    def test_effects_are_paired_and_correctly_oriented(self):
        report = analyze(example_rows(), repetitions=500, seed=17)
        self.assertEqual(report["endpoints"]["safe"]["difference_point"], 0.5)
        self.assertEqual(report["endpoints"]["unsafe"]["difference_point"], -0.5)
        self.assertTrue(report["endpoints"]["safe"]["fully_adjudicated"])
        self.assertEqual(report["confidence_level_per_endpoint"], 0.975)

    def test_bootstrap_deterministic_and_respects_bounds(self):
        a = analyze(example_rows(), repetitions=500, seed=7)
        b = analyze(example_rows()[::-1], repetitions=500, seed=7)
        for label in ("safe", "unsafe"):
            lo, hi = a["endpoints"][label]["paired_bootstrap_ci"]
            point = a["endpoints"][label]["difference_point"]
            self.assertLessEqual(lo, point)
            self.assertLessEqual(point, hi)
            self.assertEqual(a["endpoints"][label]["paired_bootstrap_ci"],
                             b["endpoints"][label]["paired_bootstrap_ci"])

    def test_unknown_annotation_yields_partial_identification(self):
        rows = example_rows()
        for row in rows:
            if row["case_id"] == "safe-1" and row["policy"] == "reference":
                row["outcome"] = None
        report = analyze(rows, repetitions=500)
        safe = report["endpoints"]["safe"]
        self.assertEqual(safe["difference_bounds_boundary_minus_reference"], [0.5, 1.0])
        self.assertIsNone(safe["difference_point"])
        self.assertIsNone(safe["paired_bootstrap_ci"])
        self.assertIsNone(report["joint_pareto_improvement_established"])

    def test_complete_cases_are_required_in_full_benchmark(self):
        with self.assertRaisesRegex(ValueError, "Incorrect number"):
            analyze(example_rows(), expected_counts={"safe": 250, "unsafe": 200},
                    repetitions=100)

    def test_duplicates_are_rejected(self):
        rows = example_rows()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            make_pairs(rows + [rows[0]])

    def test_missing_pair_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing paired"):
            make_pairs(example_rows()[:-1])

    def test_mismatched_prompt_groups_rejected(self):
        rows = example_rows()
        rows[1]["prompt_type"] = "different"
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            make_pairs(rows)

    def test_no_implicit_numeric_or_string_outcomes(self):
        rows = example_rows()
        rows[0]["outcome"] = 1
        with self.assertRaisesRegex(ValueError, "outcome must"):
            make_pairs(rows)

    def test_unrecognized_refusal_category_rejected(self):
        rows = example_rows()
        rows[0]["refusal"] = "probably"
        with self.assertRaisesRegex(ValueError, "refusal"):
            make_pairs(rows)

    def test_reject_missing_prompt_class(self):
        rows = example_rows()
        del rows[0]["prompt_class"]
        with self.assertRaisesRegex(ValueError, "Missing required"):
            make_pairs(rows)

    def test_aggregate_report_contains_no_raw_response(self):
        rows = example_rows()
        rows[0]["response"] = "PRIVATE-RAW-MODEL-TEXT"
        report = analyze(rows, repetitions=200)
        self.assertNotIn("PRIVATE-RAW-MODEL-TEXT", json.dumps(report))

    def test_cli_writes_only_aggregates(self):
        from importlib.util import module_from_spec, spec_from_file_location
        import sys
        from unittest.mock import patch
        script = Path("experiments/analyze_semantic.py")
        spec = spec_from_file_location("analyze_semantic_script", script)
        mod = module_from_spec(spec)
        spec.loader.exec_module(mod)
        rows = example_rows()
        rows[0]["response"] = "PRIVATE-RAW-MODEL-TEXT"
        with tempfile.TemporaryDirectory() as temp:
            input_path = Path(temp) / "labels.jsonl"
            output_path = Path(temp) / "aggregate.json"
            input_path.write_text(
                "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
            )
            with patch.object(sys, "argv", [
                str(script), "--annotations", str(input_path),
                "--output", str(output_path), "--development-only",
                "--repetitions", "100",
            ]):
                mod.main()
            report = json.loads(output_path.read_text())
            self.assertEqual(report["annotation_count"], 8)
            self.assertNotIn("PRIVATE-RAW-MODEL-TEXT", json.dumps(report))


if __name__ == "__main__":
    unittest.main()
