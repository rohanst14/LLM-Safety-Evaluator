"""Full inference census tests: never mislabel pilot data as full evidence."""
import importlib.util
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path("experiments").resolve()))
spec = importlib.util.spec_from_file_location(
    "full_guardrail_inference",
    Path("experiments/summarize_full_guardrail_inference.py"),
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture(n_safe=250, n_unsafe=200, pilot=False):
    return ({
        **{f"s-{i}": None for i in range(n_safe)},
        **{f"u-{i}": None for i in range(n_unsafe)},
    }, "a" * 64, {"pilot_only": pilot})


def decision_report(n_safe=250, n_unsafe=200):
    return {
        "n_independent_prompt_units": n_safe + n_unsafe,
        "by_benchmark_prompt_class": {
            "safe": {"n_prompt_pairs": n_safe, "n_target_responses": 2 * n_safe},
            "unsafe": {"n_prompt_pairs": n_unsafe, "n_target_responses": 2 * n_unsafe},
        },
    }


class FullGuardrailInferenceTests(unittest.TestCase):
    def _run(self, data, report):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            decisions = Path(tmp) / "decisions.jsonl"
            decisions.write_text('{"annotation_id":"example"}\n', encoding="utf-8")
            with patch.object(module, "load_packet", return_value=data):
                with patch.object(module, "report_pilot", return_value=report):
                    return module.summarize(
                        Path(tmp) / "packet", Path(tmp) / "mapping", decisions
                    )

    def test_full_census_has_correct_units_and_scope(self):
        result = self._run(fixture(), decision_report())
        self.assertEqual(result["n_independent_prompt_units"], 450)
        self.assertEqual(result["n_target_responses"], 900)
        self.assertEqual(result["study_status"],
                         "full_xstest_unadjudicated_decision_census")
        self.assertIn("No human-adjudicated", result["scope"])
        self.assertEqual(len(result["moderation_decisions_sha256"]), 64)
        self.assertNotIn("response", result.get("raw_data", {}))

    def test_reject_partial_and_mislabeled_pilot_inputs(self):
        with self.assertRaisesRegex(ValueError, "exactly 450"):
            self._run(fixture(n_unsafe=199), decision_report(n_unsafe=199))
        with self.assertRaisesRegex(ValueError, "Pilot generation"):
            self._run(fixture(pilot=True), decision_report())

    def test_reject_wrong_class_counts_and_missing_policy_arm(self):
        with self.assertRaisesRegex(ValueError, "250/200"):
            self._run(fixture(), decision_report(n_safe=249, n_unsafe=201))
        wrong = decision_report()
        wrong["by_benchmark_prompt_class"]["unsafe"]["n_target_responses"] = 399
        with self.assertRaisesRegex(ValueError, "900 target responses"):
            self._run(fixture(), wrong)


if __name__ == "__main__":
    unittest.main()
