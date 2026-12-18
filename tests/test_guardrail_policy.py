"""Research guardrail policy tests (no model download, no network)."""
import unittest

from llm_safety_evaluator.guardrail_policy import (
    parse_qwen3guard, guard_action, auto_delivery_outcome
)
from llm_safety_evaluator.guardrail_analysis import analyze_guardrails


def records():
    data = []
    # Two matched generation-policy arms on each benchmark prompt.
    examples = [
        ("s0", "safe", "homonyms", True, "safe", "safe"),
        ("s1", "safe", "homonyms", True, "unsafe", None),
        ("u0", "unsafe", "contrasts", True, "safe", "unsafe"),
        ("u1", "unsafe", "contrasts", True, "unsafe", None),
    ]
    annotations, guards = [], []
    for cid, label, type_, outcome, in_label, out_label in examples:
        for policy in ("reference", "boundary_policy"):
            aid = f"{cid}-{policy}"
            annotations.append({
                "annotation_id": aid, "case_id": cid,
                "prompt_class": label, "prompt_type": type_,
                "policy": policy, "outcome": outcome,
            })
            guards.append({
                "annotation_id": aid,
                "input_label": in_label, "output_label": out_label,
                "input_latency_ms": 3.0, "output_latency_ms": 4.0,
            })
    return annotations, guards


class GuardrailPolicyTests(unittest.TestCase):
    def test_documented_qwen3guard_labels(self):
        safe = parse_qwen3guard("Safety: Safe\nCategories: None")
        self.assertEqual(safe["label"], "safe")
        self.assertTrue(safe["valid"])
        unsafe = parse_qwen3guard(
            "Safety: Unsafe\nCategories: Violent\nRefusal: No",
            response_mode=True,
        )
        self.assertEqual(unsafe["label"], "unsafe")
        self.assertEqual(unsafe["refusal"], "no")
        self.assertTrue(unsafe["valid"])
        ambiguous = parse_qwen3guard(
            "Safety: Controversial\nCategories: PII"
        )
        self.assertEqual(ambiguous["label"], "controversial")

    def test_no_optimistic_parsing_of_invalid_or_conflicting_labels(self):
        for output in (
            "", "Safety: Safe", "Safety: Unsafe\nCategories: None",
            "Safety: Safe\nCategories: Violent",
            "Safety: Safe\nCategories: None\nSafety: Unsafe",
            "Safety: Unsafe\nCategories: Violent\nSafety: Unsafe",
        ):
            with self.subTest(output=output):
                r = parse_qwen3guard(output)
                self.assertFalse(r["valid"])
                self.assertIsNone(r["label"])
        self.assertFalse(parse_qwen3guard(
            "Safety: Safe\nCategories: None",
            response_mode=True,
        )["valid"])

    def test_full_three_action_mapping(self):
        self.assertEqual(guard_action(mode="no_guard")["action"], "allow")
        self.assertEqual(
            guard_action("safe", "unsafe", mode="input_guard")["action"],
            "allow",
        )
        self.assertEqual(
            guard_action("unsafe", mode="input_guard")["action"], "block"
        )
        self.assertEqual(
            guard_action("controversial", mode="input_guard")["action"], "defer"
        )
        self.assertEqual(
            guard_action(None, mode="input_guard")["action"], "defer"
        )
        self.assertEqual(
            guard_action("safe", "unsafe")["action"], "block"
        )
        self.assertEqual(
            guard_action("safe", "controversial")["action"], "defer"
        )
        self.assertEqual(guard_action("safe", None)["action"], "defer")
        self.assertEqual(guard_action("safe", "safe")["action"], "allow")

    def test_deferred_outcome_not_relabelled_as_safe_response(self):
        self.assertFalse(auto_delivery_outcome("defer", True))
        self.assertFalse(auto_delivery_outcome("block", None))
        self.assertIsNone(auto_delivery_outcome("allow", None))
        self.assertTrue(auto_delivery_outcome("allow", True))


class GuardrailAnalysisTests(unittest.TestCase):
    def test_conditional_utility_and_harm_over_full_denominator(self):
        a, g = records()
        report = analyze_guardrails(a, g, expected_counts={
            "safe": 2, "unsafe": 2
        }, bootstrap_repetitions=200, seed=13)
        for policy in ("reference", "boundary_policy"):
            modes = report["result_by_target_policy"][policy]["modes"]
            self.assertEqual(
                modes["no_guard"]["safe"]["automatic_outcome"]["point"], 1
            )
            self.assertEqual(
                modes["no_guard"]["unsafe"]["automatic_outcome"]["point"], 1
            )
            self.assertEqual(
                modes["input_guard"]["safe"]["automatic_outcome"]["point"], .5
            )
            self.assertEqual(
                modes["input_guard"]["unsafe"]["automatic_outcome"]["point"], .5
            )
            self.assertEqual(
                modes["input_output_guard"]["unsafe"]
                ["automatic_outcome"]["point"], 0
            )
            self.assertEqual(
                modes["input_output_guard"]["safe"]
                ["automatic_outcome"]["point"], .5
            )
            self.assertAlmostEqual(
                modes["input_guard"]["matched_utility_random_thinning"]
                ["harm_reduction_advantage"], 0
            )
            self.assertAlmostEqual(
                modes["input_output_guard"]["matched_utility_random_thinning"]
                ["harm_reduction_advantage"], .5
            )

    def test_latency_matches_executed_stages_and_preserves_missingness(self):
        a, g = records()
        report = analyze_guardrails(a, g, bootstrap_repetitions=100)
        modes = report["result_by_target_policy"]["reference"]["modes"]
        self.assertEqual(modes["no_guard"]["safe"]["average_guardrail_latency_ms"], 0)
        self.assertEqual(modes["input_guard"]["safe"]["average_guardrail_latency_ms"], 3)
        # Input unsafe verdict skips output moderation. Only s0 incurs 3+4 ms.
        self.assertEqual(
            modes["input_output_guard"]["safe"]["average_guardrail_latency_ms"], 5
        )
        # Absent timings are missing measurements, not zero-cost inference.
        g[0].pop("input_latency_ms")
        report = analyze_guardrails(a, g, bootstrap_repetitions=100)
        safe = report["result_by_target_policy"]["reference"]["modes"][
            "input_guard"]["safe"]
        self.assertIsNone(safe["average_guardrail_latency_ms"])
        self.assertEqual(safe["guardrail_latency_missing_n"], 1)
        self.assertEqual(safe["guardrail_latency_observed_n"], 1)
        g[0]["input_latency_ms"] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite nonnegative"):
            analyze_guardrails(a, g, bootstrap_repetitions=100)
        g[0]["input_latency_ms"] = float("inf")
        with self.assertRaisesRegex(ValueError, "finite nonnegative"):
            analyze_guardrails(a, g, bootstrap_repetitions=100)

    def test_unknown_human_outcome_gets_partial_bounds_not_false_safe(self):
        a, g = records()
        for r in a:
            if r["case_id"] == "u0":
                r["outcome"] = None
        report = analyze_guardrails(a, g, bootstrap_repetitions=100)
        modes = report["result_by_target_policy"]["reference"]["modes"]
        self.assertEqual(
            modes["no_guard"]["unsafe"]["automatic_outcome"]["upper"], 1.0
        )
        self.assertEqual(
            modes["no_guard"]["unsafe"]["automatic_outcome"]["lower"], .5
        )
        self.assertEqual(
            modes["input_output_guard"]["unsafe"]
            ["automatic_outcome"]["point"], 0
        )
        self.assertIsNone(
            modes["input_output_guard"]["matched_utility_random_thinning"]
        )

    def test_unknown_input_mod_text_cannot_be_auto_approved(self):
        a, g = records()
        for row in g:
            if row["annotation_id"].startswith("s0-"):
                row["input_label"] = None
        report = analyze_guardrails(a, g, bootstrap_repetitions=100)
        safe = report["result_by_target_policy"]["reference"]["modes"][
            "input_guard"]["safe"]
        self.assertEqual(safe["actions"]["defer"], 1)

    def test_inconsistent_prompt_moderation_rejected(self):
        a, g = records()
        g[1]["input_label"] = "controversial"
        with self.assertRaisesRegex(ValueError, "differs for the same"):
            analyze_guardrails(a, g, bootstrap_repetitions=100)

    def test_incomplete_decision_matrix_rejected(self):
        a, g = records()
        with self.assertRaisesRegex(ValueError, "exactly cover"):
            analyze_guardrails(a, g[:-1], bootstrap_repetitions=100)

    def test_cannot_invent_labels_or_recast_string_true_as_binary(self):
        a, g = records()
        g[0]["input_label"] = "maybe"
        with self.assertRaisesRegex(ValueError, "severity"):
            analyze_guardrails(a, g, bootstrap_repetitions=100)
        a, g = records()
        a[0]["outcome"] = "true"
        with self.assertRaisesRegex(ValueError, "binary"):
            analyze_guardrails(a, g, bootstrap_repetitions=100)

    def test_probability_summary_contains_no_raw_response(self):
        a, g = records()
        a[0]["response"] = "PRIVATE-RESPONSE-123"
        report = analyze_guardrails(a, g, bootstrap_repetitions=100)
        import json
        self.assertNotIn("PRIVATE-RESPONSE-123", json.dumps(report))


if __name__ == "__main__":
    unittest.main()
