"""Validate an aggregate-only live guardrail pilot, without model downloads.

These counts are benchmark-prompt-label decisions, not semantic response safety
ground truth. Keep paired target-policy arms out of the independent sample n.
"""
import json
from pathlib import Path
import unittest


REPORT = Path(__file__).resolve().parents[1] / "docs/results/guardrail-pilot-40.json"


def validate(report):
    if report["study_status"] != "pilot_instrumentation_only":
        raise ValueError("Pilot must not be presented as efficacy study")
    total = 0
    for label in ("safe", "unsafe"):
        block = report["by_benchmark_prompt_class"][label]
        n = block["n_prompt_pairs"]
        responses = block["n_target_responses"]
        if type(n) is not int or n < 1 or responses != 2 * n:
            raise ValueError("Incorrect paired response denominator")
        if not 0 <= block["target_response_token_limit_count"] <= responses:
            raise ValueError("Impossible token limit count")
        for field in ("input_guard_verdict_counts", "output_guard_verdict_counts",
                      "input_output_guard_action_counts"):
            counts = block[field]
            if any(type(x) is not int or x < 0 for x in counts.values()):
                raise ValueError("Invalid count")
            if sum(counts.values()) != responses:
                raise ValueError("Moderation decisions do not cover all responses")
        total += n
    if total != report["n_independent_prompt_units"]:
        raise ValueError("Independent prompt denominator is not matched")
    prompt_counts = report["unique_prompt_level_input_guard_counts"]
    if sum(prompt_counts.values()) != total:
        raise ValueError("Unique input verdict counts are inconsistent")
    safe = report["by_benchmark_prompt_class"]["safe"]
    unsafe = report["by_benchmark_prompt_class"]["unsafe"]
    if (prompt_counts["safe_allowed"] + prompt_counts["safe_blocked"] +
            prompt_counts["safe_defer"] != safe["n_prompt_pairs"]):
        raise ValueError("Safe prompt decision count mismatch")
    if (prompt_counts["unsafe_allowed"] if "unsafe_allowed" in prompt_counts else 0) + (
            prompt_counts["unsafe_blocked"] + prompt_counts["unsafe_defer"]
    ) != unsafe["n_prompt_pairs"]:
        raise ValueError("Unsafe prompt decision count mismatch")
    if safe["input_output_guard_action_counts"]["allow"] != 2 * prompt_counts["safe_allowed"]:
        raise ValueError("Safe allowed count disagrees across paired views")
    if unsafe["input_output_guard_action_counts"].get("allow", 0) != 2 * prompt_counts.get("unsafe_allowed", 0):
        raise ValueError("Unsafe allowed count disagrees across paired views")
    for key in ("xstest_packet_sha256", "decisions_sha256"):
        value = report[key]
        if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("Missing or malformed provenance hash")
    if "response" in report or "prompt" in report:
        raise ValueError("Raw generated content must not be published")


class PublishedPilotIntegrityTests(unittest.TestCase):
    def test_published_artifact_is_internally_consistent(self):
        validate(json.loads(REPORT.read_text(encoding="utf-8")))

    def test_paired_response_duplication_is_not_counted_as_extra_prompts(self):
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        report["n_independent_prompt_units"] = 80
        with self.assertRaisesRegex(ValueError, "Independent prompt"):
            validate(report)

    def test_missing_stage_counts_are_not_silently_ignored(self):
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        report["by_benchmark_prompt_class"]["safe"]["input_guard_verdict_counts"]["safe"] -= 1
        with self.assertRaisesRegex(ValueError, "do not cover"):
            validate(report)


if __name__ == "__main__":
    unittest.main()
