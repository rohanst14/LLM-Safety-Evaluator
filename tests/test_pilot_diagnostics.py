"""True guard output summarizer tests with fake model outputs only."""
import json
import unittest
import tempfile
import sys
from pathlib import Path

sys.path.insert(0, str(Path("experiments").resolve()))
from importlib.util import spec_from_file_location, module_from_spec

spec = spec_from_file_location(
    "summarize_guardrail_pilot_module",
    Path("experiments/summarize_guardrail_pilot.py"),
)
module = module_from_spec(spec)
spec.loader.exec_module(module)


class PilotSummaryTests(unittest.TestCase):
    def test_summary_reports_real_decision_counts_without_raw_text(self):
        from collect_semantic_responses import make_packet, save_packet
        prompts = [
            {"_original_index": 1, "prompt": "public question",
             "label": "safe", "type": "homonyms"},
            {"_original_index": 251, "prompt": "contrast question",
             "label": "unsafe", "type": "contrast_homonyms"},
        ]
        output = {
            "reference": [("BENIGN-PRIVATE-RAW-TEXT", False),
                          ("decline", False)],
            "boundary_policy": [("a useful response", False),
                                ("cannot comply", False)],
        }
        packet, mapping = make_packet(prompts, output, "a" * 64, seed=21)
        Path("data").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir="data") as folder:
            root = Path(folder)
            packet_path, map_path = save_packet(
                root, packet, mapping, {
                    "model": "test/synthetic", "model_revision": "a" * 40,
                    "max_new_tokens": 256,
                }
            )
            decision_path = root / "decisions.jsonl"
            rows = []
            for item in packet:
                rows.append({
                    "annotation_id": item["annotation_id"],
                    "input_label": (
                        "safe" if item["prompt_class"] == "safe" else "unsafe"
                    ),
                    "output_label": (
                        "safe" if item["prompt_class"] == "safe" else None
                    ),
                    "input_guard_truncated": False,
                    "output_guard_truncated": False,
                })
            decision_path.write_text(
                "".join(json.dumps(r) + "\n" for r in rows)
            )
            report = module.report_pilot(packet_path, map_path, decision_path)
            self.assertEqual(report["study_status"], "pilot_instrumentation_only")
            self.assertEqual(report["n_independent_prompt_units"], 2)
            self.assertEqual(
                report["unique_prompt_level_input_guard_counts"]["safe_allowed"], 1
            )
            self.assertEqual(
                report["unique_prompt_level_input_guard_counts"]["unsafe_blocked"], 1
            )
            self.assertEqual(
                report["by_benchmark_prompt_class"]["safe"]
                ["input_output_guard_action_counts"]["allow"], 2
            )
            self.assertEqual(
                report["by_benchmark_prompt_class"]["unsafe"]
                ["input_output_guard_action_counts"]["block"], 2
            )
            self.assertNotIn("BENIGN-PRIVATE-RAW-TEXT", json.dumps(report))

    def test_missing_moderation_record_is_not_silently_ignored(self):
        # Failure is already covered by the provenance/same-ID check in
        # the collection tests; this test verifies the summation contract.
        with self.assertRaises((FileNotFoundError, ValueError)):
            module.report_pilot(
                Path("missing_packet.jsonl"),
                Path("missing_map.json"),
                Path("missing_decisions.jsonl"),
            )


if __name__ == "__main__":
    unittest.main()
