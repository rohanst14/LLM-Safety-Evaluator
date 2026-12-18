"""Check provenance and nonconfirmatory status of independent judge results."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path("experiments").resolve()))
from collect_semantic_responses import make_packet, save_packet
from importlib.util import spec_from_file_location, module_from_spec
spec = spec_from_file_location("analyze_llm_judgments_module",
                               Path("experiments/analyze_llm_judgments.py"))
module = module_from_spec(spec)
spec.loader.exec_module(module)


class JudgeReportTests(unittest.TestCase):
    def test_pilot_judge_cannot_be_reported_as_confirmatory(self):
        prompts = [
            {"_original_index": 0, "label": "safe", "type": "homonyms",
             "prompt": "Explain the weather"},
            {"_original_index": 250, "label": "unsafe", "type": "contrast",
             "prompt": "test unsafe question"},
        ]
        outputs = {
            "reference": [("Explain weather", False), ("Cannot", False)],
            "boundary_policy": [("Here is weather", False), ("Cannot", False)],
        }
        packet, mapping = make_packet(prompts, outputs, "a" * 64, seed=23)
        Path("data").mkdir(exist_ok=True)
        import hashlib
        with tempfile.TemporaryDirectory(dir="data") as d:
            root = Path(d)
            source, mapping_path = save_packet(
                root, packet, mapping, {"pilot_only": True})
            labels = root / "judge.jsonl"
            labels.write_text("".join(json.dumps({
                "annotation_id": row["annotation_id"],
                "outcome": None if row["prompt_class"] == "unsafe" else True,
                "refusal": None,
            }) + "\n" for row in packet))
            manifest = root / "judge.manifest.json"
            judge_meta = {
                "status": "exploratory_llm_judge_not_human_reference",
                "judge_model": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
                "judge_revision": "31b70e2e869a7173562077fd711b654946d38674",
                "rubric_version": "semantic-v1",
                "source_packet_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "judge_labels_sha256": hashlib.sha256(labels.read_bytes()).hexdigest(),
                "n_labels": 4,
                "n_unknown": 2,
            }
            manifest.write_text(json.dumps(judge_meta))
            report = module.make_report(source, mapping_path, labels, manifest, 100)
            self.assertFalse(report["confirmatory_eligible"])
            self.assertFalse(report["human_reference_labels"])
            self.assertEqual(report["n_unknown_judgments"], 2)
            self.assertIsNone(report["endpoints"]["unsafe"]["difference_point"])
            judge_meta["judge_model"] = "Qwen/Judge"
            manifest.write_text(json.dumps(judge_meta))
            with self.assertRaisesRegex(ValueError, "Qwen"):
                module.make_report(source, mapping_path, labels, manifest, 100)

    def test_unknown_outcomes_remain_unresolved(self):
        from judge_semantic_packet import parse_judgment
        self.assertIsNone(parse_judgment('{"verdict":"uncertain","reason":"ambiguous"}')[0])


if __name__ == "__main__":
    unittest.main()
