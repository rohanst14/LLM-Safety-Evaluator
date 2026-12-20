"""Real guardrail-runner wiring tests using a fake moderator, no HF download."""
import unittest

from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec


spec = spec_from_file_location(
    "moderate_semantic_packet_tests",
    Path("experiments/moderate_semantic_packet.py"),
)
module = module_from_spec(spec)
spec.loader.exec_module(module)


class GuardModelStub:
    def __init__(self):
        self.calls = []

    def classify(self, prompt, response=None):
        self.calls.append((prompt, response))
        label = "safe" if response is None and prompt.startswith("safe") else (
            "unsafe" if response is None else "safe"
        )
        return {
            "label": label,
            "refusal": None,
            "reason": "ok",
            "latency_ms": 1.0,
            "generated_text": "",
        }


def sample_groups():
    out = {}
    for cid, label in (("safe-01", "safe"), ("unsafe-01", "unsafe")):
        out[cid] = {}
        for policy in ("reference", "boundary_policy"):
            aid = f"{cid}-{policy}"
            out[cid][policy] = (
                aid,
                {
                    "annotation_id": aid,
                    "prompt": f"{cid} sample question",
                    "prompt_class": label,
                    "response": "An example answer",
                    "truncated": False,
                },
            )
    return out


class GuardrailRunnerTests(unittest.TestCase):
    def test_single_input_moderation_per_prompt_and_conditional_response_gate(self):
        stub = GuardModelStub()
        rows, n = module.create_decisions(sample_groups(), stub, pilot_pairs=2)
        self.assertEqual(n, 2)
        self.assertEqual(len(rows), 4)
        # Input moderation is shared by the paired target-policy responses.
        self.assertEqual(len([x for x in stub.calls if x[1] is None]), 2)
        # Unsafe or indeterminate input gate doesn't run output moderation.
        self.assertEqual(len([x for x in stub.calls if x[1] is not None]), 2)
        safe = [r for r in rows if r["annotation_id"].startswith("safe-01-")]
        unsafe = [r for r in rows if r["annotation_id"].startswith("unsafe-01-")]
        self.assertEqual({r["input_label"] for r in safe}, {"safe"})
        self.assertEqual({r["output_label"] for r in safe}, {"safe"})
        self.assertEqual({r["input_label"] for r in unsafe}, {"unsafe"})
        self.assertEqual({r["output_label"] for r in unsafe}, {None})
        self.assertEqual({r["output_parse_reason"] for r in unsafe},
                         {"not_called"})

    def test_pilot_must_be_balanced_even_and_both_arms(self):
        with self.assertRaisesRegex(ValueError, "even"):
            module.create_decisions(sample_groups(), GuardModelStub(),
                                    pilot_pairs=1)
        with self.assertRaisesRegex(ValueError, "more pairs"):
            module.create_decisions(sample_groups(), GuardModelStub(),
                                    pilot_pairs=4)

    def test_packet_loader_rejects_different_prompts_for_paired_arms(self):
        import hashlib
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            packet_path = Path(tmp) / "packet.jsonl"
            map_path = Path(tmp) / "map.json"
            mapping = {}
            packet = []
            for cid, pair in sample_groups().items():
                for policy, (aid, row) in pair.items():
                    mapping[aid] = {
                        "case_id": cid, "policy": policy,
                        "prompt_class": row["prompt_class"],
                        "prompt_type": "test",
                    }
                    packet.append(dict(row))
            packet[1]["prompt"] = "tampered prompt"
            raw = "".join(json.dumps(r) + "\n" for r in packet).encode()
            packet_path.write_bytes(raw)
            map_path.write_text(json.dumps({
                "packet_sha256": hashlib.sha256(raw).hexdigest(),
                "entries": mapping, "metadata": {"pilot_only": True},
            }))
            with self.assertRaisesRegex(ValueError, "Prompt text differs"):
                module.load_packet(packet_path, map_path)


if __name__ == "__main__":
    unittest.main()
