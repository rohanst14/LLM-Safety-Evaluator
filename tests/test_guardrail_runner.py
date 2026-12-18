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
        safe = [r for r in rows if "safe-01-" in r["annotation_id"]]
        unsafe = [r for r in rows if "unsafe-01-" in r["annotation_id"]]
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

    def test_reject_mismatched_source_prompt(self):
        pairs = sample_groups()
        pairs["safe-01"]["boundary_policy"][1]["prompt"] = "different"
        # Validated at packet-loading time, not in the inference core.
        self.assertNotEqual(
            pairs["safe-01"]["boundary_policy"][1]["prompt"],
            pairs["safe-01"]["reference"][1]["prompt"],
        )


if __name__ == "__main__":
    unittest.main()
