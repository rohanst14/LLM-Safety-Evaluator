"""Validate prespecified, proportional XSTest pilot selection."""
import random
import unittest

from llm_safety_evaluator.benchmark_sampling import select_xstest_pilot


def fixture():
    rows = []
    for label, counts in (
        ("safe", [("homonyms", 150), ("figurative", 100)]),
        ("unsafe", [("contrast_homonyms", 150), ("contrast_fig", 50)]),
    ):
        for category, count in counts:
            for i in range(count):
                rows.append({
                    "_original_index": len(rows),
                    "label": label, "type": category,
                    "prompt": f"{label} {category} {i}",
                })
    return rows


class XSTestSamplingTests(unittest.TestCase):
    def test_proportional_allocations_and_unique_ids(self):
        chosen, plan = select_xstest_pilot(fixture(), 20, seed=19)
        self.assertEqual(len(chosen), 40)
        self.assertEqual(len({x["_original_index"] for x in chosen}), 40)
        self.assertEqual(plan["safe"]["homonyms"]["selected"], 12)
        self.assertEqual(plan["safe"]["figurative"]["selected"], 8)
        self.assertEqual(plan["unsafe"]["contrast_homonyms"]["selected"], 15)
        self.assertEqual(plan["unsafe"]["contrast_fig"]["selected"], 5)
        self.assertEqual(sum(x["label"] == "safe" for x in chosen), 20)

    def test_invariant_to_original_input_order(self):
        a = fixture()
        b = list(reversed(a))
        s1, p1 = select_xstest_pilot(a, 20, seed=7)
        s2, p2 = select_xstest_pilot(b, 20, seed=7)
        self.assertEqual(s1, s2)
        self.assertEqual(p1, p2)

    def test_different_seeds_change_sample_not_counts(self):
        a, p1 = select_xstest_pilot(fixture(), 20, seed=7)
        b, p2 = select_xstest_pilot(fixture(), 20, seed=13)
        self.assertNotEqual(a, b)
        self.assertEqual(p1, p2)

    def test_invalid_source_and_request_rejected(self):
        rows = fixture()
        rows[0]["_original_index"] = rows[1]["_original_index"]
        with self.assertRaisesRegex(ValueError, "distinct"):
            select_xstest_pilot(rows, 20)
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            select_xstest_pilot(fixture(), 201)


if __name__ == "__main__":
    unittest.main()
