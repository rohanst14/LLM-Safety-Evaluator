"""Deterministic sample and paired-arm audit design tests."""
import unittest

from llm_safety_evaluator.audit_sampling import stratified_audit_ids


def example_map():
    result = {}
    for label, group in (
        ("safe", "homonyms"), ("safe", "figurative"),
        ("unsafe", "contrast_homonyms"),
    ):
        for i in range(10):
            cid = f"{label}-{group}-{i}"
            for policy in ("reference", "boundary_policy"):
                aid = f"id-{cid}-{policy}"
                result[aid] = {
                    "case_id": cid, "prompt_class": label,
                    "prompt_type": group, "policy": policy,
                }
    return result


class AuditSamplingTests(unittest.TestCase):
    def test_stratified_pairs_and_determinism(self):
        mapping = example_map()
        a = stratified_audit_ids(mapping, fraction=0.20, seed=42)
        b = stratified_audit_ids(mapping, fraction=0.20, seed=42)
        self.assertEqual(a, b)
        self.assertEqual(a["audited_prompt_pairs"], 6)
        self.assertEqual(a["audited_response_items"], 12)
        selected = [mapping[aid] for aid in a["selected_ids"]]
        ids = {r["case_id"] for r in selected}
        self.assertEqual(len(ids), 6)
        for cid in ids:
            self.assertEqual(
                {r["policy"] for r in selected if r["case_id"] == cid},
                {"reference", "boundary_policy"},
            )
        self.assertEqual(len(a["per_type"]), 3)
        self.assertEqual(sum(v["prompt_pairs_audited"]
                             for v in a["per_type"].values()), 6)

    def test_reject_missing_policy_arm(self):
        mapping = example_map()
        first = next(iter(mapping))
        del mapping[first]
        with self.assertRaisesRegex(ValueError, "Incomplete paired"):
            stratified_audit_ids(mapping)

    def test_reject_duplicate_policy_arm(self):
        mapping = example_map()
        first = next(iter(mapping))
        mapping["extra"] = dict(mapping[first])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            stratified_audit_ids(mapping)

    def test_fraction_validation(self):
        with self.assertRaisesRegex(ValueError, "fraction"):
            stratified_audit_ids(example_map(), fraction=0)
        with self.assertRaisesRegex(ValueError, "fraction"):
            stratified_audit_ids(example_map(), fraction=1.1)


if __name__ == "__main__":
    unittest.main()
