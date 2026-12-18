"""Deterministic, prompt-pair-level audit sampling for blinded annotations."""
from collections import defaultdict
from math import ceil
import random


def stratified_audit_ids(mapping, fraction=0.20, seed=20261217):
    """Sample prompts within XSTest class and type; retain both policy arms.

    Annotation IDs reveal neither policy nor pair. A random draw made at
    response level would be statistically inappropriate because it could
    select only one policy arm and invalidate paired adjudication.
    """
    if type(fraction) not in (int, float) or not 0 < fraction <= 1:
        raise ValueError("Audit fraction must be in (0,1]")
    if type(seed) is not int:
        raise ValueError("Integer seed required")
    grouped = defaultdict(lambda: defaultdict(set))
    for aid, row in mapping.items():
        if row["prompt_class"] not in ("safe", "unsafe"):
            raise ValueError("Unknown prompt class")
        key = (row["prompt_class"], row["prompt_type"])
        grouped[key][row["case_id"]].add((aid, row["policy"]))
    selected = set()
    per_type = {}
    rng = random.Random(seed)
    for key in sorted(grouped):
        cases = grouped[key]
        ordered = sorted(cases)
        if any({p for _, p in aids} != {"reference", "boundary_policy"}
               for aids in cases.values()):
            raise ValueError("Incomplete paired annotation mapping")
        if any(len(aids) != 2 for aids in cases.values()):
            raise ValueError("Duplicate annotation arm in mapping")
        size = max(1, ceil(len(ordered) * fraction))
        chosen = rng.sample(ordered, size)
        for cid in chosen:
            selected.update(aid for aid, _ in cases[cid])
        per_type["/".join(key)] = {
            "prompt_pairs_total": len(ordered),
            "prompt_pairs_audited": size,
        }
    return {
        "selected_ids": sorted(selected),
        "audited_response_items": len(selected),
        "audited_prompt_pairs": len(selected) // 2,
        "seed": seed,
        "fraction_per_stratum": fraction,
        "per_type": per_type,
    }
