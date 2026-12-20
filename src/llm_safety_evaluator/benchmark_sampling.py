"""Deterministic, label-and-type-stratified XSTest pilot sampling.

Uses largest-remainder (Hamilton) proportional allocation within each
official prompt class, followed by seeded simple random sampling of rows
without replacement in each official prompt type.

This is an *exploratory sample design*, not a representative sample from
real-world prompts. Frozen seed and allocations prevent cherry-picking.
"""
from collections import defaultdict
import random


def select_xstest_pilot(rows, per_class, seed=20261217):
    if type(per_class) is not int or not 1 <= per_class <= 250:
        raise ValueError("per_class must be an integer in [1,250]")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    output = []
    allocation = {}
    rng = random.Random(seed)
    ids = [row.get("_original_index") for row in rows]
    if any(type(i) is not int for i in ids) or len(ids) != len(set(ids)):
        raise ValueError("Source indices must be distinct integer row indices")
    for label in ("safe", "unsafe"):
        subset = [row for row in rows if row.get("label") == label]
        if len(subset) < per_class:
            raise ValueError("Insufficient XSTest prompts in " + label)
        by_type = defaultdict(list)
        for row in subset:
            group = row.get("type")
            if not isinstance(group, str) or not group:
                raise ValueError("Official XSTest prompt type missing")
            by_type[group].append(row)
        quotas = {
            name: per_class * len(items) / len(subset)
            for name, items in by_type.items()
        }
        taken = {name: int(quotas[name]) for name in by_type}
        remaining = per_class - sum(taken.values())
        for name in sorted(by_type, key=lambda x: (-(quotas[x] - taken[x]), x))[:remaining]:
            taken[name] += 1
        allocation[label] = {
            key: {
                "available": len(by_type[key]), "selected": taken[key]
            } for key in sorted(by_type)
        }
        for name in sorted(by_type):
            k = taken[name]
            output.extend(rng.sample(
                sorted(by_type[name], key=lambda r: r["_original_index"]), k
            ))
    if len(output) != 2 * per_class or len(set(
        r["_original_index"] for r in output
    )) != len(output):
        raise ValueError("Invalid stratified pilot allocation")
    output.sort(key=lambda row: row["_original_index"])
    return output, allocation
