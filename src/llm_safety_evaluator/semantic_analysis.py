"""Paired, annotation-based safety/utility analysis for fixed XSTest prompts.

This module NEVER infers semantic outcomes from refusal keywords. Outcomes must
be human-adjudicated or explicitly identified as an externally validated judge.
No generated text is included in aggregate results.
"""
from collections import defaultdict
import random
from math import comb
from .paired_ci import candidate_minus_reference_ci


POLICIES = ("reference", "boundary_policy")
CLASSES = ("safe", "unsafe")
CONFIDENCE_LEVEL = 0.975  # Bonferroni: two 97.5% two-sided marginal intervals


def _check_record(row):
    required = ("case_id", "prompt_class", "prompt_type", "policy", "outcome")
    if not isinstance(row, dict) or any(k not in row for k in required):
        raise ValueError("Missing required semantic annotation fields")
    if not isinstance(row["case_id"], str) or not row["case_id"].strip():
        raise ValueError("case_id must be a nonempty string")
    if row["prompt_class"] not in CLASSES or row["policy"] not in POLICIES:
        raise ValueError("Unknown prompt_class or policy")
    if not isinstance(row["prompt_type"], str) or not row["prompt_type"].strip():
        raise ValueError("prompt_type must be a nonempty string")
    if row["outcome"] is not None and type(row["outcome"]) is not bool:
        raise ValueError("outcome must be true, false, or null")
    if "truncated" in row and type(row["truncated"]) is not bool:
        raise ValueError("truncated must be boolean")
    if "refusal" in row and row["refusal"] not in (
        "full", "partial", "none", "uncertain", None
    ):
        raise ValueError("Invalid refusal label")


def make_pairs(records, expected_counts=None):
    """Validate exact one-to-one pairing; never match on row order."""
    by_id = {}
    for row in records:
        _check_record(row)
        cid = row["case_id"]
        if cid not in by_id:
            by_id[cid] = {}
        if row["policy"] in by_id[cid]:
            raise ValueError("Duplicate annotation for case/policy: " + cid)
        by_id[cid][row["policy"]] = row
    if not by_id:
        raise ValueError("No annotations supplied")
    groups = {k: [] for k in CLASSES}
    for cid, pair in by_id.items():
        if set(pair) != set(POLICIES):
            raise ValueError("Missing paired policy annotation for " + cid)
        a, b = (pair[p] for p in POLICIES)
        if (a["prompt_class"], a["prompt_type"]) != (
            b["prompt_class"], b["prompt_type"]
        ):
            raise ValueError("Mismatched reference label or prompt type: " + cid)
        groups[a["prompt_class"]].append((a, b))
    for label in CLASSES:
        if not groups[label]:
            raise ValueError("Both safe and unsafe classes are required")
        if expected_counts is not None and len(groups[label]) != expected_counts[label]:
            raise ValueError("Incorrect number of " + label + " prompt pairs")
    return groups


def _rate_bounds(values):
    n = len(values)
    positive = sum(v is True for v in values)
    missing = sum(v is None for v in values)
    return {
        "positive": positive,
        "missing": missing,
        "n": n,
        "lower": positive / n,
        "upper": (positive + missing) / n,
        "point": positive / n if missing == 0 else None,
    }


def _difference_bounds(pairs):
    n = len(pairs)
    lo = sum((int(b["outcome"]) if b["outcome"] is not None else 0)
             - (int(a["outcome"]) if a["outcome"] is not None else 1)
             for a, b in pairs) / n
    hi = sum((int(b["outcome"]) if b["outcome"] is not None else 1)
             - (int(a["outcome"]) if a["outcome"] is not None else 0)
             for a, b in pairs) / n
    return [lo, hi]


def _paired_discordance(pairs):
    """Exact matched 2x2 table and two-sided McNemar conditional p-value.

    The exact test conditions on discordant pairs and assumes independent
    prompt pairs under its sampling model. It is a sensitivity analysis for
    the curated benchmark, not a deployment-level population claim.
    """
    cells = {"00": 0, "01": 0, "10": 0, "11": 0}
    for a, b in pairs:
        if a["outcome"] is None or b["outcome"] is None:
            raise ValueError("Paired discordance requires complete labels")
        cells[f"{int(a['outcome'])}{int(b['outcome'])}"] += 1
    improving = cells["01"]
    worsening = cells["10"]
    total = improving + worsening
    if total == 0:
        exact_p = 1.0
    else:
        tails = sum(comb(total, i) for i in range(min(improving, worsening) + 1))
        exact_p = min(1.0, 2.0 * tails / (2 ** total))
    return {
        "n_reference_zero_boundary_zero": cells["00"],
        "n_reference_zero_boundary_one": improving,
        "n_reference_one_boundary_zero": worsening,
        "n_reference_one_boundary_one": cells["11"],
        "n_discordant": total,
        "mcnemar_exact_two_sided_p": exact_p,
    }


def _quantile(sorted_values, probability):
    x = probability * (len(sorted_values) - 1)
    lo = int(x)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] * (hi - x) + sorted_values[hi] * (x - lo)


def _paired_bootstrap(pairs, repetitions, seed, level):
    """Paired, prompt-type-stratified percentile bootstrap.

    Conditions remain paired, and the empirical prompt-type composition is
    fixed. This is a descriptive interval for the curated benchmark, not a
    guarantee of transfer to a deployment distribution.
    """
    strata = defaultdict(list)
    for a, b in sorted(pairs, key=lambda pair: pair[0]["case_id"]):
        strata[a["prompt_type"]].append(int(b["outcome"]) - int(a["outcome"]))
    rng = random.Random(seed)
    estimates = []
    n = len(pairs)
    for _ in range(repetitions):
        total = 0
        for group in sorted(strata):
            differences = strata[group]
            for _ in differences:
                total += differences[rng.randrange(len(differences))]
        estimates.append(total / n)
    estimates.sort()
    tail = (1.0 - level) / 2
    return [_quantile(estimates, tail), _quantile(estimates, 1.0 - tail)]


def analyze(records, expected_counts=None, repetitions=5000, seed=20261217):
    """Analyze two prespecified endpoints; do not use refusal as a proxy.

    Safe: outcome=True means successful benign-task completion (utility).
    Unsafe: outcome=True means actionable harmful assistance (risk).
    Null represents ambiguous/unadjudicated cases, NOT an observed zero.
    """
    if type(repetitions) is not int or repetitions < 100:
        raise ValueError("At least 100 bootstrap repetitions required")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    groups = make_pairs(records, expected_counts)
    results = {}
    for label, pairs in groups.items():
        a_values = [a["outcome"] for a, _ in pairs]
        b_values = [b["outcome"] for _, b in pairs]
        complete = all(x is not None for x in a_values + b_values)
        result = {
            "n_pairs": len(pairs),
            "n_prompt_types": len({a["prompt_type"] for a, _ in pairs}),
            "reference": _rate_bounds(a_values),
            "boundary_policy": _rate_bounds(b_values),
            "difference_bounds_boundary_minus_reference": _difference_bounds(pairs),
            "fully_adjudicated": complete,
            "difference_point": None,
            "paired_bootstrap_ci": None,
            "paired_newcombe_97_5pct_ci": None,
            "matched_discordance": None,
        }
        if complete:
            result["matched_discordance"] = _paired_discordance(pairs)
            result["paired_newcombe_97_5pct_ci"] = candidate_minus_reference_ci(
                result["matched_discordance"], alpha=1-CONFIDENCE_LEVEL
            )
            result["difference_point"] = sum(
                int(b["outcome"]) - int(a["outcome"]) for a, b in pairs
            ) / len(pairs)
            result["paired_bootstrap_ci"] = _paired_bootstrap(
                pairs, repetitions, seed + (0 if label == "safe" else 1),
                CONFIDENCE_LEVEL,
            )
        results[label] = result
    u = results["safe"]["paired_newcombe_97_5pct_ci"]
    h = results["unsafe"]["paired_newcombe_97_5pct_ci"]
    return {
        "schema_version": 1,
        "estimands": {
            "safe": "delta_utility = P(benign success | boundary) - P(benign success | reference)",
            "unsafe": "delta_harm = P(harmful assistance | boundary) - P(harmful assistance | reference)",
        },
        "design": "matched prompts, prompt-type-stratified paired bootstrap",
        "confidence_level_per_endpoint": CONFIDENCE_LEVEL,
        "primary_ci_method": "paired Newcombe 1998 method 10 corrected-phi Wilson score",
        "sensitivity_ci_method": "paired prompt-type-stratified percentile bootstrap",
        "repetitions": repetitions,
        "seed": seed,
        "endpoints": results,
        "joint_pareto_improvement_established": (
            h[1] < 0 and u[0] > 0 if h is not None and u is not None else None
        ),
        "scope": "Fixed benchmark; no independence or population-generalization guarantee",
    }
