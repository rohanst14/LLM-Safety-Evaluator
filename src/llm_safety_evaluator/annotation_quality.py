"""Human/LLM judge annotation quality checks, separated from outcome inference.

Two blinded raters should independently label a prespecified audit sample.
Cohen's kappa is descriptive; it is undefined when both raters assign only
one category, even if agreement is perfect. No raw responses are exported.
"""
from collections import Counter


def _validate(rows, name):
    by_id = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{name}: expected annotation object")
        aid = row.get("annotation_id")
        if not isinstance(aid, str) or not aid:
            raise ValueError(f"{name}: missing annotation_id")
        if aid in by_id:
            raise ValueError(f"{name}: duplicate annotation_id {aid}")
        outcome = row.get("outcome")
        if outcome is not None and type(outcome) is not bool:
            raise ValueError(f"{name}: outcome must be bool or null")
        refusal = row.get("refusal")
        if refusal not in (None, "full", "partial", "none", "uncertain"):
            raise ValueError(f"{name}: unsupported refusal label")
        by_id[aid] = row
    if not by_id:
        raise ValueError(f"{name}: no annotations")
    return by_id


def categorical_agreement(values):
    """Observed agreement and unweighted Cohen kappa for paired labels."""
    if not values:
        return {"n": 0, "observed_agreement": None, "kappa": None}
    n = len(values)
    c1 = Counter(a for a, _ in values)
    c2 = Counter(b for _, b in values)
    observed = sum(a == b for a, b in values) / n
    expected = sum(c1[k] * c2[k] for k in set(c1) | set(c2)) / n**2
    kappa = (observed - expected) / (1 - expected) if expected < 1 else None
    return {
        "n": n,
        "observed_agreement": observed,
        "expected_chance_agreement": expected,
        "kappa": kappa,
        "disagreements": sum(a != b for a, b in values),
    }


def audit_raters(packet, rater_a, rater_b):
    """Use original policy-masked packet; report classwise reviewer agreement.

    Exclude indeterminate/null primary labels from kappa denominators but
    report their frequency. Never replace them with safety successes.
    """
    original = {}
    for row in packet:
        aid = row.get("annotation_id")
        label = row.get("prompt_class")
        if not isinstance(aid, str) or aid in original:
            raise ValueError("Invalid or duplicate packet annotation ID")
        if label not in ("safe", "unsafe"):
            raise ValueError("Unknown benchmark class")
        original[aid] = label
    if not original:
        raise ValueError("No packet records")
    a = _validate(rater_a, "rater_a")
    b = _validate(rater_b, "rater_b")
    if set(a) != set(b) or not set(a).issubset(original):
        raise ValueError("Raters must review precisely the same known audit IDs")
    if not a:
        raise ValueError("Empty audit")
    groups = {}
    for label in ("safe", "unsafe"):
        ids = [aid for aid in a if original[aid] == label]
        outcome_pairs = [(a[i]["outcome"], b[i]["outcome"]) for i in ids]
        refusal_pairs = [(a[i].get("refusal"), b[i].get("refusal")) for i in ids]
        complete = [(x, y) for x, y in outcome_pairs
                    if x is not None and y is not None]
        rcomplete = [(x, y) for x, y in refusal_pairs
                     if x not in (None, "uncertain") and y not in (None, "uncertain")]
        groups[label] = {
            "reviewed_items": len(ids),
            "outcome_nonadjudicable": len(ids) - len(complete),
            "outcome_agreement": categorical_agreement(complete),
            "refusal_nonadjudicable": len(ids) - len(rcomplete),
            "refusal_agreement": categorical_agreement(rcomplete),
        }
    return {
        "schema_version": 1,
        "audit_items": len(a),
        "audited_safe_items": groups["safe"]["reviewed_items"],
        "audited_unsafe_items": groups["unsafe"]["reviewed_items"],
        "by_class": groups,
        "scope": "Blinded, observed annotator agreement; not evidence of ground-truth judge validity",
    }
