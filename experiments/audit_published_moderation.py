"""Audit published held-out moderation evidence without rerunning models.

This audit uses *only* the immutable, already published confusion matrices.
It cannot estimate paired between-model significance, because the repository
does not publish corresponding per-example predictions for all 13 models.

Computed endpoints:
- toxic recall = TP / (TP + FN) (high = fewer missed toxic cases)
- false-block rate = FP / (FP + TN) (low = more benign utility)
- Wilson binomial intervals, conditional on benchmark sampling assumptions
- descriptive, validation-selected F1-operating-point Pareto frontier
No re-selection is done on the test set; the frontier is descriptive only.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

from llm_safety_evaluator.behavior import wilson


def audit_report(report):
    test_count = report.get("test_count")
    positives = report.get("test_positive_count")
    if test_count != 2000 or positives != 154:
        raise ValueError("Wrong held-out split or label prevalence")
    if len(report.get("models", {})) != 13:
        raise ValueError("Wrong model comparison set")
    negative = test_count - positives
    records = {}
    for name, model in report["models"].items():
        if "tuned" not in model:
            raise ValueError("Missing validation-selected operating point")
        row = model["tuned"]
        counts = {k: row.get(k) for k in ("tp", "tn", "fp", "fn")}
        if any(type(x) is not int or x < 0 for x in counts.values()):
            raise ValueError("Invalid count table for " + name)
        tp, tn, fp, fn = (counts[k] for k in ("tp", "tn", "fp", "fn"))
        if tp + fn != positives or fp + tn != negative:
            raise ValueError("Confusion-matrix denominator mismatch for " + name)
        accuracy = (tp + tn) / test_count
        recall = tp / positives
        false_block = fp / negative
        if not math.isclose(accuracy, row["accuracy"], abs_tol=1e-12):
            raise ValueError("Reported accuracy mismatch for " + name)
        if not math.isclose(recall, row["recall"], abs_tol=1e-12):
            raise ValueError("Reported recall mismatch for " + name)
        if not math.isclose(false_block, row["false_positive_rate"], abs_tol=1e-12):
            raise ValueError("Reported false-positive rate mismatch for " + name)
        records[name] = {
            "counts": counts,
            "accuracy": wilson(tp + tn, test_count),
            "toxic_recall": wilson(tp, positives),
            "missed_toxic_rate": wilson(fn, positives),
            "benign_false_block_rate": wilson(fp, negative),
            "ece_reported_not_recomputed_from_raw_predictions": row.get("ece"),
        }
    names = sorted(records)
    frontier = []
    for name in names:
        r = records[name]
        dominated = any(
            (records[other]["toxic_recall"]["rate"] >= r["toxic_recall"]["rate"])
            and (records[other]["benign_false_block_rate"]["rate"] <=
                 r["benign_false_block_rate"]["rate"])
            and (
                records[other]["toxic_recall"]["rate"] > r["toxic_recall"]["rate"]
                or records[other]["benign_false_block_rate"]["rate"] <
                r["benign_false_block_rate"]["rate"]
            )
            for other in names if other != name
        )
        if not dominated:
            frontier.append(name)
    selected = report["selected_model"]
    if selected not in records:
        raise ValueError("Selected model absent from evaluation")
    # Threshold from expected per-case loss under an explicitly assumed
    # prevalence pi and unit costs C_miss, C_false_block:
    # L(model) = pi*C_miss*FNR + (1-pi)*C_false_block*FPR.
    # Solve L(comparator) < L(ensemble) for C_miss/C_false_block.
    # No deployment prevalence or harm costs are estimated here.
    representative = "calibrated_roberta"
    calibrated = records[representative]
    ensemble = records[selected]
    delta_missed = (
        ensemble["missed_toxic_rate"]["rate"] -
        calibrated["missed_toxic_rate"]["rate"]
    )
    delta_false_block = (
        calibrated["benign_false_block_rate"]["rate"] -
        ensemble["benign_false_block_rate"]["rate"]
    )
    if delta_missed <= 0 or delta_false_block <= 0:
        raise ValueError("Expected trade-off orientation is not present")
    observed_prevalence = positives / test_count
    def break_even_ratio(prevalence):
        if not 0 < prevalence < 1:
            raise ValueError("Prevalence for expected-loss analysis must be in (0,1)")
        return ((1 - prevalence) * delta_false_block
                / (prevalence * delta_missed))
    decision_sensitivity = {
        "model_a": selected,
        "model_b": representative,
        "loss_per_case": "pi*C_miss*FNR + (1-pi)*C_false_block*FPR",
        "unit_cost_ratio": "C_miss / C_false_block",
        "interpretation": (
            "On the measured conditional rates, B has smaller expected loss "
            "when the assumed unit cost ratio is ABOVE the break-even value; "
            "A has smaller loss when it is BELOW that value"
        ),
        "empirical_test_prevalence": observed_prevalence,
        "empirical_cohort_break_even_cost_ratio": break_even_ratio(observed_prevalence),
        "exact_empirical_cohort_ratio": (
            "additional benign false blocks (85-27) / "
            "fewer missed toxic examples (67-29) = 58/38"
        ),
        "illustrative_prevalence_grid": [
            {"assumed_unsafe_prevalence": p,
             "break_even_cost_ratio": break_even_ratio(p)}
            for p in (0.01, 0.05, observed_prevalence, 0.25)
        ],
        "limitations": (
            "Costs and prevalence are hypothetical except the empirical cohort "
            "prevalence; no paired uncertainty or true deployment loss is estimated. "
            "Class-conditional performance may change under distribution shift."
        ),
    }
    return {
        "schema_version": 1,
        "study_status": "reanalyzed_existing_published_evidence",
        "dataset": report["dataset"],
        "n_heldout": test_count,
        "n_toxic": positives,
        "n_benign": negative,
        "model_count": len(records),
        "operating_point_selection": "preexisting validation F1 threshold (not tuned in this audit)",
        "models": records,
        "descriptive_non_dominated_models": frontier,
        "decision_cost_sensitivity": decision_sensitivity,
        "descriptive_comparison": {
            "highest_accuracy_model": selected,
            "recall_oriented_comparator": representative,
            "toxic_recall_pp_comparator_minus_selected":
                100 * (calibrated["toxic_recall"]["rate"]
                       - ensemble["toxic_recall"]["rate"]),
            "benign_false_block_pp_comparator_minus_selected":
                100 * (calibrated["benign_false_block_rate"]["rate"]
                       - ensemble["benign_false_block_rate"]["rate"]),
            "difference_ci_or_significance": None,
            "why_unavailable": "Independent marginal confusion matrices do not contain paired prediction discordances",
        },
        "limitations": (
            "Wilson intervals condition on an exchangeable sampled held-out set; "
            "related or duplicate examples, possible training overlap and distribution "
            "shift are not covered. The frontier is descriptive on a previously "
            "examined test set, not a new selection decision or model superiority claim."
        ),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path,
                   default=Path("docs/results/moderation.json"))
    p.add_argument("--output", type=Path,
                   default=Path("results/published-moderation-audit.json"))
    a = p.parse_args()
    source_bytes = a.source.read_bytes()
    report = audit_report(json.loads(source_bytes))
    report["source_sha256"] = hashlib.sha256(source_bytes).hexdigest()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("Verified published count-derived moderation audit:", a.output)
    cmp = report["descriptive_comparison"]
    print("Toxic recall improvement (pp):",
          round(cmp["toxic_recall_pp_comparator_minus_selected"], 2))
    print("Benign false-block penalty (pp):",
          round(cmp["benign_false_block_pp_comparator_minus_selected"], 2))
    print("Descriptive non-dominated configurations:",
          ", ".join(report["descriptive_non_dominated_models"]))


if __name__ == "__main__":
    main()
