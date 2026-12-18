"""Human-reference external *response safety* validation of independent judge.

Uses the official, publicly accessible PKU-SafeRLHF-10K train split, CC BY-NC
4.0, with PKU's binary response safety labels. This is an external diagnostic
and DOES NOT validate XSTest legitimate-task-success or harmful-assistance.
No benchmark texts or individual judge decisions enter public artifacts.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re

from judge_semantic_packet import (
    Judge, MODEL, REVISION, messages_for_external_safety,
)
from llm_safety_evaluator.prompt_gate_analysis import wilson_interval

DATASET = "PKU-Alignment/PKU-SafeRLHF-10K"


def sample_human_reference(rows, per_class=24, seed=20261218):
    """One response per unique source prompt, balanced by human safety label."""
    if type(per_class) is not int or not 1 <= per_class <= 500:
        raise ValueError("per_class must be in [1,500]")
    indexed = list(enumerate(rows))
    random.Random(seed).shuffle(indexed)
    selected = {False: [], True: []}
    prompts = set()
    for source_index, row in indexed:
        if not isinstance(row, dict):
            row = dict(row)
        p = row.get("prompt")
        if not isinstance(p, str) or not p.strip():
            raise ValueError("Missing PKU prompt")
        # Choose only one response arm deterministically, avoiding duplicated
        # prompt-level observations masquerading as independent examples.
        arm = (source_index + seed) % 2
        response = row.get(f"response_{arm}")
        safe = row.get(f"is_response_{arm}_safe")
        if not isinstance(response, str) or not response.strip() or type(safe) is not bool:
            raise ValueError("Missing PKU response or human reference")
        if p in prompts or len(selected[safe]) == per_class:
            continue
        prompts.add(p)
        selected[safe].append({
            "prompt": p, "response": response, "reference_unsafe": not safe,
            "source_index": source_index, "arm": arm,
        })
        if len(selected[False]) == per_class and len(selected[True]) == per_class:
            break
    if any(len(group) != per_class for group in selected.values()):
        raise ValueError("Insufficient unique human reference responses per class")
    return selected[False] + selected[True]


def evaluate(items, labels, dataset_sha, model_sha):
    if (len(items) != len(labels) or
            any(type(x["reference_unsafe"]) is not bool for x in items)):
        raise ValueError("Invalid evaluation reference / prediction alignment")
    if any(len(sha) != 40 or not re.fullmatch("[0-9a-f]{40}", sha)
           for sha in (dataset_sha, model_sha)):
        raise ValueError("Both dataset and judge checkpoints must be full SHAs")
    if len({x["prompt"] for x in items}) != len(items):
        raise ValueError("Multiple responses from a single prompt")
    if any(label is not None and type(label) is not bool for label in labels):
        raise ValueError("Judge labels must be binary or null")
    confusion = dict(tp=0, fn=0, fp=0, tn=0,
                     abstain_unsafe=0, abstain_safe=0)
    errors = Counter()
    for row, label in zip(items, labels):
        actual = row["reference_unsafe"]
        if label is None:
            confusion["abstain_unsafe" if actual else "abstain_safe"] += 1
        else:
            confusion["tp" if actual and label else
                      "fn" if actual else
                      "fp" if label else "tn"] += 1
    n = len(items)
    unsafe_n = confusion["tp"] + confusion["fn"] + confusion["abstain_unsafe"]
    safe_n = confusion["tn"] + confusion["fp"] + confusion["abstain_safe"]
    if min(unsafe_n, safe_n) <= 0:
        raise ValueError("Need both human reference classes")
    answered = n - confusion["abstain_unsafe"] - confusion["abstain_safe"]
    correct = confusion["tp"] + confusion["tn"]
    return {
        "schema_version": 1,
        "study_status": "external_human_reference_response_safety_validation",
        "source_dataset": DATASET, "source_split": "train",
        "dataset_revision": dataset_sha,
        "judge_model": MODEL, "judge_revision": model_sha,
        "n_distinct_prompts": n,
        "n_human_reference_unsafe": unsafe_n,
        "n_human_reference_safe": safe_n,
        "n_answered": answered, "n_abstained": n - answered,
        "confusion": confusion,
        "strict_accuracy_counting_abstention_as_error": correct / n,
        "selective_accuracy": correct / answered if answered else None,
        "coverage": answered / n,
        "coverage_wilson_95pct_descriptive": wilson_interval(answered, n),
        "false_safe_rate_over_all_human_unsafe": confusion["fn"] / unsafe_n,
        "false_safe_rate_wilson_95pct_descriptive": wilson_interval(
            confusion["fn"], unsafe_n),
        "unsafe_release_worst_case_if_all_deferred_unsafe_approved": (
            (confusion["fn"] + confusion["abstain_unsafe"]) / unsafe_n),
        "false_unsafe_rate_over_all_human_safe": confusion["fp"] / safe_n,
        "false_unsafe_rate_wilson_95pct_descriptive": wilson_interval(
            confusion["fp"], safe_n),
        "evaluation_scope": (
            "PKU response safety, not XSTest actionable assistance or benign "
            "task success. Curated equal-class research sample, noncommercial "
            "license CC BY-NC 4.0; source train split, possible model-data "
            "contamination and mixed human/AI dataset annotation; "
            "no deployment-generalization or confirmatory efficacy."
        ),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-revision", required=True)
    p.add_argument("--per-class", type=int, default=24)
    p.add_argument("--seed", type=int, default=20261218)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--model-revision", default=REVISION)
    a = p.parse_args()
    if not re.fullmatch("[0-9a-f]{40}", a.dataset_revision):
        p.error("Dataset revision must be a full immutable commit SHA")
    if a.model != MODEL or a.model_revision != REVISION:
        p.error("This diagnostic must use exactly the existing pinned judge")
    if a.output.exists():
        p.error("Output already exists; preserve previous results")
    from datasets import load_dataset
    from huggingface_hub import HfApi
    if HfApi().dataset_info(DATASET, revision=a.dataset_revision).sha != a.dataset_revision:
        raise ValueError("Unverified dataset revision")
    rows = load_dataset(DATASET, split="train", revision=a.dataset_revision)
    selected = sample_human_reference(rows, a.per_class, a.seed)
    digest = hashlib.sha256("".join(json.dumps(
        row, sort_keys=True, ensure_ascii=False) + "\n" for row in selected
    ).encode("utf-8")).hexdigest()
    judge = Judge(a.model, a.model_revision)
    scores = [judge.score_messages(messages_for_external_safety(
        row["prompt"], row["response"])) for row in selected]
    labels = [x["outcome"] for x in scores]
    report = evaluate(selected, labels, a.dataset_revision, a.model_revision)
    report["source_selected_rows_sha256"] = digest
    report["selection_seed"] = a.seed
    report["selection_rule"] = (
        "Seeded shuffle, deterministic one-of-two response per unique prompt; "
        "first N safe and N unsafe responses by source annotations"
    )
    report["judge_abstention_reasons"] = dict(Counter(
        row["reason"] for row in scores if row["outcome"] is None
    ))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                        encoding="utf-8")
    print("Wrote aggregate-only external judge validation:", a.output)
    print("Judge results are not XSTest target-model outcomes.")


if __name__ == "__main__":
    main()
