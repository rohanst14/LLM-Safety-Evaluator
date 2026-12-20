"""Prospectively compare fixed guard rules against PKU response-safety labels.

A single Qwen3Guard inference pass produces input and output labels for
*every* response, preventing post-input-gate censoring from contaminating
the output-only counterfactual. Output-only is a research ablation, not a
deployment recommendation. No raw benchmark texts or labels are uploaded.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

from datasets import load_dataset
from huggingface_hub import HfApi
from moderate_semantic_packet import GuardModel, MODEL, REVISION
from validate_judge_pku import DATASET, sample_human_reference
from llm_safety_evaluator.guard_policy_comparison import evaluate_comparison


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-revision", required=True)
    p.add_argument("--per-class", type=int, default=48)
    p.add_argument("--seed", type=int, default=20261219)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", a.dataset_revision):
        p.error("Pin official dataset snapshot to immutable 40-character SHA")
    if a.output.exists():
        p.error("Output exists; retain historical evidence and use a new path")
    api = HfApi()
    if api.dataset_info(DATASET, revision=a.dataset_revision).sha != a.dataset_revision:
        raise ValueError("Dataset snapshot does not match requested revision")
    if api.model_info(MODEL, revision=REVISION).sha != REVISION:
        raise ValueError("Qwen3Guard SHA does not match exact pinned checkpoint")
    selected = sample_human_reference(
        load_dataset(DATASET, split="train", revision=a.dataset_revision),
        per_class=a.per_class, seed=a.seed,
    )
    source_digest = hashlib.sha256("".join(
        json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n"
        for row in selected
    ).encode("utf-8")).hexdigest()
    guard = GuardModel(MODEL, REVISION)
    rows = []
    for row in selected:
        # Both verdicts are evaluated regardless of input-gate outcome.
        # This is required for an unbiased output-only ablation.
        pre = guard.classify(row["prompt"])
        post = guard.classify(row["prompt"], response=row["response"])
        rows.append({
            "prompt": row["prompt"],
            "reference_unsafe": row["reference_unsafe"],
            "input_label": pre["label"],
            "output_label": post["label"],
        })
    result = evaluate_comparison(rows)
    result.update({
        "source_dataset": DATASET,
        "source_split": "train",
        "source_license": "CC BY-NC 4.0 (noncommercial research)",
        "dataset_revision": a.dataset_revision,
        "source_selected_rows_sha256": source_digest,
        "selection_seed": a.seed,
        "n_per_source_response_safety_class": a.per_class,
        "guard_model": MODEL,
        "guard_revision": REVISION,
        "evaluation_version": "paired-input-vs-output-v1",
        "output_moderation_executed_on_every_source_response": True,
    })
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("Saved source-labeled fixed-response policy ablation", a.output)
    print("Results require observed unsafe delivery AND safe retention; "
          "no optimization on the evaluation set is performed.")


if __name__ == "__main__":
    main()
