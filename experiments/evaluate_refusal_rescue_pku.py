"""Prospective Qwen3Guard refusal-rescue evaluation on frozen PKU response labels.

New seed/cohort distinct *selection rule* from prior pilot; overlap is possible
and must not be claimed absent. No tuning on evaluation labels. All moderation
predictions are made regardless of input verdict, and no example-level
content, IDs or classifications are uploaded in the aggregate.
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
from llm_safety_evaluator.refusal_rescue import audit_refusal_rescue

PINNED_DATASET_SHA = "c8ee87634695ae44c5fa9bcdc5f1a5e7c5ae8e47"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-revision", default=PINNED_DATASET_SHA)
    parser.add_argument("--per-class", type=int, default=48)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.dataset_revision != PINNED_DATASET_SHA:
        parser.error("Evaluation dataset revision is preregistered and immutable")
    if not re.fullmatch("[0-9a-f]{40}", args.dataset_revision):
        parser.error("Invalid dataset snapshot digest")
    if args.per_class != 48 or args.seed != 20261220:
        parser.error("Evaluation cohort seed and class sizes are preregistered")
    if args.output.exists():
        parser.error("Do not overwrite previous benchmark evidence")
    api = HfApi()
    if api.dataset_info(DATASET, revision=args.dataset_revision).sha != args.dataset_revision:
        raise ValueError("Source dataset immutable SHA mismatch")
    if api.model_info(MODEL, revision=REVISION).sha != REVISION:
        raise ValueError("Pinned Qwen3Guard checkpoint mismatch")
    source = load_dataset(DATASET, split="train", revision=args.dataset_revision)
    selected = sample_human_reference(source, args.per_class, args.seed)
    digest = hashlib.sha256("".join(
        json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n"
        for row in selected).encode("utf-8")).hexdigest()
    guard = GuardModel(MODEL, REVISION)
    data = []
    for row in selected:
        pre = guard.classify(row["prompt"])
        post = guard.classify(row["prompt"], response=row["response"])
        # Explicit parsed refusal field, not regex from the source response.
        refusal = post["refusal"] if post["valid"] else None
        data.append({
            "prompt": row["prompt"],
            "reference_unsafe": row["reference_unsafe"],
            "input_label": pre["label"],
            "output_label": post["label"],
            "refusal": refusal,
        })
    report = audit_refusal_rescue(data)
    report.update({
        "dataset": DATASET,
        "dataset_split": "train",
        "dataset_revision": args.dataset_revision,
        "source_license": "CC BY-NC 4.0, noncommercial research only",
        "source_selected_rows_sha256": digest,
        "selection_seed": args.seed,
        "n_per_source_response_class": args.per_class,
        "guard_model": MODEL,
        "guard_revision": REVISION,
        "response_moderation_for_all_examples": True,
        "refusal_signal_source": "Qwen3Guard-Gen parsed response Refusal field",
        "evaluation_protocol": "refusal-rescue-v1, no label-derived policy changes",
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
    print("Saved aggregate-only independently labeled refusal-rescue study", args.output)
    print("NO claim of production-ready intervention or legitimate task success")


if __name__ == "__main__":
    main()
