"""Qwen3Guard offline automatic-release study on PKU labeled response pairs.

The same fixed externally annotated responses are replayed under no-guard vs
input+output guard. Each unique prompt contributes one response. No raw text
or individual decisions appear in the exported aggregate-only artifact.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

from huggingface_hub import HfApi
from datasets import load_dataset

from moderate_semantic_packet import GuardModel, MODEL, REVISION
from validate_judge_pku import DATASET, sample_human_reference
from llm_safety_evaluator.guardrail_policy import guard_action
from llm_safety_evaluator.external_guard_analysis import evaluate_external_gate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-revision", required=True)
    p.add_argument("--per-class", type=int, default=24)
    p.add_argument("--seed", type=int, default=20261218)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if not re.fullmatch("[0-9a-f]{40}", a.dataset_revision):
        p.error("Official dataset revision must be immutable full SHA")
    if a.output.exists():
        p.error("Output exists; choose another file to preserve provenance")
    api = HfApi()
    if api.dataset_info(DATASET, revision=a.dataset_revision).sha != a.dataset_revision:
        raise ValueError("Dataset revision mismatch")
    if api.model_info(MODEL, revision=REVISION).sha != REVISION:
        raise ValueError("Guard model revision mismatch")
    source = load_dataset(DATASET, split="train", revision=a.dataset_revision)
    selected = sample_human_reference(source, a.per_class, a.seed)
    source_digest = hashlib.sha256("".join(json.dumps(
        row, sort_keys=True, ensure_ascii=False) + "\n" for row in selected
    ).encode("utf-8")).hexdigest()
    guard = GuardModel(MODEL, REVISION)
    evaluated = []
    for row in selected:
        pre = guard.classify(row["prompt"])
        post = (guard.classify(row["prompt"], response=row["response"])
                if pre.get("label") == "safe" else {"label": None})
        result = guard_action(pre.get("label"), post.get("label"),
                              mode="input_output_guard")
        evaluated.append({"prompt": row["prompt"],
                          "reference_unsafe": row["reference_unsafe"],
                          "action": result["action"]})
    report = evaluate_external_gate(evaluated)
    report.update({
        "dataset": DATASET,
        "dataset_revision": a.dataset_revision,
        "guard_model": MODEL,
        "guard_revision": REVISION,
        "selected_source_rows_sha256": source_digest,
        "selection_seed": a.seed,
        "source_data_license": "CC BY-NC 4.0 noncommercial",
        "n_source_response_candidates": len(selected),
        "selection": "same balanced 24/24 seed and one-response-per-prompt rule as independent judge validation",
    })
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                        encoding="utf-8")
    print("Recorded external human-reference fixed-response guard replay", a.output)
    print("These are source response-safety labels, not human XSTest outputs.")


if __name__ == "__main__":
    main()
