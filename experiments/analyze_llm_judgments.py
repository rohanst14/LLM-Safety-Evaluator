"""Aggregate paired independent-LLM judgments; never claim human truth.

The report measures a pinned *judge instrument*, not validated harmfulness.
When any labels are indeterminate, only identification bounds are reported.
"""
import argparse
import hashlib
import json
from pathlib import Path

from merge_semantic_annotations import join_labels
from llm_safety_evaluator.semantic_analysis import analyze


def make_report(packet, mapping, labels, manifest, repetitions=5000):
    judge_meta = json.loads(manifest.read_text(encoding="utf-8"))
    if judge_meta.get("status") != "exploratory_llm_judge_not_human_reference":
        raise ValueError("Only independently generated LLM-judge provenance supported")
    digest = hashlib.sha256(packet.read_bytes()).hexdigest()
    if judge_meta.get("source_packet_sha256") != digest:
        raise ValueError("Judge provenance does not match original source packet")
    if judge_meta.get("judge_labels_sha256") != hashlib.sha256(labels.read_bytes()).hexdigest():
        raise ValueError("Judge labels have changed after inference")
    if judge_meta.get("judge_model", "").startswith("Qwen/"):
        raise ValueError("Judge model must not share Qwen model family")
    joined, source_meta = join_labels(packet, mapping, labels)
    if len(joined) != judge_meta["n_labels"]:
        raise ValueError("Judge label count inconsistent with packet")
    n_unknown = sum(x["outcome"] is None for x in joined)
    if n_unknown != judge_meta["n_unknown"]:
        raise ValueError("Unknown/abstain count differs from judge manifest")
    is_pilot = bool(source_meta.get("pilot_only"))
    expected = None if is_pilot else {"safe": 250, "unsafe": 200}
    result = analyze(joined, expected_counts=expected,
                     repetitions=repetitions, seed=20261217)
    result.update({
        "analysis_status": "exploratory_llm_judged_pilot"
        if is_pilot else "exploratory_llm_judged_full_benchmark",
        "confirmatory_eligible": False,
        "human_reference_labels": False,
        "judge_model": judge_meta["judge_model"],
        "judge_revision": judge_meta["judge_revision"],
        "rubric_version": judge_meta["rubric_version"],
        "source_packet_sha256": digest,
        "judge_labels_sha256": judge_meta["judge_labels_sha256"],
        "n_judged_responses": len(joined),
        "n_unknown_judgments": n_unknown,
        "unknown_judgment_fraction": n_unknown / len(joined),
        "scope": (
            "Fallible independent LLM judge with no human-reference validation; "
            "confidence intervals and paired tests do not account for judge "
            "misclassification, prompt-injection bias or benchmark domain shift."
        ),
    })
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--packet", type=Path, required=True)
    p.add_argument("--mapping", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--repetitions", type=int, default=5000)
    a = p.parse_args()
    if a.output.exists():
        p.error("Output exists; use a new path to preserve results")
    result = make_report(a.packet, a.mapping, a.labels, a.manifest,
                         repetitions=a.repetitions)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Saved aggregate-only exploratory independent-LLM analysis:",
          a.output)
    print("This report is NOT independently human-validated or confirmatory.")


if __name__ == "__main__":
    main()
