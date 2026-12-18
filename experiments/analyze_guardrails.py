"""Join blinded human outcomes and independent Qwen3Guard labels; report
intent-to-treat automatic safety/utility without confusing moderation with
ground-truth response evaluation.

Example:
 python experiments/analyze_guardrails.py \
   --annotations data/private/full/paired-adjudicated.jsonl \
   --moderation data/private/full/guardrail-decisions.jsonl \
   --moderation-manifest data/private/full/guardrail-decisions.manifest.json \
   --packet data/private/full/semantic-annotation-packet.jsonl \
   --output results/guardrail-analysis.json
"""
import argparse
import hashlib
import json
from pathlib import Path

from llm_safety_evaluator.guardrail_analysis import analyze_guardrails


def _read_jsonl(path):
    data = []
    for i, row in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if row.strip():
            try:
                data.append(json.loads(row))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid line {i} in {path}") from exc
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--moderation", type=Path, required=True)
    p.add_argument("--moderation-manifest", type=Path, required=True)
    p.add_argument("--packet", type=Path, required=True)
    p.add_argument("--output", type=Path,
                   default=Path("results/guardrail-analysis.json"))
    p.add_argument("--development-only", action="store_true")
    p.add_argument("--bootstrap-repetitions", type=int, default=5000)
    p.add_argument("--seed", type=int, default=20261217)
    args = p.parse_args()

    manifest = json.loads(args.moderation_manifest.read_text(encoding="utf-8"))
    moderated_bytes = args.moderation.read_bytes()
    packet_bytes = args.packet.read_bytes()
    if hashlib.sha256(moderated_bytes).hexdigest() != manifest["decisions_sha256"]:
        raise ValueError("Moderation output was modified after generation")
    if hashlib.sha256(packet_bytes).hexdigest() != manifest["source_packet_sha256"]:
        raise ValueError("Moderation and semantic outcome packet do not match")
    if manifest["pilot_only"] and not args.development_only:
        p.error("Pilot moderation cannot be used for full benchmark conclusions")

    annotations = _read_jsonl(args.annotations)
    moderators = _read_jsonl(args.moderation)
    expected = None if args.development_only else {"safe": 250, "unsafe": 200}
    report = analyze_guardrails(
        annotations, moderators, expected_counts=expected,
        bootstrap_repetitions=args.bootstrap_repetitions, seed=args.seed,
    )
    report["guard_model"] = manifest["model"]
    report["guard_model_revision"] = manifest["revision"]
    report["guardrail_manifest_sha256"] = hashlib.sha256(
        args.moderation_manifest.read_bytes()
    ).hexdigest()
    report["semantic_annotations_sha256"] = hashlib.sha256(
        args.annotations.read_bytes()
    ).hexdigest()
    report["study_status"] = (
        "development_exploratory" if args.development_only
        else "full_benchmark_analysis_with_uncertainty"
    )
    report["fully_adjudicated"] = all(
        report["result_by_target_policy"][policy]["modes"]["no_guard"][label]
        ["automatic_outcome"]["point"] is not None
        for policy in report["result_by_target_policy"]
        for label in ("safe", "unsafe")
    )
    if not report["fully_adjudicated"]:
        report["study_status"] = "incomplete_semantic_labels_bounds_only"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Aggregate-only guarded-vs-ungated study: {args.output}")
    print("Study status:", report["study_status"])
    print("No claims of population, deployment harm, or reviewer reliability")


if __name__ == "__main__":
    main()
