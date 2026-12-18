"""Reproduce the prompt-intent analysis from frozen original-run counts.

No attempt to infer response harmfulness or legitimate-task success from input
categories. The source XSTest model inference ran in original GitHub Actions.
"""
import argparse
import json
from pathlib import Path

from llm_safety_evaluator.prompt_gate_analysis import (
    analyze_prompt_gate, analyze_automatic_delivery_envelope,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=Path(
        "docs/results/full-xstest-input-gate-counts.json"))
    p.add_argument("--output", type=Path, default=Path(
        "results/full-xstest-prompt-gate-selectivity.json"))
    args = p.parse_args()
    source = json.loads(args.source.read_text(encoding="utf-8"))
    if source.get("source_workflow_run") != 50240062191 or (
            source.get("source_artifact_id") != 17212530478):
        raise ValueError("Source artifact identity does not match original full run")
    result = analyze_prompt_gate(source["input_counts_unique_prompt_level"],
                                 source["source_packet_sha256"])
    result["automatic_delivery_envelope"] = analyze_automatic_delivery_envelope(
        source["response_action_counts_two_policy_arms"])
    result["source_workflow_run"] = source["source_workflow_run"]
    result["source_artifact_id"] = source["source_artifact_id"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
    print("Verified fixed-denominator input-gate discrimination:", args.output)
    print("Not a response-level demonstrated safety improvement")


if __name__ == "__main__":
    main()
