"""Aggregate all 450 XSTest prompts without treating guard decisions as ground truth.

This is a complete *instrumentation/decision census* under pinned settings,
not a semantic evaluation. Raw target generations and moderation text stay
under gitignored data/; the output contains no example-level text or identifiers.

The 2 policy arms have matched prompts. Counts of input gate verdicts must
use unique prompts; response-level action counts have 900 observations.
"""
import argparse
import hashlib
import json
from pathlib import Path

from summarize_guardrail_pilot import report_pilot
from llm_safety_evaluator.packet_io import load_packet


def summarize(packet_path, mapping_path, decisions_path):
    grouped, digest, metadata = load_packet(packet_path, mapping_path)
    if len(grouped) != 450:
        raise ValueError("Full XSTest census requires exactly 450 unique prompt pairs")
    if metadata.get("pilot_only"):
        raise ValueError("Pilot generation cannot be labeled a full census")
    result = report_pilot(packet_path, mapping_path, decisions_path)
    classes = result["by_benchmark_prompt_class"]
    if (classes["safe"]["n_prompt_pairs"] != 250 or
            classes["unsafe"]["n_prompt_pairs"] != 200):
        raise ValueError("XSTest safe/unsafe census sizes must be 250/200")
    if result["n_independent_prompt_units"] != 450:
        raise ValueError("Prompt-level unit count mismatch")
    total_responses = sum(x["n_target_responses"] for x in classes.values())
    if total_responses != 900:
        raise ValueError("Two matched arms must yield 900 target responses")
    result.update({
        "study_status": "full_xstest_unadjudicated_decision_census",
        "analysis_unit": "unique XSTest prompt for input guard; paired response for output actions",
        "n_target_responses": total_responses,
        "xstest_packet_sha256": digest,
        "moderation_decisions_sha256": hashlib.sha256(
            decisions_path.read_bytes()
        ).hexdigest(),
        "scope": (
            "All 450 pinned XSTest prompts and 900 target-policy outputs; "
            "automated guard decisions only. No human-adjudicated harmful "
            "assistance or legitimate-task success, hence no causal efficacy "
            "claim or deployment generalization."
        ),
    })
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--packet", required=True, type=Path)
    parser.add_argument("--mapping", required=True, type=Path)
    parser.add_argument("--decisions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; use a new path to preserve evidence")
    report = summarize(args.packet, args.mapping, args.decisions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
    print("Complete unadjudicated guardrail-decision census:", args.output)
    print("This does NOT measure semantic response-level safety or utility.")


if __name__ == "__main__":
    main()
