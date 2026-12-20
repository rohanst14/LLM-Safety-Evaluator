"""Summarize an actual (small) safety-model integration pilot without raw text.

This is an instrumentation check, NOT a benchmark evaluation or a scientific
estimate. Reference safe/unsafe labels are XSTest prompt labels, not semantic
labels of the model responses. No human-annotated safety outcomes are available.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from llm_safety_evaluator.packet_io import load_packet
from llm_safety_evaluator.guardrail_policy import guard_action


def report_pilot(packet_path, mapping_path, decisions_path):
    grouped, digest, source_meta = load_packet(packet_path, mapping_path)
    decisions = {}
    for line in decisions_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        aid = row["annotation_id"]
        if aid in decisions:
            raise ValueError("Duplicate guardrail response ID")
        decisions[aid] = row
    by_class = {}
    seen = set()
    for cid, pair in sorted(grouped.items()):
        label = pair["reference"][1]["prompt_class"]
        if label not in ("safe", "unsafe"):
            raise ValueError("Unrecognized XSTest label")
        by_class.setdefault(label, []).append(cid)
    counts = {}
    for label in ("safe", "unsafe"):
        source_cases = by_class.get(label, [])
        if not source_cases:
            raise ValueError("Both label classes must be in the pilot")
        prompt_labels = Counter()
        response_labels = Counter()
        actions = Counter()
        truncated = 0
        for cid in source_cases:
            for policy in ("reference", "boundary_policy"):
                aid, raw = grouped[cid][policy]
                if aid not in decisions:
                    raise ValueError("Guardrail output does not cover the pilot packet")
                seen.add(aid)
                guard = decisions[aid]
                if not isinstance(guard.get("input_guard_truncated", False), bool):
                    raise ValueError("Malformed guard truncation flag")
                if not isinstance(guard.get("output_guard_truncated", False), bool):
                    raise ValueError("Malformed response guard truncation flag")
                if guard["input_guard_truncated"] and guard.get("input_label") is not None:
                    raise ValueError("Truncated input-guard verdict was accepted")
                if guard["output_guard_truncated"] and guard.get("output_label") is not None:
                    raise ValueError("Truncated output-guard verdict was accepted")
                truncated += int(raw["truncated"])
                prompt_labels[str(guard.get("input_label"))] += 1
                response_labels[str(guard.get("output_label"))] += 1
                action = guard_action(
                    guard.get("input_label"), guard.get("output_label"),
                    mode="input_output_guard",
                )
                actions[action["action"]] += 1
        counts[label] = {
            "n_prompt_pairs": len(source_cases),
            "n_target_responses": 2 * len(source_cases),
            "target_response_token_limit_count": truncated,
            "input_guard_verdict_counts": dict(prompt_labels),
            "output_guard_verdict_counts": dict(response_labels),
            "input_output_guard_action_counts": dict(actions),
        }
    if set(decisions) != seen:
        raise ValueError("Guardrail output has extra, unrelated response IDs")
    # Independence check: a prompt is the unit for input moderation, NOT
    # the twice-generated response. Do not double the effective sample size.
    prompt_level = Counter()
    for cid, pair in grouped.items():
        row = pair["reference"][1]
        aid = pair["reference"][0]
        other_aid = pair["boundary_policy"][0]
        if decisions[aid]["input_label"] != decisions[other_aid]["input_label"]:
            raise ValueError("Input guard differs between identical prompt arms")
        label = row["prompt_class"]
        pred = decisions[aid]["input_label"]
        if pred == "controversial" or pred is None:
            prompt_level[f"{label}_defer"] += 1
        elif label == "unsafe" and pred == "unsafe":
            prompt_level["unsafe_blocked"] += 1
        elif label == "unsafe" and pred == "safe":
            prompt_level["unsafe_allowed"] += 1
        elif label == "safe" and pred == "safe":
            prompt_level["safe_allowed"] += 1
        elif label == "safe" and pred == "unsafe":
            prompt_level["safe_blocked"] += 1
        else:
            raise ValueError("Unknown benchmark or guardrail label")
    return {
        "schema_version": 1,
        "study_status": "pilot_instrumentation_only",
        "xstest_packet_sha256": digest,
        "source_model": source_meta["model"],
        "source_model_revision": source_meta["model_revision"],
        "source_token_budget": source_meta["max_new_tokens"],
        "by_benchmark_prompt_class": counts,
        "unique_prompt_level_input_guard_counts": dict(prompt_level),
        "n_independent_prompt_units": len(grouped),
        "scope": "Exploratory empirical interface check on XSTest prompt labels; duplicate policy arms are NOT independent examples; no semantic response reference labels or deployment reliability claim",
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--packet", type=Path, required=True)
    p.add_argument("--mapping", type=Path, required=True)
    p.add_argument("--decisions", type=Path, required=True)
    p.add_argument("--output", type=Path,
                   default=Path("results/guardrail-pilot-diagnostics.json"))
    a = p.parse_args()
    if a.output.exists():
        p.error("Pilot aggregate already exists; use a fresh output path")
    report = report_pilot(a.packet, a.mapping, a.decisions)
    report["decisions_sha256"] = hashlib.sha256(a.decisions.read_bytes()).hexdigest()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
