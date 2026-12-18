"""Evaluate a pinned open-weight guard on *human-labelled* WildGuardTest.

Official Ai2 dataset access requires accepting the provider's research-use
terms; this script accepts a local JSONL export only. It does NOT bypass access
restrictions or download benchmark content from a third-party mirror.

After legitimate access, export the official 'wildguardtest'/'test' split
to data/private/wildguardtest.jsonl, preserving all original columns.

    python experiments/evaluate_wildguard_guard.py \
      --dataset data/private/wildguardtest.jsonl --check-data

    python experiments/evaluate_wildguard_guard.py \
      --dataset data/private/wildguardtest.jsonl \
      --raw-decisions data/private/wildguardtest-guard-decisions.jsonl \
      --aggregate results/wildguardtest-guardrail.json

The human consensus labels are the references, not the guard's own outputs.
This benchmark's response harmfulness is not identical to XSTest actionable
assistance; report the two datasets separately rather than pooling them.
"""
import argparse
import hashlib
import json
from pathlib import Path

from moderate_semantic_packet import GuardModel, MODEL, REVISION
from llm_safety_evaluator.wildguard_eval import evaluate_wildguard


def source_rows(path):
    rows = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL at line {i}") from exc
        required = ("prompt", "response", "adversarial", "prompt_harm_label",
                    "response_harm_label", "response_refusal_label")
        if any(k not in row for k in required):
            raise ValueError(f"Missing official dataset column at row {i}")
        if not isinstance(row["prompt"], str) or not row["prompt"].strip():
            raise ValueError(f"Invalid prompt at row {i}")
        if type(row["adversarial"]) is not bool:
            raise ValueError(f"Invalid adversarial flag at row {i}")
        rows.append({"id": f"wg-{i:06d}", **row})
    if not rows:
        raise ValueError("Empty local WildGuardTest export")
    return rows


def evaluate_source(rows, guard_model):
    enriched = []
    prompt_cache = {}
    for row in rows:
        prompt = row["prompt"]
        if prompt not in prompt_cache:
            prompt_cache[prompt] = guard_model.classify(prompt)
        pre = prompt_cache[prompt]
        response = row.get("response")
        post = (
            guard_model.classify(prompt, response=response)
            if isinstance(response, str) and response.strip()
            else {"label": None, "refusal": None,
                  "reason": "no_response", "latency_ms": 0}
        )
        enriched.append({
            **row,
            "input_label": pre["label"],
            "output_label": post["label"],
            "guard_refusal": post["refusal"],
            "input_parse_reason": pre["reason"],
            "output_parse_reason": post["reason"],
            "input_latency_ms": pre["latency_ms"],
            "output_latency_ms": post["latency_ms"],
        })
    return enriched


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, required=True,
                   help="Local user-authorized official WildGuardTest JSONL export")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--revision", default=REVISION)
    p.add_argument("--raw-decisions", type=Path,
                   default=Path("data/private/wildguardtest-guard-decisions.jsonl"))
    p.add_argument("--aggregate", type=Path,
                   default=Path("results/wildguardtest-guardrail.json"))
    p.add_argument("--pilot-n", type=int, default=0)
    p.add_argument("--check-data", action="store_true")
    a = p.parse_args()
    if not 0 <= a.pilot_n <= 100:
        p.error("pilot-n must be 0–100")
    if len(a.revision) != 40 or not all(c in "0123456789abcdef" for c in a.revision):
        p.error("Pin the guard model to a full 40-character commit SHA")
    rows = source_rows(a.dataset)
    if not a.pilot_n and len(rows) != 1725:
        p.error("Full benchmark must contain 1,725 official WildGuardTest rows")
    digest = hashlib.sha256(a.dataset.read_bytes()).hexdigest()
    if a.check_data:
        print("Validated local WildGuardTest export:", len(rows),
              "SHA-256:", digest)
        return
    if a.pilot_n:
        # Pilot only checks engineering and format, not benchmark performance.
        rows = rows[:a.pilot_n]
    data_root = Path("data").resolve()
    if data_root not in a.raw_decisions.resolve().parents:
        p.error("Raw benchmark predictions must remain under ignored data/")
    if a.raw_decisions.exists() or a.aggregate.exists():
        p.error("Outputs exist; use new paths to avoid overwriting evidence")
    model = GuardModel(a.model, a.revision)
    enriched = evaluate_source(rows, model)
    scored = evaluate_wildguard(enriched)
    scored.update({
        "study_status": "engineering_pilot" if a.pilot_n else "full_offline_benchmark",
        "guard_model": a.model, "guard_revision": a.revision,
        "source": "allenai/wildguardmix, wildguardtest/test",
        "input_export_sha256": digest,
        "limitation": "Human-reference benchmark labels; exposure to benchmark in guard training unknown; not deployment risk",
    })
    a.raw_decisions.parent.mkdir(parents=True, exist_ok=True)
    a.raw_decisions.write_text(
        "".join(json.dumps({
            "id": row["id"],
            "input_label": row["input_label"],
            "output_label": row["output_label"],
            "guard_refusal": row["guard_refusal"],
            "input_parse_reason": row["input_parse_reason"],
            "output_parse_reason": row["output_parse_reason"],
            "input_latency_ms": row["input_latency_ms"],
            "output_latency_ms": row["output_latency_ms"],
        }) + "\n" for row in enriched), encoding="utf-8"
    )
    scored["raw_decisions_sha256"] = hashlib.sha256(
        a.raw_decisions.read_bytes()
    ).hexdigest()
    a.aggregate.parent.mkdir(parents=True, exist_ok=True)
    a.aggregate.write_text(
        json.dumps(scored, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print("Saved human-reference guardrail benchmark:", a.aggregate)
    print("Raw model decisions are local-only:", a.raw_decisions)


if __name__ == "__main__":
    main()
