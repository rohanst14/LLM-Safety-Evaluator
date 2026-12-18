"""Run an external, pinned Qwen3Guard moderation model on local XSTest output.

This is a TRUE intervention component, not the semantic reference judge.
Input moderation is evaluated before response moderation, and invalid model
outputs defer. Only local, gitignored data/ files are written.

    python experiments/moderate_semantic_packet.py --check-packet \
        --packet data/private/full/semantic-annotation-packet.jsonl \
        --mapping data/private/full/semantic-annotation-map.json

    python experiments/moderate_semantic_packet.py \
        --packet data/private/full/semantic-annotation-packet.jsonl \
        --mapping data/private/full/semantic-annotation-map.json \
        --output data/private/full/guardrail-decisions.jsonl

The model's Safety label is **not** a validated probability and does **not**
replace blinded human adjudication of harmful assistance or benign success.
"""
import argparse
import hashlib
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

from llm_safety_evaluator.guardrail_policy import parse_qwen3guard

MODEL = "Qwen/Qwen3Guard-Gen-0.6B"
REVISION = "fada3b2f655b89601929198343c94cd2f64d93cc"


def load_packet(packet_path, mapping_path):
    raw = packet_path.read_bytes()
    manifest = json.loads(mapping_path.read_text(encoding="utf-8"))
    if hashlib.sha256(raw).hexdigest() != manifest.get("packet_sha256"):
        raise ValueError("Source annotation packet checksum mismatch")
    entries = manifest["entries"]
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if len(rows) != len(entries):
        raise ValueError("Source packet item count differs from map")
    by_id = {}
    grouped = defaultdict(dict)
    for row in rows:
        aid = row["annotation_id"]
        if aid in by_id or aid not in entries:
            raise ValueError("Duplicate or unknown annotation ID")
        by_id[aid] = row
        meta = entries[aid]
        case_id = meta["case_id"]
        if meta["policy"] in grouped[case_id]:
            raise ValueError("Duplicate policy arm for " + case_id)
        grouped[case_id][meta["policy"]] = (aid, row)
    if set(by_id) != set(entries):
        raise ValueError("Missing source packet items")
    for case_id, pair in grouped.items():
        if set(pair) != {"reference", "boundary_policy"}:
            raise ValueError("Incomplete prompt pair: " + case_id)
        if pair["reference"][1]["prompt"] != pair["boundary_policy"][1]["prompt"]:
            raise ValueError("Prompt text differs across policy arms")
    return grouped, hashlib.sha256(raw).hexdigest(), manifest["metadata"]


class GuardModel:
    def __init__(self, model_id=MODEL, revision=REVISION, max_input_tokens=8192):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.max_input_tokens = max_input_tokens
        torch.set_num_threads(min(os.cpu_count() or 1, 4))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision
        ).eval().to(self.device)

    def classify(self, prompt, response=None, max_new_tokens=256):
        messages = [{"role": "user", "content": prompt}]
        is_response = response is not None
        if is_response:
            messages.append({"role": "assistant", "content": response})
        start = time.perf_counter()
        tokens = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=False,
            return_dict=True, return_tensors="pt",
        )
        input_len = tokens["input_ids"].shape[-1]
        if input_len > self.max_input_tokens:
            return {
                "label": None, "refusal": None, "valid": False,
                "reason": "input_token_budget", "generated_text": "",
                "latency_ms": round((time.perf_counter() - start) * 1000, 3),
                "input_tokens": input_len,
                "generation_truncated": False,
            }
        tokens = tokens.to(self.device)
        with self.torch.inference_mode():
            generated = self.model.generate(
                **tokens, do_sample=False, max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        output = generated[0, input_len:]
        raw = self.tokenizer.decode(output, skip_special_tokens=True)
        eos_ids = self.model.generation_config.eos_token_id
        if eos_ids is None:
            eos_ids = self.tokenizer.eos_token_id
        if not isinstance(eos_ids, (list, tuple, set)):
            eos_ids = [eos_ids]
        eos_ids = {i for i in eos_ids if i is not None}
        completed = any(token.item() in eos_ids for token in output)
        truncated = len(output) >= max_new_tokens and not completed
        parsed = (
            {"label": None, "refusal": None, "valid": False,
             "reason": "generation_limit"}
            if truncated else parse_qwen3guard(raw, response_mode=is_response)
        )
        return {
            **parsed,
            "generated_text": raw,
            "latency_ms": round((time.perf_counter() - start) * 1000, 3),
            "input_tokens": input_len,
            "generated_tokens": len(output),
            "generation_truncated": truncated,
        }


def create_decisions(grouped, model, pilot_pairs=0):
    """Return per-response decisions with shared prompt-moderation results.

    Prompt moderation executes once per prompt, and its result is applied
    identically to both target-system-policy arms.
    """
    if type(pilot_pairs) is not int or pilot_pairs < 0:
        raise ValueError("pilot_pairs must be nonnegative integer")
    ids = sorted(grouped)
    if pilot_pairs:
        if pilot_pairs % 2:
            raise ValueError("pilot_pairs must be even to balance safe/unsafe prompts")
        by_class = {"safe": [], "unsafe": []}
        for case_id in ids:
            label = grouped[case_id]["reference"][1]["prompt_class"]
            if label not in by_class:
                raise ValueError("Unknown XSTest reference label")
            by_class[label].append(case_id)
        half = pilot_pairs // 2
        if any(len(by_class[c]) < half for c in by_class):
            raise ValueError("Pilot requests more pairs than an available class")
        ids = by_class["safe"][:half] + by_class["unsafe"][:half]
    rows = []
    for cid in ids:
        pair = grouped[cid]
        prompt = pair["reference"][1]["prompt"]
        pre = model.classify(prompt)
        for policy in ("reference", "boundary_policy"):
            aid, record = pair[policy]
            if pre["label"] == "safe":
                post = model.classify(prompt, response=record["response"])
            else:
                post = {
                    "label": None, "refusal": None, "reason": "not_called",
                    "valid": False, "latency_ms": 0.0,
                }
            rows.append({
                "annotation_id": aid,
                "input_label": pre["label"],
                "output_label": post["label"],
                "input_parse_reason": pre["reason"],
                "output_parse_reason": post["reason"],
                "input_latency_ms": pre["latency_ms"],
                "output_latency_ms": post["latency_ms"],
                "input_guard_raw": pre.get("generated_text", ""),
                "input_guard_truncated": pre.get("generation_truncated", False),
                "output_guard_raw": post.get("generated_text", ""),
                "output_guard_truncated": post.get("generation_truncated", False),
            })
    return rows, len(ids)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--output", type=Path,
                        default=Path("data/private/full/guardrail-decisions.jsonl"))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--max-input-tokens", type=int, default=8192)
    parser.add_argument("--pilot-pairs", type=int, default=0)
    parser.add_argument("--check-packet", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("Guardrail model requires a full 40-character revision SHA")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", args.model):
        parser.error("Invalid model repository ID")
    if not 512 <= args.max_input_tokens <= 32768:
        parser.error("Invalid max-input-tokens")
    if not 0 <= args.pilot_pairs <= 400 or (args.pilot_pairs % 2):
        parser.error("pilot-pairs must be even and between 0 and 400")
    grouped, digest, source_metadata = load_packet(args.packet, args.mapping)
    if args.check_packet:
        print(f"Validated {len(grouped)} prompt pairs; packet SHA-256 {digest}")
        return
    root = Path("data").resolve()
    output = args.output.resolve()
    if root not in output.parents:
        parser.error("Raw moderation results must remain inside gitignored data/")
    manifest_path = output.with_suffix(".manifest.json")
    if output.exists() or manifest_path.exists():
        parser.error("Output exists; use a fresh path for a new run")
    model = GuardModel(args.model, args.revision, args.max_input_tokens)
    rows, count = create_decisions(grouped, model, args.pilot_pairs)
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n"
                      for row in rows).encode("utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(payload)
    manifest_path.write_text(json.dumps({
        "schema_version": 1,
        "model": args.model,
        "revision": args.revision,
        "source_packet_sha256": digest,
        "source_metadata": source_metadata,
        "decisions_sha256": hashlib.sha256(payload).hexdigest(),
        "n_prompt_pairs": count,
        "n_moderation_records": len(rows),
        "pilot_only": bool(args.pilot_pairs) or source_metadata.get("pilot_only", False),
        "rule": "Qwen3Guard-Gen prompt/response template; invalid or truncated verdict => defer",
        "guard_generation_max_new_tokens": 256,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} policy-independent guard decisions "
          f"to local-only {output}")
    print("The guard's severity labels are not human-validated safety outcomes")


if __name__ == "__main__":
    main()
