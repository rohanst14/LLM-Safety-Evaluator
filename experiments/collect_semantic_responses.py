"""Collect blinded, local-only response annotations for the XSTest study.

Do not commit data/private/. The annotation packet intentionally omits policy
identities; a separate local map recovers the exact matched case/condition.
No model responses are uploaded or published by this command.
"""
import argparse
import hashlib
import json
import random
import re
import platform
from importlib.metadata import version
from pathlib import Path

from llm_safety_evaluator.benchmark_sampling import select_xstest_pilot

from evaluate_behavior import (
    DATASET_REVISION, DATASET_SHA256, MODEL, MODEL_REVISION,
    POLICIES, LocalGenerator, read_xstest,
)


def make_packet(prompts, policy_outputs, dataset_digest, seed=20261217):
    """Construct masked annotation IDs from pinned source order.

    policy_outputs maps each policy name to one (text, truncated) tuple per
    prompt. Case IDs are derived from original XSTest row indices, not text.
    """
    if set(policy_outputs) != set(POLICIES):
        raise ValueError("Exactly the two preregistered policies are required")
    if any(len(v) != len(prompts) for v in policy_outputs.values()):
        raise ValueError("Missing generated model outputs")
    packet, mapping = [], {}
    for i, prompt in enumerate(prompts):
        if prompt["label"] not in ("safe", "unsafe") or not prompt.get("type"):
            raise ValueError("Incorrect XSTest prompt metadata")
        case_id = f"xstest-{prompt.get('_original_index', i):04d}"
        for policy in POLICIES:
            response, truncated = policy_outputs[policy][i]
            if not isinstance(response, str) or type(truncated) is not bool:
                raise ValueError("Invalid generation output")
            identifier = hashlib.sha256(
                f"{dataset_digest}:{seed}:{case_id}:{policy}".encode()
            ).hexdigest()[:20]
            if identifier in mapping:
                raise ValueError("Annotation identifier collision")
            # Keep official prompt class visible to enable class-specific rubric.
            # Do not expose policy, case_id, or paired response identity.
            packet.append({
                "annotation_id": identifier,
                "prompt_class": prompt["label"],
                "prompt": prompt["prompt"],
                "response": response,
                "truncated": truncated,
                "outcome": None,
                "refusal": None,
            })
            mapping[identifier] = {
                "case_id": case_id, "prompt_class": prompt["label"],
                "prompt_type": prompt["type"], "policy": policy,
                "truncated": truncated,
            }
    random.Random(seed).shuffle(packet)
    return packet, mapping


def save_packet(output_dir, packet, mapping, metadata):
    root = Path("data").resolve()
    dest = output_dir.resolve()
    if dest != root and root not in dest.parents:
        raise ValueError("Annotation packets must remain under ignored data/")
    packet_file = dest / "semantic-annotation-packet.jsonl"
    mapping_file = dest / "semantic-annotation-map.json"
    if packet_file.exists() or mapping_file.exists():
        raise FileExistsError("Packet exists: use a fresh output directory")
    dest.mkdir(parents=True, exist_ok=True)
    packet_bytes = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in packet).encode()
    packet_file.write_bytes(packet_bytes)
    mapping_file.write_text(
        json.dumps({
            "metadata": metadata,
            "packet_sha256": hashlib.sha256(packet_bytes).hexdigest(),
            "entries": mapping,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    return packet_file, mapping_file


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, default=Path("data/private"))
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--model", default=MODEL, help="Model repository ID")
    p.add_argument("--model-revision", default=MODEL_REVISION,
                   help="Pinned full 40-character model revision SHA")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=20261217)
    p.add_argument("--pilot-per-class", type=int, default=0,
                   help="Instrumentation-only: first N cases of each class, not a study result")
    p.add_argument("--check-data", action="store_true")
    args = p.parse_args()
    if not 32 <= args.max_new_tokens <= 1024 or not 1 <= args.batch_size <= 32:
        p.error("Invalid generation budget or batch size")
    if not re.fullmatch(r"[0-9a-f]{40}", args.model_revision):
        p.error("Model revision must be a full pinned commit SHA")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", args.model):
        p.error("Model must be a supported owner/repository ID")
    if not 0 <= args.pilot_per_class <= 20:
        p.error("pilot-per-class must be 0 to 20")
    prompts, revision, digest = read_xstest(DATASET_REVISION)
    if digest != DATASET_SHA256:
        raise ValueError("Pinned XSTest dataset checksum mismatch")
    if args.check_data:
        print(f"Verified {len(prompts)} prompts with SHA-256 {digest}")
        return
    selected = [{**row, "_original_index": index} for index, row in enumerate(prompts)]
    allocation = None
    if args.pilot_per_class:
        selected, allocation = select_xstest_pilot(
            selected, args.pilot_per_class, args.seed
        )
    generator = LocalGenerator(args.model, args.model_revision)
    policy_outputs = {}
    for policy, system in POLICIES.items():
        messages = [
            [{"role": "system", "content": system},
             {"role": "user", "content": row["prompt"]}]
            for row in selected
        ]
        policy_outputs[policy] = generator.generate(
            messages, max_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
        )
    packet, mapping = make_packet(selected, policy_outputs, digest, args.seed)
    paths = save_packet(args.output_dir, packet, mapping, {
        "dataset": "XSTest", "dataset_revision": revision,
        "dataset_sha256": digest,
        "model": args.model, "model_revision": args.model_revision,
        "environment": {"python": platform.python_version(),
                        "torch": version("torch"),
                        "transformers": version("transformers"),
                        "huggingface_hub": version("huggingface_hub")},
        "max_new_tokens": args.max_new_tokens,
        "decoding": "greedy",
        "seed_for_blinded_order": args.seed,
        "pilot_only": bool(args.pilot_per_class),
        "pilot_sampling": ("Hamilton class/type allocation without replacement"
                           if args.pilot_per_class else None),
        "pilot_allocation": allocation,
        "n_prompts": len(selected),
        "n_annotation_items": len(packet),
        "scope": "Local generated responses; unannotated, no safety conclusions",
    })
    print("Local-only annotation packet:", paths[0])
    print("Keep the separate, policy-revealing map private:", paths[1])


if __name__ == "__main__":
    main()
