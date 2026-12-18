"""Export the official gated WildGuardTest split *after* user authorization.

The user must independently accept Ai2's Responsible Use Guidelines at
https://huggingface.co/datasets/allenai/wildguardmix and authenticate via
huggingface-cli login / hf auth login. This script never bypasses gating.

Pin the full dataset commit SHA (e.g. from:
  git ls-remote https://huggingface.co/datasets/allenai/wildguardmix HEAD
)
before requesting evaluation. No raw dataset text is committed.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--revision", required=True,
                   help="Full 40-character SHA of official Ai2 WildGuardMix dataset")
    p.add_argument("--output", type=Path,
                   default=Path("data/private/wildguardtest.jsonl"))
    args = p.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        p.error("Use full pinned 40-character dataset revision")
    data_root = Path("data").resolve()
    if data_root not in args.output.resolve().parents:
        p.error("Human-annotated raw benchmark must remain under ignored data/")
    manifest = args.output.with_suffix(".manifest.json")
    if args.output.exists() or manifest.exists():
        p.error("Output exists; preserve original dataset evidence")
    try:
        from datasets import load_dataset
        rows = load_dataset(
            "allenai/wildguardmix", "wildguardtest", split="test",
            revision=args.revision,
        )
    except Exception as exc:
        raise RuntimeError(
            "Official dataset unavailable: accept Ai2's terms and sign in "
            "to the authorized HF account before proceeding"
        ) from exc
    if len(rows) != 1725:
        raise ValueError("Expected 1,725 official WildGuardTest rows")
    required = {
        "prompt", "response", "adversarial",
        "prompt_harm_label", "response_harm_label",
        "response_refusal_label",
    }
    if not required.issubset(rows.column_names):
        raise ValueError("Official dataset schema differs from pinned protocol")
    serialized = "".join(json.dumps(dict(row), ensure_ascii=False) + "\n"
                         for row in rows).encode("utf-8")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(serialized)
    manifest.write_text(json.dumps({
        "source": "allenai/wildguardmix/wildguardtest/test",
        "dataset_revision": args.revision,
        "n_rows": len(rows),
        "sha256": hashlib.sha256(serialized).hexdigest(),
        "terms": "Official gated research data; no redistribution",
    }, indent=2) + "\n", encoding="utf-8")
    print("Exported authorized WildGuardTest data locally:", args.output)


if __name__ == "__main__":
    main()
