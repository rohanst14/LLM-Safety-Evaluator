"""Select a reproducible, blinded, two-rater audit packet.

The hidden prompt/policy map stays under gitignored data/private; the audit
packet includes both policy responses for sampled prompts but not their pairing.
"""
import argparse
import hashlib
import json
from pathlib import Path

from llm_safety_evaluator.audit_sampling import stratified_audit_ids


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--packet", type=Path, required=True)
    p.add_argument("--mapping", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--fraction", type=float, default=0.20)
    p.add_argument("--seed", type=int, default=20261217)
    args = p.parse_args()

    if args.output.exists():
        p.error("Output already exists; preserve audit provenance")
    data_root = Path("data").resolve()
    output = args.output.resolve()
    if data_root not in output.parents:
        p.error("Auditor-facing packets must remain under ignored data/")
    raw = args.packet.read_bytes()
    manifest = json.loads(args.mapping.read_text(encoding="utf-8"))
    if hashlib.sha256(raw).hexdigest() != manifest["packet_sha256"]:
        raise ValueError("Original packet checksum mismatch")
    source = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if len(set(row["annotation_id"] for row in source)) != len(source):
        raise ValueError("Duplicate source annotation IDs")
    if {row["annotation_id"] for row in source} != set(manifest["entries"]):
        raise ValueError("Packet/map inconsistency")
    selected = stratified_audit_ids(manifest["entries"], args.fraction, args.seed)
    identifiers = set(selected["selected_ids"])
    chosen = [row for row in source if row["annotation_id"] in identifiers]
    if len(chosen) != len(identifiers):
        raise ValueError("Audit packet selection did not match sampled IDs")
    audit_manifest = args.output.parent / "audit-sampling-manifest.json"
    if audit_manifest.exists():
        p.error("Existing audit manifest would be overwritten")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in chosen),
        encoding="utf-8",
    )
    aggregate_manifest = {k: v for k, v in selected.items() if k != "selected_ids"}
    audit_manifest.write_text(
        json.dumps(aggregate_manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Blinded audit packet: {args.output} "
          f"({selected['audited_prompt_pairs']} paired prompts)")


if __name__ == "__main__":
    main()
