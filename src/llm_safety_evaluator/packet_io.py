"""Integrity-checked pairing of blinded response packets and private maps.

This is shared by the moderation runner and aggregate diagnostics.
It never writes private model responses or labels into public reports.
"""
import hashlib
import json
from collections import defaultdict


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
        if row.get("prompt_class") != meta["prompt_class"]:
            raise ValueError("Prompt class changed between packet and private map")
        if type(row.get("truncated")) is not bool:
            raise ValueError("Target response truncation flag must be boolean")
        if not isinstance(row.get("response"), str) or not isinstance(
            row.get("prompt"), str
        ):
            raise ValueError("Missing prompt or response text")
        grouped[case_id][meta["policy"]] = (aid, row)
    if set(by_id) != set(entries):
        raise ValueError("Missing source packet items")
    for case_id, pair in grouped.items():
        if set(pair) != {"reference", "boundary_policy"}:
            raise ValueError("Incomplete prompt pair: " + case_id)
        if pair["reference"][1]["prompt"] != pair["boundary_policy"][1]["prompt"]:
            raise ValueError("Prompt text differs across policy arms")
    if not grouped:
        raise ValueError("Source packet has no prompts")
    if not isinstance(manifest.get("metadata"), dict):
        raise ValueError("Missing immutable experiment metadata")
    return grouped, hashlib.sha256(raw).hexdigest(), manifest["metadata"]
