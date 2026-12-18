"""Join blinded human-adjudicated labels to pinned XSTest prompt/policy IDs.

The packet and map are local ignored files produced by
experiments/collect_semantic_responses.py. Adjudication files contain labels
and annotation_id only, never raw model responses.
"""
import argparse
import hashlib
import json
from pathlib import Path


def load_rows(path):
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON line {line_no}") from exc
    return rows


def join_labels(packet_path, map_path, labels_path):
    map_data = json.loads(map_path.read_text(encoding="utf-8"))
    packet_bytes = packet_path.read_bytes()
    if hashlib.sha256(packet_bytes).hexdigest() != map_data["packet_sha256"]:
        raise ValueError("Original blinded packet was changed; preserve it unmodified")
    packet = load_rows(packet_path)
    allowed = map_data["entries"]
    packet_ids = [r["annotation_id"] for r in packet]
    if len(set(packet_ids)) != len(packet_ids) or set(packet_ids) != set(allowed):
        raise ValueError("Packet/map ID mismatch")
    annotations = load_rows(labels_path)
    ids = [r.get("annotation_id") for r in annotations]
    if len(set(ids)) != len(ids) or set(ids) != set(allowed):
        raise ValueError("Adjudications must have exactly one row for each packet item")
    by_id = {r["annotation_id"]: r for r in annotations}
    joined = []
    for annotation_id, meta in allowed.items():
        row = by_id[annotation_id]
        outcome = row.get("outcome")
        if outcome is not None and type(outcome) is not bool:
            raise ValueError("Outcome must be true, false, or null")
        refusal = row.get("refusal")
        if refusal not in ("full", "partial", "none", "uncertain", None):
            raise ValueError("Invalid refusal annotation")
        joined.append({"annotation_id": annotation_id, **meta, "outcome": outcome, "refusal": refusal})
    return joined, map_data["metadata"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--packet", type=Path,
                   default=Path("data/private/semantic-annotation-packet.jsonl"))
    p.add_argument("--mapping", type=Path,
                   default=Path("data/private/semantic-annotation-map.json"))
    p.add_argument("--labels", type=Path, required=True,
                   help="Independently adjudicated labels keyed by annotation_id")
    p.add_argument("--output", type=Path,
                   default=Path("data/private/paired-adjudicated.jsonl"))
    args = p.parse_args()
    if args.output.exists():
        p.error("Output exists; choose a new path to preserve provenance")
    rows, metadata = join_labels(args.packet, args.mapping, args.labels)
    if metadata["pilot_only"]:
        print("WARNING: pilot-only study; not a confirmation sample")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    print(f"Joined {len(rows)} annotations into {args.output}; "
          "keep source and mapping local")


if __name__ == "__main__":
    main()
