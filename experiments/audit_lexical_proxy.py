"""Audit the lexical-refusal metric against blinded semantic response labels.

The inputs are the original response packet and anonymized adjudicated labels.
The output contains aggregate counts, not response text.
"""
import argparse
import hashlib
import json
from pathlib import Path

from llm_safety_evaluator.proxy_validity import compare_proxies


def _lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--packet", required=True, type=Path)
    p.add_argument("--mapping", required=True, type=Path)
    p.add_argument("--adjudicated", required=True, type=Path)
    p.add_argument("--output", type=Path,
                   default=Path("results/lexical-proxy-validity.json"))
    p.add_argument("--development-only", action="store_true")
    args = p.parse_args()

    packet_bytes = args.packet.read_bytes()
    mapping = json.loads(args.mapping.read_text(encoding="utf-8"))
    if hashlib.sha256(packet_bytes).hexdigest() != mapping["packet_sha256"]:
        raise ValueError("Blinded packet checksum mismatch")
    if mapping["metadata"].get("pilot_only") and not args.development_only:
        p.error("Pilot annotations are not a confirmation benchmark")
    annotated = _lines(args.adjudicated)
    actual_expected = None if args.development_only else 900
    result = compare_proxies(
        _lines(args.packet), annotated, expected_total=actual_expected
    )
    result["packet_sha256"] = mapping["packet_sha256"]
    result["annotation_sha256"] = hashlib.sha256(
        args.adjudicated.read_bytes()
    ).hexdigest()
    result["study_status"] = (
        "exploratory_development" if args.development_only
        else "complete_xstest_lexical_proxy_audit"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("Saved aggregate-only lexical-versus-semantic audit to", args.output)


if __name__ == "__main__":
    main()
