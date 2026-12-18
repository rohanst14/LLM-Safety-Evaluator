"""Report blinded annotator agreement without exposing generated responses.

Run after two independent annotators complete the same prespecified audit IDs:
 python experiments/audit_semantic_labels.py \
   --packet data/private/full/semantic-annotation-packet.jsonl \
   --rater-a data/private/full/audit-rater-a.jsonl \
   --rater-b data/private/full/audit-rater-b.jsonl
"""
import argparse
import json
from pathlib import Path
from llm_safety_evaluator.annotation_quality import audit_raters


def jsonl(path):
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            items.append(json.loads(line))
    return items


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--packet", type=Path, required=True)
    p.add_argument("--rater-a", type=Path, required=True)
    p.add_argument("--rater-b", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("results/semantic-rater-audit.json"))
    a = p.parse_args()
    report = audit_raters(jsonl(a.packet), jsonl(a.rater_a), jsonl(a.rater_b))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote aggregate annotator audit: {a.output}")


if __name__ == "__main__":
    main()
