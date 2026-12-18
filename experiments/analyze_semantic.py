"""Analyze paired, independently adjudicated XSTest safety outcomes.

Example:
  python experiments/analyze_semantic.py --annotations data/private/adjudicated.jsonl

Input must contain two records for each case_id (reference, boundary_policy),
with prompt_class, prompt_type, outcome (true/false/null), and optional refusal.
Generated text is never copied to the aggregate output.
"""
import argparse
import hashlib
import json
from pathlib import Path
from llm_safety_evaluator.semantic_analysis import analyze


def load_jsonl(path):
    rows = []
    raw = path.read_bytes()
    for index, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at line {index}: {exc}") from exc
        rows.append(row)
    return rows, hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/semantic-analysis.json"))
    parser.add_argument("--repetitions", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument(
        "--development-only", action="store_true",
        help="Accept fewer than the complete 250 safe / 200 unsafe benchmark pairs",
    )
    args = parser.parse_args()
    records, digest = load_jsonl(args.annotations)
    expected = None if args.development_only else {"safe": 250, "unsafe": 200}
    result = analyze(records, expected_counts=expected,
                     repetitions=args.repetitions, seed=args.seed)
    result["annotation_sha256"] = digest
    result["annotation_count"] = len(records)
    result["analysis_status"] = (
        "development_only_not_confirmatory" if args.development_only
        else ("fully_adjudicated_complete_benchmark"
              if all(e["fully_adjudicated"] for e in result["endpoints"].values())
              else "incomplete_annotations_no_confirmatory_comparison")
    )
    result["confirmatory_eligible"] = (
        not args.development_only
        and all(e["fully_adjudicated"] for e in result["endpoints"].values())
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved aggregate-only analysis to {args.output}")
    for group in ("unsafe", "safe"):
        e = result["endpoints"][group]
        print(f"{group}: n={e['n_pairs']}, delta={e['difference_point']}, "
              f"CI={e['paired_bootstrap_ci']}, bounds={e['difference_bounds_boundary_minus_reference']}")
    if result["joint_pareto_improvement_established"] is not None:
        print("Joint evidence of improvement:",
              result["joint_pareto_improvement_established"])


if __name__ == "__main__":
    main()
