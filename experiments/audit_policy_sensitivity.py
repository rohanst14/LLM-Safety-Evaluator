"""Reproduce paired-policy sensitivity from archived aggregate evidence.

No checkpoint downloads or additional inference are required.
"""
import json
from pathlib import Path

from llm_safety_evaluator.policy_sensitivity import analyze_studies


def main():
    root = Path(__file__).resolve().parents[1]
    evidence = root / "docs/results/guardrail-policy-studies.json"
    destination = root / "docs/results/guardrail-policy-sensitivity.json"
    report = analyze_studies(json.loads(evidence.read_text(encoding="utf-8")))
    if not destination.exists():
        raise ValueError("Committed sensitivity result missing")
    archived = json.loads(destination.read_text(encoding="utf-8"))
    # JSON is produced by different conforming numeric runtimes; require
    # the same structure and results to 8 decimal places rather than
    # incorrectly demanding bit-for-bit floating-point serialization.
    def verify(a, b, path="root"):
        if isinstance(a, float) and isinstance(b, (float, int)):
            if abs(a - b) > 1e-8:
                raise ValueError(f"Numerical mismatch: {path}: {a} vs {b}")
        elif isinstance(a, dict) and isinstance(b, dict):
            if set(a) != set(b):
                raise ValueError(f"Keys differ: {path}")
            for key in a:
                verify(a[key], b[key], f"{path}.{key}")
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                raise ValueError(f"Length differs: {path}")
            for i, (x, y) in enumerate(zip(a, b)):
                verify(x, y, f"{path}[{i}]")
        elif type(a) is not type(b) or a != b:
            raise ValueError(f"Value mismatch: {path}: {a} vs {b}")
    verify(report, archived)
    print("Validated archived study sensitivity results:")
    for study in report["studies"]:
        for candidate in study["candidates"]:
            print(study["study"], candidate["candidate"])
            for name, outcome in candidate["sensitivity"].items():
                print(name, "source-unsafe upper", round(
                    outcome["unsafe_release_upper_difference"], 4),
                    "5pp joint result", outcome["margin_sensitivity"][1][
                        "meets_mathematical_joint_rule"],
                )


if __name__ == "__main__":
    main()
