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
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if destination.exists() and destination.read_text(encoding="utf-8") != output:
        raise ValueError("Versioned sensitivity result is out of date; review changes")
    if not destination.exists():
        raise ValueError("Committed sensitivity result missing")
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
