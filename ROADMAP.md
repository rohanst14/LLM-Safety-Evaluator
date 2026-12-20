# Research scope and outstanding validation

This repository investigates **reliability** and **safety–utility trade-offs** in LLM moderation and safeguard evaluation. This roadmap distinguishes observed research results from open questions; it is not a list of completed deployment certifications.

## Implemented and evaluated

| Workstream | Evidence |
|:--|:--|
| Supervised moderation | Civil Comments comparison across 13 model configurations and a majority-class reference; class-sensitive evaluation, calibration and operating points. See [measured report](docs/experimental-report.md). |
| Response behavior | Matched Qwen2.5-0.5B-Instruct system-policy experiments on the full XSTest prompts and controlled synthetic-record probes. Refusal markers are lexical diagnostics, not semantic harmfulness labels. See [response report](docs/behavior-report.md). |
| Transformer adaptation | Reproducible CPU BERT-Mini fine-tuning and loss-ablation implementation. Consult the [fine-tuning protocol](docs/fine-tuning-protocol.md) for specific measurement and confirmation status. |
| Extended safeguard reliability study | XSTest input-guard decisions, independent LLM-judge reliability, and fixed-response Qwen3Guard policy ablations on PKU-SafeRLHF-10K. Code and reports currently reside on the [research branch](https://github.com/rohanst14/LLM-Safety-Evaluator/tree/research/semantic-safety-evaluation); [research synthesis](https://github.com/rohanst14/LLM-Safety-Evaluator/blob/research/semantic-safety-evaluation/docs/final-research-findings.md). |

## Open empirical questions

- **Semantic ground truth:** Obtain independently reviewed response-level harmful-assistance and legitimate-task-success outcomes, plus a distinct refusal annotation. Source response-safety labels cannot replace user-task-success labels.
- **Judge validity:** Replace or substantially improve the poorly validated small independent judge; report agreement, abstentions and slice-level errors against external references before relying on its efficacy estimates.
- **Safety–utility frontier:** Compare guardrail policies under a stated allowable-harm constraint and an explicit minimum level of correct task completion on a genuinely held-out cohort.
- **Generalization:** Evaluate model families, languages, difficult benign prompts, multi-turn attacks and distribution shift using disjoint prompts and controlled selection.
- **Deployment relevance:** Separately assess tool-use permission boundaries, latency, streaming, overrides and escalation. An offline full-response filter does not protect a system from actions taken before output moderation.

## Interpretation policy

A completed CI workflow establishes that a defined check or experiment ran successfully; it does **not** certify safety, semantic agreement or reproducibility outside the tested setup. Historical measured results are preserved, failures and negative findings are reported, and unmeasured outcomes are not inferred from proxy labels.

The project is an evaluation research framework, **not a production-certified moderation service**.
