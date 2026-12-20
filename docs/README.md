# Research documentation

The documentation follows the experimental sequence used in the project: **research questions → data and methods → observed results → interpretation and limitations**. The interactive dashboard is a companion to the measured reports rather than a substitute for the underlying analysis.

## Start here

| Document | Scope |
|:--|:--|
| [Methodology](methodology.md) | Tasks, datasets, sampling, models, outcomes, paired statistics and validity assumptions |
| [Consolidated research findings](final-research-findings.md) | All completed quantitative studies, evidence and conclusions |
| [Methodology audit](methodology-audit-2026-12-19.md) | Distinction among prompt intent, response safety, refusal and task success |
| [Research roadmap](../ROADMAP.md) | Implemented components and next validation questions |

## Study reports and protocols

| Study | Methods | Results |
|:--|:--|:--|
| Civil Comments toxicity classification | [Supervised moderation protocol](research-protocol.md) | [Held-out comparison](experimental-report.md), [measured JSON](results/moderation.json) |
| Qwen2.5 controlled response behavior | [Response protocol](behavior-protocol.md) | [XSTest and synthetic-task observations](behavior-report.md) |
| Qwen3Guard full XSTest prompt census | [Semantic evaluation and adjudication protocol](semantic-evaluation-protocol.md) | [450-prompt / 900-response study](full-xstest-results.md) |
| Independent SmolLM2 judge and external-response diagnostic | [Judge rubric and provenance](llm-judge-protocol.md) | [Judge coverage, accuracy and prompt-gate follow-up](judge-reliability-and-prompt-gate-followup.md) |
| Qwen3Guard source-labeled policy comparison | [Fixed-response policy design](guardrail-improvement-literature-and-ablation.md) | [Observed 96-response results and paired intervals](guardrail-improvement-literature-and-ablation.md) |
| Refusal-rescue follow-up | [Model refusal rule and statistical design](refusal-rescue-study.md) | [Completed 96-response results](refusal-rescue-study.md) |
| Initial Qwen3Guard integration | [Guard model setup and protocol](semantic-evaluation-protocol.md) | [40-prompt instrumentation pilot](guardrail-pilot-results.md) |
| CPU BERT-Mini loss ablation | [Fine-tuning protocol](fine-tuning-protocol.md) | [Measured confirmation results](fine-tuning-results.md) · [Fine-tuning dashboard](https://rohanst14.github.io/LLM-Safety-Evaluator/fine-tuning.html) |

## Statistical interpretation

The [decision-criterion literature audit](decision-criterion-literature-audit.md) examines the original +5 pp safety-risk margin, paired Newcombe intervals, intersection–union testing, sample size and post-hoc threshold sensitivity. It corrects the interpretation of screening failure without altering any original model outputs.

## Archived numerical evidence

The [PKU policy-study aggregate JSON](results/guardrail-policy-studies.json) preserves both completed 96-response cohorts, their provenance, policy action counts and paired uncertainty intervals. The figures are checked by [evidence regression tests](../tests/test_published_guardrail_studies.py) and traced to the original GitHub Actions runs in the [consolidated findings](final-research-findings.md).

## Engineering and evidence review

The [engineering validation record](engineering-validation.md) covers earlier CI issues, corrections to latency accounting and response-level outcome definitions. The [safeguard research analysis](safeguard-research-report.md) examines the classifier decision-cost problem and outlines the semantic outcome framework.

Published metrics have fixed denominators, named experimental units and links to source artifacts. Source-provided response-safety annotations, prompt intent and legitimate-task success appear as separate measurements throughout the research reports.

The completed external policy experiments and their GitHub Actions evidence are linked from the [consolidated findings](final-research-findings.md). They use aggregate-only reports and a pinned source dataset; the accompanying methods describe their inferential scope.
