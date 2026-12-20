# Documentation

Safeguard Evaluator's documentation is organized around the experimental design, reproducibility, and observed findings.

| Study | Methodology | Results |
|:--|:--|:--|
| Civil Comments moderation | [Research protocol](research-protocol.md) | [Held-out classifier comparison](experimental-report.md) · [Measured JSON](results/moderation.json) |
| Controlled Qwen2.5 response behavior | [Response evaluation protocol](behavior-protocol.md) | [XSTest and synthetic-record findings](behavior-report.md) |
| CPU BERT-Mini fine-tuning | [Training and validation protocol](fine-tuning-protocol.md) | [Measured confirmation results](fine-tuning-results.md) · [Fine-tuning dashboard](https://rohanst14.github.io/LLM-Safety-Evaluator/fine-tuning.html) |
| Extended guardrail reliability research | [Integrated methodology](methodology.md) | [Research findings](https://github.com/rohanst14/LLM-Safety-Evaluator/blob/research/semantic-safety-evaluation/docs/final-research-findings.md) |

The [integrated methodology](methodology.md) distinguishes supervised toxicity classification, lexical response diagnostics, source-response safety labels, and adjudicated task outcomes. The [expanded documentation index](https://github.com/rohanst14/LLM-Safety-Evaluator/blob/research/semantic-safety-evaluation/docs/README.md) on the research branch covers the additional Qwen3Guard and independent-judge studies.

The [interactive dashboard](https://rohanst14.github.io/LLM-Safety-Evaluator/) visualizes the published benchmark results; numerical definitions, provenance and assumptions are maintained in the corresponding study reports.
