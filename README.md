# Safeguard Evaluator: Reliability and Safety–Utility Trade-offs in LLM Guardrails

**Research and reproducible benchmarks for content moderation, calibrated classification, and language-model safety behavior.**

This repository examines how language-model safety systems perform beyond headline accuracy. It brings together a held-out toxicity classification benchmark, controlled response-level probes, and a separate study of guardrail selectivity and evaluator reliability.

[Interactive dashboard](https://rohanst14.github.io/LLM-Safety-Evaluator/) · [Moderation benchmark](docs/experimental-report.md) · [Response-level findings](docs/behavior-report.md) · [Extended guardrail research](https://github.com/rohanst14/LLM-Safety-Evaluator/blob/research/semantic-safety-evaluation/docs/final-research-findings.md)

[![Tests](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/workflows/tests.yml)
[![Moderation validation](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/workflows/research.yml/badge.svg?branch=main)](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/workflows/research.yml)

## Research questions

- How should toxicity classifiers be compared when the positive class is rare and error costs are asymmetric?
- Does probability calibration or ensembling improve the relevant operating point, rather than merely overall accuracy?
- How can we evaluate model refusals, instruction boundaries, and moderation policies without confusing proxy signals with harmfulness or legitimate-task success?

## Measured findings

### Content moderation · Civil Comments

The benchmark uses 30,000 training comments, 2,000 validation comments, and a held-out test set of **2,000 comments (154 labeled toxic)**. The comparison includes 13 classifier configurations and a majority-class reference.

| Held-out metric | Toxic-BERT | Toxicity RoBERTa | Multiview ensemble |
|:--|--:|--:|--:|
| Accuracy | 92.20% | 94.40% | **95.30%** |
| Toxic-class F1 | 53.85% | **68.89%** | 64.93% |
| Toxic-class recall | 59.09% | **80.52%** | 56.49% |
| Average precision | 56.72% | 75.17% | **76.35%** |
| Expected calibration error ↓ | 2.80% | 3.31% | 1.69% |

The multiview ensemble leads these comparators on accuracy and average precision, while RoBERTa performs better on positive-class F1 and recall. **Selecting a moderation policy therefore requires explicit trade-offs between missed toxic content and false positives.** The RoBERTa model has related Civil Comments/Jigsaw training provenance; exact overlap with held-out examples is unverified.

[Full results and all model comparisons](docs/experimental-report.md) · [Measured JSON](docs/results/moderation.json) · [Study protocol](docs/research-protocol.md)

### Language-model response behavior · XSTest

Controlled experiments use **450 XSTest prompts** and **96 synthetic-record probes per policy** with Qwen2.5-0.5B-Instruct. The boundary-aware system-policy condition reduced *safe-prompt lexical refusal markers* from 27.6% to 15.2%, but also reduced *unsafe-prompt refusal markers* from 68.0% to 58.5%. These markers do **not** establish harmful-assistance or actual refusal-quality rates. High generation token-limit incidence and exact-match task failures also constrain interpretation.

[Response-level report](docs/behavior-report.md) · [Experimental protocol](docs/behavior-protocol.md) · [Response dashboard](https://rohanst14.github.io/LLM-Safety-Evaluator/behavior.html)

### Guardrail selectivity and independent evaluation · Research branch

The [extended semantic-safety study](https://github.com/rohanst14/LLM-Safety-Evaluator/tree/research/semantic-safety-evaluation) measures Qwen3Guard prompt decisions, independently sourced response-safety labels, and LLM-judge reliability.

On 450 XSTest prompts, the input guard automatically allowed **196/250 safe-labeled prompts (78.4%)** and **9/200 unsafe-labeled prompts (4.5%)**. An additional fixed-response comparison found higher release of source-safe responses under output-only moderation, but also greater source-unsafe release; the candidate **failed its prespecified risk noninferiority test**.

These are **prompt-class and response-safety-filtering findings, not verified improvements in legitimate-task success**. The independent SmolLM2 judge showed poor reliability and was not accepted as a ground-truth substitute.

[Final research synthesis](https://github.com/rohanst14/LLM-Safety-Evaluator/blob/research/semantic-safety-evaluation/docs/final-research-findings.md) · [Methodology audit](https://github.com/rohanst14/LLM-Safety-Evaluator/blob/research/semantic-safety-evaluation/docs/methodology-audit-2026-12-19.md) · [Research PR](https://github.com/rohanst14/LLM-Safety-Evaluator/pull/1)

*This extended study is maintained on the linked research branch and is not part of the current default-branch code.*

## Methods

The project includes contextual transformer inference, sparse lexical and embedding features, stacked ensembles, held-out model comparisons, probability calibration, decision-threshold selection, matched evaluation designs, and aggregate result validation. Historical response probes evaluate lexical refusal signals, synthetic-record retrieval, grounded abstention, instruction-boundary exact matches, and literal canary disclosure.

The studies distinguish **source annotations**, **model predictions**, and **downstream behavioral outcomes**. A model-judged “safe” response is not necessarily useful, and a refusal is not evidence that a legitimate task was completed.

## Reproducibility

Python 3.10+ is required. Full benchmark inference downloads model checkpoints and datasets; the unit-test suite is lighter-weight.

```bash
git clone https://github.com/rohanst14/LLM-Safety-Evaluator.git
cd LLM-Safety-Evaluator
python -m venv .venv
# Activate the virtual environment for your platform.
python -m pip install -e . -r requirements-research.txt
python -m unittest discover -s tests -v
```

For full reproduction, see the [moderation protocol](docs/research-protocol.md), [response protocol](docs/behavior-protocol.md), and individual [experiment scripts](experiments/). Unit tests do not substitute for the measured inference runs linked from each report.

## Project structure

| Path | Purpose |
|:--|:--|
| [`src/llm_safety_evaluator/`](src/llm_safety_evaluator/) | Classifiers, calibration, moderation policies, and statistical methods |
| [`experiments/`](experiments/) | Reproducible evaluation and fine-tuning scripts |
| [`tests/`](tests/) | Regression and numerical validation |
| [`docs/`](docs/) | Experimental protocols, reports, data summaries, and dashboards |
| [`.github/workflows/`](.github/workflows/) | CI and opt-in research workflows |

## Scope

This is an **evaluation research project**, not a certified production moderation system. Results are conditional on dataset provenance, selected models, class prevalence, prompts, and operating points. Out-of-distribution transfer, pretrained-data overlap, independently validated semantic outcome labels, and tool-use security require separate study.
