# Safeguard Evaluator

**Reliability and Safety–Utility Trade-offs in LLM Guardrails**

Safeguard Evaluator is a research-oriented evaluation framework for studying how language-model moderation systems make decisions—and how reliably those decisions can be assessed.

The project brings together supervised toxicity classification, controlled language-model response evaluations, and guardrail policy comparisons. Its emphasis is on **reproducible experiments, clear outcome definitions, and transparent uncertainty**, rather than treating a high block rate as evidence of a safer system.

[**Interactive Dashboard**](https://rohanst14.github.io/LLM-Safety-Evaluator/) · [**Methodology**](docs/methodology.md) · [**Research Findings**](https://github.com/rohanst14/LLM-Safety-Evaluator/blob/research/semantic-safety-evaluation/docs/final-research-findings.md)

## Research scope

The evaluation framework supports three complementary lines of investigation:

- **Moderation reliability:** comparing contextual and lexical classifiers, calibrated ensembles, and decision thresholds under class imbalance.
- **LLM behavior:** evaluating refusal signals, instruction boundaries, grounded abstention, and controlled response tasks.
- **Guardrail evaluation:** examining prompt screening, response filtering, abstentions, and the limitations of model-based safety judges.

A central methodological distinction is that **prompt harmfulness, response safety, refusal, and successful task completion are different outcomes**. The project evaluates the available evidence for each without assuming one is a substitute for another.

## Documentation

| Resource | Contents |
|:--|:--|
| [Methodology](docs/methodology.md) | Research questions, datasets, model configurations, evaluation design, metrics, and statistical methods |
| [Research findings](https://github.com/rohanst14/LLM-Safety-Evaluator/blob/research/semantic-safety-evaluation/docs/final-research-findings.md) | Completed experiments, measured outcomes, uncertainty, and limitations |
| [Moderation benchmark](docs/experimental-report.md) | Full classifier comparison and provenance |
| [Response behavior study](docs/behavior-report.md) | Controlled LLM behavior experiment and interpretation |
| [Interactive dashboard](https://rohanst14.github.io/LLM-Safety-Evaluator/) | Explore published benchmark data and visualizations |

The extended semantic-safety experiments are maintained on the [research branch](https://github.com/rohanst14/LLM-Safety-Evaluator/tree/research/semantic-safety-evaluation) and reviewed in [PR #1](https://github.com/rohanst14/LLM-Safety-Evaluator/pull/1).

## Getting started

Requires Python 3.10+. Running the full research experiments also requires the dataset and model dependencies described in the methodology.

```bash
git clone https://github.com/rohanst14/LLM-Safety-Evaluator.git
cd LLM-Safety-Evaluator
python -m venv .venv
# Activate the virtual environment for your operating system.
python -m pip install -e . -r requirements-research.txt
python -m unittest discover -s tests -v
```

For the extended guardrail research code, check out `research/semantic-safety-evaluation`. Experiment-specific reproduction commands and pinned revisions are documented alongside their results.

## Repository structure

- `src/llm_safety_evaluator/` — model interfaces, evaluation metrics, and statistical methods
- `experiments/` — reproducible evaluation and model-inference scripts
- `tests/` — unit, regression, and result-validation checks
- `docs/` — protocols, research reports, and dashboard source
- `.github/workflows/` — CI and research workflows

**Scope:** This is an evaluation research project, not a certified production guardrail. Interpretations and unresolved validation questions are documented with the corresponding experiments.
