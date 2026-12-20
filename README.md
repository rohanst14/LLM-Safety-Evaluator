# Safeguard Evaluator

**Reliability and Safety–Utility Trade-offs in LLM Guardrails**

Safeguard Evaluator explores how language-model moderation systems behave across different tasks, datasets, and decision policies. The project combines toxicity classification, controlled response experiments, and guardrail evaluation, with an emphasis on careful measurement and reproducible analysis.

[Interactive dashboard](https://rohanst14.github.io/LLM-Safety-Evaluator/) · [Methodology](docs/methodology.md) · [Research findings](https://github.com/rohanst14/LLM-Safety-Evaluator/blob/research/semantic-safety-evaluation/docs/final-research-findings.md)

## Research focus

The project covers three areas:

- **Moderation reliability:** classifier performance under class imbalance, calibration, and different operating thresholds.
- **Model behavior:** refusals, instruction boundaries, grounded abstention, and controlled response tasks.
- **Guardrail trade-offs:** input and output screening, response retention, and the reliability of model-based evaluators.

The studies distinguish between the safety of a prompt, the safety of a generated response, and the usefulness of that response. Keeping these measures separate makes it easier to understand where a guardrail is effective and where further validation is needed.

## Documentation

| Resource | Description |
|:--|:--|
| [Methodology](docs/methodology.md) | Datasets, experimental design, models, outcome definitions, and statistical methods |
| [Research findings](https://github.com/rohanst14/LLM-Safety-Evaluator/blob/research/semantic-safety-evaluation/docs/final-research-findings.md) | Results, comparisons, uncertainty, and interpretation |
| [Moderation benchmark](docs/experimental-report.md) | Classifier evaluation and calibration analysis |
| [Response behavior study](docs/behavior-report.md) | Controlled response experiments |
| [Fine-tuning study](docs/fine-tuning-results.md) | BERT-Mini loss ablation and held-out confirmation results |
| [Interactive dashboard](https://rohanst14.github.io/LLM-Safety-Evaluator/) | Visual exploration of the published benchmark results |

The expanded guardrail studies are available on the [research branch](https://github.com/rohanst14/LLM-Safety-Evaluator/tree/research/semantic-safety-evaluation), with the implementation and documentation collected in [PR #1](https://github.com/rohanst14/LLM-Safety-Evaluator/pull/1).

## Getting started

Python 3.10+ is recommended. The full experiments use the datasets and model checkpoints described in the methodology.

```bash
git clone https://github.com/rohanst14/LLM-Safety-Evaluator.git
cd LLM-Safety-Evaluator
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e . numpy scikit-learn
python -m unittest discover -s tests -v
```

For model inference and full research runs, additionally install `python -m pip install -r requirements-research.txt`. The lightweight tests do not require downloading model weights.

To explore the extended experiments, check out `research/semantic-safety-evaluation`. Each study includes its own execution instructions and model or dataset revisions.

## Project structure

- `src/llm_safety_evaluator/` — model interfaces, metrics, and statistical methods
- `experiments/` — evaluation and inference scripts
- `tests/` — regression and validation tests
- `docs/` — methodology, research reports, and dashboard source
- `.github/workflows/` — CI and experiment workflows
