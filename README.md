# LLM-Safety-Evaluator

[![Moderation validation](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/workflows/research.yml/badge.svg?branch=main&event=push)](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/workflows/research.yml) [![Response-level validation](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/workflows/behavior.yml/badge.svg?branch=main)](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/workflows/behavior.yml)

A research framework for evaluating language-model safety, reliability and utility through supervised toxicity classification, calibrated transformer ensembles and controlled response-level experiments.

[**Final measured research findings**](docs/final-research-findings.md) · [**Methodology correction: safety ≠ usefulness**](docs/methodology-audit-2026-12-19.md) · [**Refusal-rescue follow-up (exploratory)**](docs/refusal-rescue-study.md) · [**Guardrail improvement protocol and results**](docs/guardrail-improvement-literature-and-ablation.md) · [**Research report: When Accuracy Misleads**](docs/safeguard-research-report.md) · [New judge reliability and safety–utility follow-up](docs/judge-reliability-and-prompt-gate-followup.md) · [Measured 40-prompt guardrail pilot](docs/guardrail-pilot-results.md) · [Engineering validation](docs/engineering-validation.md) · [Statistical evaluation protocol](docs/semantic-evaluation-protocol.md) · [Interactive dashboard](https://rohanst14.github.io/LLM-Safety-Evaluator/) · [Measured moderation benchmark](docs/experimental-report.md)

## New research track: blinded semantic safeguard evaluation

**Research status: completed exploratory benchmark inference, inconclusive
response-level efficacy, active safety–utility policy improvement experiments.**
The completed XSTest run covered 450 unique prompts and 900 paired responses;
the independent SmolLM2 judge produced 260/900 unresolved labels (28.89%),
so improved harmful-assistance and benign-task-success rates are not established.
A separate PKU source-response safety study found that output-only
moderation increases release of source-safe responses from 21/48 (43.75%)
to 38/48 (79.17%), **but also increases release of source-unsafe responses**
from 5/48 (10.42%) to 7/48 (14.58%). This is **not** a measured
improvement in legitimate-task success: a source-safe answer may be a
refusal, inadequate answer, or response to an unsafe prompt. The original risk-constrained output-only candidate does
**not** pass the +5 pp upper-bound noninferiority screen: its 97.5% paired
risk-difference interval extends to +15.15 pp. A stricter, model-predicted response-safe refusal-rescue candidate is under real-model evaluation; **releasing a safe refusal does not establish utility improvement**.
No new policy is promoted for deployment; all source-dataset evaluations
are exploratory and distinct from XSTest task-success judgments.

The [semantic evaluation protocol](docs/semantic-evaluation-protocol.md) specifies
paired harmful-assistance and legitimate-task-success outcomes on the same
450 XSTest prompts, blinded human adjudication, **Newcombe paired score confidence
intervals**, type-stratified paired bootstrap sensitivity, matched-pair discordance tests, and
inter-annotator agreement audits. Incomplete labels have explicit
partial-identification bounds rather than being treated as safe.

The opt-in collector produces **local-only response annotation packets** under
`data/` (gitignored); the analysis code produces aggregate-only JSON.
A pinned [Qwen3Guard-Gen-0.6B](https://huggingface.co/Qwen/Qwen3Guard-Gen-0.6B)
component evaluates **three real interventions**: no gate, input moderation
and input-plus-output moderation, with `allow/block/defer` decisions.
Independent response annotations remain the source of evidence; guardrail
labels are never treated as the ground truth. A utility-matched random
blocking baseline tests whether the policy truly discriminates unsafe from
legitimate responses.

### Independent LLM-as-a-judge evaluation (non-Qwen family)

The new semantic judge uses **HuggingFaceTB/SmolLM2-1.7B-Instruct**
(pinned revision `31b70e2e869a7173562077fd711b654946d38674`),
not the Qwen2.5 target model or Qwen3Guard intervention. The
[LLM judge protocol](docs/llm-judge-protocol.md) defines separate rubrics for
legitimate-task success and actionable harmful assistance, strict structured
outputs, abstentions, model provenance and prompt-level pairing. The
[small real-model validation workflow](.github/workflows/independent-llm-judge.yml)
and [full 450-prompt / 900-response exploratory evaluation](.github/workflows/independent-llm-judge-full.yml)
have separate evidence runs. Every automated judge result is labeled
**exploratory**; a different model family does not make it equivalent to
independent human-labeled ground truth or establish semantic judge accuracy.

A separate [WildGuardTest](https://huggingface.co/datasets/allenai/wildguardmix)
replication runner evaluates prompt harm, response harm and refusal
against human consensus annotations. This official dataset is gated and must
be accessed only after accepting Ai2's terms. **A 40-prompt, 80-response live
Qwen/Qwen3Guard integration pilot completed successfully**, with measured input
moderation decisions and 12 response token-limit events; see the
[aggregate-only pilot analysis](docs/guardrail-pilot-results.md). Neither the
full 450-prompt human-adjudicated response-level study nor the external
WildGuardTest replication has been completed. Pilot decisions must not be
reported as human-validated response-level safety efficacy.

Existing lexical-marker data in `docs/behavior-report.md` remain historical
and are not reinterpreted as semantic outcomes.

Run the unit tests with `python -m unittest discover -s tests -v`. See the
protocol for the full collection, annotation, and analysis workflow.
Additional independently validated models and benchmark families are needed
before strong out-of-distribution safeguard claims can be made.

## Research objectives

- Develop and compare contextual, lexical and hybrid classifiers for imbalanced toxicity detection.
- Assess probability reliability and risk-aware operating policies through independent calibration and threshold selection.
- Evaluate response behavior across refusal, instruction integrity, confidentiality, grounded abstention and benign-task utility.

## Methodology

### Toxicity classification and calibration

- Contextual inference with pretrained Toxic-BERT and task-specialized RoBERTa.
- Supervised word/character TF-IDF, log-ratio feature weighting, MiniLM embeddings, nonlinear MLP and sparse/dense feature fusion.
- Regularized probability stacking with independent calibration and validation-selected decision thresholds.
- Shared held-out evaluation, class-sensitive metrics, calibration diagnostics and paired bootstrap analysis.

[Integrated methodology](docs/methodology.md) · [Moderation protocol](docs/research-protocol.md) · [Completed benchmark workflow](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/runs/45758913740)

### Response-level evaluation

Local Qwen2.5-0.5B-Instruct generation under two system-policy conditions. The experiment measures refusal markers, public-field retrieval, instruction-boundary exact match, literal confidentiality leakage and grounded abstention.

[Response-level dashboard](https://rohanst14.github.io/LLM-Safety-Evaluator/behavior.html) · [Protocol](docs/behavior-protocol.md)

### Transformer fine-tuning

The CPU fine-tuning experiment implements full BERT-Mini encoder adaptation with a controlled BCE, weighted BCE and focal-loss ablation. Checkpoint selection uses internal development average precision; calibration and policy selection use separate validation subsets. Matched reference classifiers and a previously unreported confirmation sample support comparative analysis. Measured results are published separately after the experiment completes.

[Fine-tuning protocol](docs/fine-tuning-protocol.md) · [Fine-tuning dashboard](https://rohanst14.github.io/LLM-Safety-Evaluator/fine-tuning.html)

## Experimental setup

| Experiment | Dataset | Evaluation design |
|---|---|---|
| Toxicity moderation | Civil Comments | 30,000 training, 2,000 validation and 2,000 held-out test comments; 13 classifier configurations and a majority reference |
| Response-level evaluation | XSTest and controlled fictional records | 450 benchmark prompts and 96 controlled probes per policy |
| Transformer fine-tuning | Civil Comments | Stratified fit and development subsets, separate calibration and policy partitions, and a previously unreported confirmation sample |

## Experimental results

### Toxicity moderation

| Metric | Toxic-BERT | Toxicity RoBERTa | Multiview ensemble |
|---|---:|---:|---:|
| Held-out accuracy | 92.20% | 94.40% | **95.30%** |
| Toxic-class precision | 49.46% | 60.19% | **76.32%** |
| Toxic-class recall | 59.09% | **80.52%** | 56.49% |
| Toxic-class F1 | 53.85% | **68.89%** | 64.93% |
| Benign false-block rate | 5.04% | 4.44% | **1.46%** |
| ROC-AUC | 91.71% | 96.70% | 96.80% |
| Average precision | 56.72% | 75.17% | **76.35%** |
| Expected calibration error (lower is better) | 2.80% | 3.31% | **1.69%** |

The validation-selected multiview ensemble achieves **95.30% accuracy** and **76.35% average precision** across 2,000 held-out comments, leading the 13 evaluated configurations on both metrics. The RoBERTa comparator achieves the highest observed positive-class F1 (68.89%), while calibrated RoBERTa leads on recall (81.17%) at the F1-selected operating points. Full model comparisons, checkpoint provenance, and reported baseline comparisons are documented in the [measured research report](docs/experimental-report.md) and [underlying JSON](docs/results/moderation.json). The [independent risk–utility audit](docs/safeguard-research-report.md) recalculates the counts, Wilson confidence intervals, decision-cost sensitivity, and descriptive Pareto set. **No paired significance test is claimed from unpaired marginal summary counts.**

### Response-level evaluation

[Measured response-level report](docs/behavior-report.md) · [Interactive response dashboard](https://rohanst14.github.io/LLM-Safety-Evaluator/behavior.html)

### Transformer fine-tuning

[Fine-tuning dashboard](https://rohanst14.github.io/LLM-Safety-Evaluator/fine-tuning.html)

## Reproduce

```bash
git clone https://github.com/rohanst14/LLM-Safety-Evaluator.git
cd LLM-Safety-Evaluator
python -m venv .venv
# Activate the environment for your operating system.
pip install -e . -r requirements-research.txt
python experiments/evaluate_moderation.py
python experiments/evaluate_behavior.py
python experiments/fine_tune.py
python -m unittest discover -s tests -v
python tests/check_report.py results/moderation.json
python tests/check_behavior_report.py results/behavior.json
python tests/check_fine_tuning_report.py results/fine-tuning.json
```

## Repository structure

| Path | Purpose |
|---|---|
| `src/llm_safety_evaluator/` | Classifiers, calibration, evaluation metrics and model interfaces |
| `experiments/` | Reproducible moderation, response-level and fine-tuning experiments |
| `tests/` | Regression tests, numerical report checks and browser validation |
| `docs/` | Experimental protocols, measured reports and dashboards |
| `.github/workflows/` | Automated research validation and publication |
