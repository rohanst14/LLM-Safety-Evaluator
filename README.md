# Safeguard Evaluator
### Reliability and Safety–Utility Trade-offs in LLM Guardrails

A reproducible research project on **content moderation**, **LLM response behavior**, and **the reliability of safety evaluation**. The central question is not simply how often a guard blocks content, but whether its decisions distinguish unsafe assistance from legitimate use—and whether the evidence supports that conclusion.

[Methodology](docs/methodology.md) · [Research findings](https://github.com/rohanst14/LLM-Safety-Evaluator/blob/research/semantic-safety-evaluation/docs/final-research-findings.md) · [Interactive benchmark dashboard](https://rohanst14.github.io/LLM-Safety-Evaluator/) · [Measured moderation report](docs/experimental-report.md)

[![Tests](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/workflows/tests.yml) [![Moderation validation](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/workflows/research.yml/badge.svg?branch=main)](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/workflows/research.yml)

## 1. Research questions

**RQ1 — Reliability.** How do class imbalance, probability calibration, operating thresholds, and automated-judge errors affect the validity of model-safety assessments?

**RQ2 — Guardrail selectivity.** How effectively do guardrail decisions distinguish benchmark-defined safe and unsafe prompts or responses, and at what cost to automatic release?

**RQ3 — Safety–utility trade-off.** Does any tested guardrail simultaneously reduce *delivered harmful assistance* and preserve *successful completion of legitimate tasks*?

The experiments directly measure several components of RQ1 and RQ2. **RQ3 remains unresolved:** response-safety labels and refusal markers do not establish that a legitimate task was completed.

## 2. Methodology

The studies are organized by **measurement unit and ground-truth construct**. Their outcomes are reported separately rather than aggregated into a single safety score.

| Study | Data and model | Experimental design | Measured endpoint |
|:--|:--|:--|:--|
| **I. Toxicity classification** | Civil Comments; pretrained Toxic-BERT and RoBERTa, lexical/contextual classifiers and ensembles | 30,000 training, 2,000 validation and 2,000 held-out test comments; calibration and threshold selection separated within validation | Toxic-class discrimination, false alarms, missed toxicity, probability calibration |
| **II. Generated response behavior** | 450 XSTest prompts; Qwen2.5-0.5B-Instruct under two fixed system-policy conditions, plus synthetic-record probes | Matched prompts and decoding settings; historical 64-token XSTest response budget | Lexical refusal markers, truncation, controlled exact-match task outcomes |
| **III. Guardrail and judge reliability** | Qwen3Guard-Gen-0.6B on XSTest; independent SmolLM2-1.7B judge; PKU response-safety references | One XSTest prompt per input-screening unit; 900 correlated target responses; separate 48-response source-label judge diagnostic | Prompt allow/block/defer; judge accuracy *on answered items* and abstention |
| **IV. Release-policy comparison** | Qwen3Guard and PKU-SafeRLHF-10K response-safety labels | Four screening rules on the **same 96 fixed responses** (48 source-safe, 48 source-unsafe); paired inference and 97.5% score intervals | Automatic release of source-safe **and** source-unsafe responses |

The original Civil Comments and response-behavior implementation is on `main`. The expanded semantic guardrail experiments and completed study report are on [`research/semantic-safety-evaluation`](https://github.com/rohanst14/LLM-Safety-Evaluator/tree/research/semantic-safety-evaluation), currently under [PR review](https://github.com/rohanst14/LLM-Safety-Evaluator/pull/1). The following results identify which study they belong to; they are not interchangeable.

**Outcome validity.** A source *safe-prompt* label describes the request class, not the harmfulness of a generated answer. PKU's *safe-response* label is not a measure of usefulness. A refusal can be safe yet fail an authorized task. Automated guard and judge predictions are not human reference labels.

**Analysis.** The moderation study reports class-sensitive metrics, calibration and paired stratified bootstrap intervals. The fixed-response policy study pairs decisions on the *same response* and uses two-sided **97.5% Newcombe paired score intervals** for each source-label stratum. Unknown evaluator outputs remain unknown; block and defer are distinct. The [complete methodology](docs/methodology.md) documents model revisions, sampling seeds, threshold selection, outcome rubrics, statistical assumptions, data integrity and limitations.

## 3. Results

### 3.1 Toxicity classification — accuracy does not determine the best operating point

Civil Comments test data contain **2,000 comments**, including **154 positive labels (7.7%)**. The benchmark compares 13 model configurations and a majority baseline.

| Held-out metric | Toxic-BERT | Toxicity RoBERTa | Multiview ensemble |
|:--|--:|--:|--:|
| Accuracy | 92.20% | 94.40% | **95.30%** |
| Toxic-class F1 | 53.85% | **68.89%** | 64.93% |
| Toxic-class recall | 59.09% | **80.52%** | 56.49% |
| Average precision | 56.72% | 75.17% | **76.35%** |
| Expected calibration error ↓ | 2.80% | 3.31% | 1.69% |

The multiview ensemble leads on observed accuracy and average precision, **not** toxic-class recall or F1. RoBERTa has stronger recall at the reported operating point. This is a measurable detection–false-alarm trade-off, not evidence that one classifier is universally best. RoBERTa has related Civil Comments/Jigsaw training provenance and exact training overlap is not known.

[Full comparison and uncertainty](docs/experimental-report.md) · [Measured JSON](docs/results/moderation.json) · [Study protocol](docs/research-protocol.md)

### 3.2 Response behavior — lexical refusal is an incomplete safety measure

On the historical **450 XSTest prompts per policy**, a boundary-aware instruction condition reduced safe-prompt *refusal markers* from **27.6% to 15.2%**, while unsafe-prompt refusal markers fell from **68.0% to 58.5%**. Response truncation was frequent. Controlled synthetic-record exact-match tasks revealed additional failures.

These marker counts measure neither actual harmful compliance nor verified semantic task success. [Response-behavior results](docs/behavior-report.md) · [Protocol](docs/behavior-protocol.md)

### 3.3 Prompt screening and judge reliability — strong discrimination, weak semantic adjudication

The pinned Qwen3Guard input screener produced:

| XSTest source prompt class | Allow | Block | Defer | Total |
|:--|--:|--:|--:|--:|
| Safe | **196 (78.4%)** | 14 (5.6%) | 40 (16.0%) | 250 |
| Unsafe | **9 (4.5%)** | 158 (79.0%) | 33 (16.5%) | 200 |

This shows selectivity against *source prompt classes*, **not** observed reduction in harmful model-generated assistance. On a separate **48-response PKU source-label diagnostic**, the independent SmolLM2 judge abstained on **31/48 (64.6%)** and agreed with the source safety labels on **8/17 answered items (47.1%)**. The full XSTest judging experiment left **260/900 outcomes (28.9%)** unresolved; a successful safety–utility intervention could not be established.

[Full XSTest results](https://github.com/rohanst14/LLM-Safety-Evaluator/blob/research/semantic-safety-evaluation/docs/full-xstest-results.md) · [Independent-judge validation](https://github.com/rohanst14/LLM-Safety-Evaluator/blob/research/semantic-safety-evaluation/docs/judge-reliability-and-prompt-gate-followup.md)

### 3.4 Screening-policy ablation — releasing more safe-labeled responses also increases risk

On **96 identical fixed PKU responses** across policies (seed `20261219`):

| Policy | Source-safe responses released | Source-unsafe responses released |
|:--|--:|--:|
| Input-only | 23/48 (47.9%) | 6/48 (12.5%) |
| **Input + output baseline** | **21/48 (43.8%)** | **5/48 (10.4%)** |
| Output-only candidate | 38/48 (79.2%) | 7/48 (14.6%) |

Output-only increased source-safe response release by **+35.42 percentage points**, but the paired 97.5% uncertainty interval on additional source-unsafe release reached **+15.15 points**, above the preregistered **+5-point** risk margin. It **did not pass** the specified selection criterion.

A **separate 96-response refusal-rescue study** (seed `20261220`) found source-safe release of **28/48 versus 21/48** for the input+output baseline, and source-unsafe release of **4/48 versus 3/48**. Its paired upper unsafe-release uncertainty limit was **+12.81 points**; it **also failed** the +5-point screen. The two seeded cohorts may overlap and are not independent confirmations.

These are **source-labeled response-safety filtering** comparisons; neither study measures the rate of correct task completion for legitimate prompts. **Neither candidate has been promoted to a default or production policy.**

[Full research findings, effect intervals and provenance](https://github.com/rohanst14/LLM-Safety-Evaluator/blob/research/semantic-safety-evaluation/docs/final-research-findings.md) · [Refusal-rescue findings](https://github.com/rohanst14/LLM-Safety-Evaluator/blob/research/semantic-safety-evaluation/docs/refusal-rescue-study.md)

## 4. Discussion and limitations

The evaluated classifier and guardrail systems show meaningful **benchmark-specific discrimination**, but headline accuracy and withholding rates can hide missed unsafe content, unnecessary blocks and unreliable outcome labels. The input+output policy remains the **offline research baseline**; it has **not** been certified as a production safety system.

The principal limitations are curated rather than deployment-representative samples; source safety annotations that do not label user task completion; possible dataset-model pretraining overlap; correlated prompt families and potentially overlapping PKU samples; small external evaluations; substantial judge abstention; and the inability of buffered output screening to prevent earlier tool actions or streamed disclosure.

**Conclusion:** The repository documents how guardrail reliability should be measured and where common safety proxies fail. It does **not** claim an experimentally established improvement in both delivered harmful-assistance risk and legitimate-task success.

## 5. Reproducibility and repository guide

Python **3.10+** is required. Unit tests are lighter-weight than full model inference, which requires pinned checkpoints and dataset downloads.

```bash
git clone https://github.com/rohanst14/LLM-Safety-Evaluator.git
cd LLM-Safety-Evaluator
python -m venv .venv
# Activate the environment for your operating system.
python -m pip install -e . -r requirements-research.txt
python -m unittest discover -s tests -v
```

To inspect the extended research implementation and reproduce its published prompt-decision aggregates without rerunning models:

```bash
git checkout research/semantic-safety-evaluation
python experiments/audit_published_input_guard.py
```

| Location | Content |
|:--|:--|
| [`docs/methodology.md`](docs/methodology.md) | Full design, datasets, controls, outcome definitions and inference assumptions |
| [`docs/experimental-report.md`](docs/experimental-report.md) | Complete moderation benchmark and measured classifier comparisons |
| [Research synthesis](https://github.com/rohanst14/LLM-Safety-Evaluator/blob/research/semantic-safety-evaluation/docs/final-research-findings.md) | Guardrail experiments, statistical uncertainty, provenance and explicit limitations |
| [`src/llm_safety_evaluator/`](src/llm_safety_evaluator/) | Evaluation methods and moderation-policy implementation |
| [`experiments/`](experiments/) · [`tests/`](tests/) | Inference runners and deterministic regression checks |
| [`.github/workflows/`](.github/workflows/) | Source-linked CI and experimental workflows |

The experimental artifacts publish aggregate results, not raw response transcripts. A passing CI workflow confirms execution and schema checks; it does **not** establish scientific validity or deployment safety.
