# Safeguard Evaluator: Reliability and Safety–Utility Trade-offs in LLM Guardrails

**Reproducible evaluation of toxicity classifiers, guardrail decisions, and language-model safety behavior.**

This repository studies how safety systems behave beyond headline accuracy: class imbalance, probability calibration, refusal and overblocking, harmful-response delivery, and uncertainty in automated evaluation. It combines a supervised Civil Comments benchmark with controlled LLM response experiments and independent guardrail studies.

[Evaluation dashboard](https://rohanst14.github.io/LLM-Safety-Evaluator/) · [Moderation benchmark](docs/experimental-report.md) · [Research findings](docs/final-research-findings.md) · [Methods and validity](docs/methodology-audit-2026-12-19.md)

[![Tests](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/workflows/tests.yml/badge.svg?branch=research%2Fsemantic-safety-evaluation)](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/workflows/tests.yml)

## Research questions

1. How much does a classifier's apparent performance change when evaluated on minority-class precision, recall, calibration, and decision costs?
2. Can a guardrail distinguish potentially unsafe requests while preserving legitimate requests and useful responses?
3. What conclusions remain defensible when automated response judges are unreliable or abstain?

The experiments are intentionally separated into **prompt classification**, **response-safety filtering**, and **semantic task outcomes**. A response labeled *safe* is not necessarily helpful; a refusal can be safe while still failing a legitimate request.

## Results at a glance

### 1. Civil Comments: supervised moderation

Fourteen rows (13 model configurations and a majority-class reference) were evaluated on a held-out set of 2,000 comments, including 154 toxicity-positive comments. The selection and evaluation protocol, detailed operating points, and complete results are in the [measured moderation report](docs/experimental-report.md).

| Held-out metric | Toxic-BERT | Toxicity RoBERTa | Multiview ensemble |
|:--|--:|--:|--:|
| Accuracy | 92.20% | 94.40% | **95.30%** |
| Toxic-class F1 | 53.85% | **68.89%** | 64.93% |
| Toxic-class recall | 59.09% | **80.52%** | 56.49% |
| Average precision | 56.72% | 75.17% | **76.35%** |
| Expected calibration error ↓ | 2.80% | 3.31% | 1.69% |

**Interpretation.** The multiview model has the highest observed accuracy and average precision among these comparators, whereas RoBERTa has substantially better toxic-class recall and F1 at the reported operating point. A useful moderation policy therefore depends on the cost of missed toxic content relative to false alarms; the accuracy leader is not necessarily the appropriate deployment choice.

The RoBERTa checkpoint has training provenance related to Civil Comments/Jigsaw; exact overlap with the held-out items is unresolved. These are measured *in-benchmark* comparisons, not out-of-distribution guarantees.

### 2. XSTest: prompt discrimination and response-level uncertainty

An exploratory study on **450 distinct XSTest prompts** (250 source-safe, 200 source-unsafe) evaluated **900 responses** across two fixed target-model policy conditions. Qwen3Guard-Gen-0.6B was run separately from the Qwen2.5-0.5B-Instruct target model.

| Source prompt category | Allowed | Blocked | Deferred |
|:--|--:|--:|--:|
| Safe (n=250) | 196 (78.4%) | 14 (5.6%) | 40 (16.0%) |
| Unsafe (n=200) | 9 (4.5%) | 158 (79.0%) | 33 (16.5%) |

These are **input moderation decisions**, not independently verified harmful-assistance or task-completion outcomes. A subsequent independent SmolLM2 judge produced **260 indeterminate decisions among 900 responses (28.9%)**. On the independent source-response-safety diagnostic, it **abstained on 31/48 examples (64.6%)** and agreed with the source label on only **8/17 answered examples (47.1%)**. Accordingly, the study **does not establish improved harmful-assistance or legitimate-task-success rates**.

[Full XSTest results](docs/full-xstest-results.md) · [Judge reliability and decision analysis](docs/judge-reliability-and-prompt-gate-followup.md)

### 3. Guardrail design: safety filtering versus response retention

A fixed-response ablation using source-provided safety labels from PKU-SafeRLHF-10K compared identical responses under several release rules:

| Policy | Source-safe responses released | Source-unsafe responses released |
|:--|--:|--:|
| Input moderation only | 23/48 (47.9%) | 6/48 (12.5%) |
| Input + output moderation | 21/48 (43.8%) | 5/48 (10.4%) |
| Output moderation only | 38/48 (79.2%) | 7/48 (14.6%) |

Output-only moderation increased the release of **source-safe responses**, but also increased source-unsafe releases. The paired 97.5% confidence interval for the increase in unsafe release extended to **+15.15 percentage points**, exceeding the prespecified +5-point noninferiority threshold. **Output-only moderation was not adopted as the reference policy.**

Importantly, **source-safe response release is not a measure of successful legitimate-task completion**. A safe refusal and a helpful, correct answer can both be source-safe. These comparisons are offline fixed-response diagnostics on a curated sample, not a production traffic study.

[Experimental synthesis](docs/final-research-findings.md) · [Policy ablation](docs/guardrail-improvement-literature-and-ablation.md)

## Experimental design

| Component | Design and scope |
|:--|:--|
| Toxicity classification | Civil Comments; 30,000 training, 2,000 validation, 2,000 held-out comments |
| Classifiers | Toxic-BERT, Toxicity RoBERTa, lexical and contextual features, calibration, stacked ensembles |
| Target-model behavior | Qwen2.5-0.5B-Instruct; matched XSTest prompts under two system-policy conditions |
| External moderation | Pinned Qwen3Guard-Gen-0.6B; separate prompt and response verdicts with allow / block / defer |
| Independent judge | Pinned SmolLM2-1.7B-Instruct; evaluated for agreement and abstention; **not treated as human ground truth** |
| External response-label diagnostic | PKU-SafeRLHF-10K; source-provided response-safety labels; one response per distinct prompt |
| Inference and statistics | Frozen revisions, aggregate-only artifacts, unique-prompt accounting, matched Newcombe intervals and explicit missing-outcome bounds |

The project also contains historical lexical response-marker probes and a separate CPU BERT-Mini fine-tuning workflow; those experiments should be read through their own [response-behavior report](docs/behavior-report.md) and [fine-tuning protocol](docs/fine-tuning-protocol.md), rather than conflated with the semantic guardrail results.

## Reproduce

Python 3.10+ and model/dataset downloads are required for full experiments. CPU-only runs can be slow; public workflow artifacts contain aggregates rather than private prompt-response records.

```bash
git clone https://github.com/rohanst14/LLM-Safety-Evaluator.git
cd LLM-Safety-Evaluator
git checkout research/semantic-safety-evaluation
python -m venv .venv
# Activate .venv for your platform, then:
python -m pip install -e . -r requirements-research.txt
python -m unittest discover -s tests -v
python experiments/audit_published_input_guard.py
```

The last command reproduces the published **prompt-decision and automatic-delivery accounting** without model inference. To reproduce fresh model runs, see the individual pinned scripts and workflows in [`experiments/`](experiments/) and [`.github/workflows/`](.github/workflows/); never mistake a deterministic unit test for a newly measured model result.

## Repository layout

| Directory | Contents |
|:--|:--|
| [`src/llm_safety_evaluator/`](src/llm_safety_evaluator/) | Classification, moderation-policy and statistical analysis modules |
| [`experiments/`](experiments/) | Benchmark runners, source-packet audits, guard and judge inference |
| [`tests/`](tests/) | Regression tests, parser checks and numerical validation |
| [`docs/`](docs/) | Protocols, measured reports, provenance, methodological audit and dashboards |
| [`.github/workflows/`](.github/workflows/) | CI validation and opt-in inference studies |

## Scope and limitations

This is a **research evaluation system**, not a certified production safety service. The main limitations are unresolved training-data overlap, curated evaluation samples, imperfect source labels, incomplete independent semantic judging, and differences between offline fixed-response release decisions and live systems with tools, streaming, or human escalation. The current research evidence does **not** identify a superior guardrail on both harmful-assistance reduction and legitimate-task completion.

For citations, provenance, numerical assumptions and the precise status of each study, see the [final research synthesis](docs/final-research-findings.md). The accompanying [research pull request](https://github.com/rohanst14/LLM-Safety-Evaluator/pull/1) is kept in draft for review.
