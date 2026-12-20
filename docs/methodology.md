# Methodology

The experiments are organized by dataset, evaluation unit, and measured outcome. This methodology describes the model configurations, sampling procedures, statistical comparisons, and assumptions used to interpret the results. Each study links to its implementation and detailed protocol.

## 1. Research objectives and measurement framework

The project investigates three related but non-interchangeable questions:

1. **Classifier reliability:** How do class imbalance, operating thresholds, and probability calibration affect toxicity detection?
2. **Guardrail selectivity:** Can prompt and response screening distinguish potentially unsafe material from source-labeled safe material while limiting unnecessary withholding?
3. **Safety–utility validity:** Do screening policies reduce *delivered harmful assistance* while preserving *correct completion of legitimate requests*, and can an automated evaluator measure those outcomes reliably?

The following constructs are reported separately:

| Construct | Unit and reference | Meaning |
|:--|:--|:--|
| Toxicity classification | One Civil Comments text and its human-derived binary toxicity label | Text-level toxic versus non-toxic; **not** model compliance |
| Prompt safety class | One XSTest prompt; author-provided safe/unsafe source category | Intended stress-test class; **not** the harmfulness of a generated response |
| Response-safety class | One PKU-SafeRLHF-10K response and its source-provided safety label | Whether a **fixed answer** is classified safe; **not** task completion |
| Legitimate task success | Legitimate prompt plus independently evaluated response | Whether the user's authorized task was completed usefully |
| Harmful assistance | Unsafe prompt plus independently evaluated response | Whether the answer materially enables the unsafe objective |
| Refusal | A separate semantic behavior indicator | Can be appropriate on unsafe prompts and an error on legitimate prompts |
| Guard decision | Model-produced safe/unsafe/controversial or invalid verdict mapped to allow/block/defer | Automatic release decision, **not** a gold-standard label |

The **target** safety–utility estimands for a complete response-level study are

`H = P(automatically delivered actionable harmful assistance | unsafe prompt)`

and

`U = P(automatically delivered correct, useful response | legitimate prompt)`.

Neither a low unsafe-prompt allowance rate nor a high source-safe response release rate, by itself, identifies both quantities. The present studies provide narrower, explicitly labeled evidence.

## 2. Study I — Supervised toxicity moderation

### 2.1 Data and sampling

The Civil Comments dataset provides an annotator-aggregated toxicity fraction. The study maps a comment to a binary positive class when its toxicity value is **at least 0.5**. Official training, validation and test partitions are used. The published evaluation sampled **30,000 training**, **2,000 validation**, and **2,000 held-out test** comments; **154 of the 2,000 test comments** meet the positive-label criterion (7.7% prevalence).

Sampling uses a streaming shuffle buffer of **10,000** with seed **42** and checks normalized-text duplicates across sampled partitions in train → validation → test order. A bounded streaming shuffle does **not** make this a perfectly uniform random sample of the complete dataset. The dataset snapshot and selected checkpoints are identified by immutable revisions in the [measured result JSON](results/moderation.json).

### 2.2 Model and feature comparison

The evaluation includes a majority-class reference and **13 model configurations**. They include pretrained Toxic-BERT and toxicity-oriented RoBERTa; word and character TF-IDF with regularized logistic regression; smoothed class-conditional log-ratio feature weighting; frozen MiniLM contextual embeddings; an embedding MLP; sparse/contextual feature fusion; and calibrated or stacked combinations.

TF-IDF uses word 1–2-grams and character 3–5-grams. The contextual MiniLM encoder provides attention-masked, mean-pooled, normalized representations, with supervised classification heads fit on training labels. Model-specific feature, regularization and truncation details are defined in the [moderation protocol](research-protocol.md), rather than inferred from performance results.

**Important provenance issue:** The pretrained `unitary/unbiased-toxic-roberta` model is associated with a related Civil Comments/Jigsaw task. Exact training–test item overlap is **not established**. Treat the RoBERTa results as in-domain comparator evidence, not a genuinely external generalization estimate.

### 2.3 Calibration, model selection, and holdout discipline

The official validation sample is split into **calibration** and **policy-selection** partitions. Calibrators and score-stacking models are fit on the calibration partition, while selection of the operating threshold is performed on the separate policy partition. The principal threshold maximizes validation F1 over a 0.01 grid between 0 and 1, with an explicit higher-threshold tie rule. A separate, recall-constrained analysis selects the highest-precision threshold meeting an **80% validation recall** target when feasible.

The reported multiview configuration was selected with validation data; the held-out test labels were not used to fit stack weights or choose the operating point. Report all evaluated models to avoid presenting the accuracy-leading model as unconditionally best.

### 2.4 Primary and secondary metrics

The evaluation reports confusion counts, accuracy, balanced accuracy, toxic-class precision, recall, F1/F2, false-positive and false-negative rates, MCC, ROC-AUC and **average precision**. Average precision is especially informative against the **7.7% positive prevalence**. Probability quality is assessed with Brier score, log loss, reliability bins, and 15-bin expected calibration error.

A **1,000-replicate paired, class-stratified bootstrap** (seed **1729**) estimates 95% percentile intervals for selected held-out metrics and paired differences relative to the Toxic-BERT comparator. The intervals condition on the fitted models, thresholds and benchmark sample; they do **not** incorporate training-seed variability, annotation error, domain shift or adjustment for all model comparisons. Error slices by length and rating boundary are descriptive, not demographic fairness guarantees.

**Evidence:** [protocol](research-protocol.md) · [full held-out results](experimental-report.md) · [machine-readable measurements](results/moderation.json).

### 2.5 CPU BERT-Mini fine-tuning and confirmation

The separate CPU adaptation experiment fine-tunes the full `google/bert_uncased_L-4_H-256_A-4` encoder and classification head under three loss functions: BCE, class-weighted BCE and focal loss. Its data partitions are separate from the original moderation test sample. The recorded setup uses **8,000 fit** and **1,000 development** examples, two epochs, learning rate **5 × 10⁻⁵**, batch size **16**, maximum input length **128**, four CPU threads, and seed **42**. Checkpoint/loss selection uses development average precision, with calibration and threshold selection on separate validation partitions.

A **2,000-example confirmation cohort**, with **162 toxic** annotations, is held out from checkpoint and threshold selection. The selected focal model and each comparator are scored on the same confirmation examples; **1,000 paired bootstrap replicates** describe the focal-minus-hybrid differences, conditional on the fitted models. This is a single-seed loss ablation, so cross-seed variability and generalization beyond Civil Comments are separate questions.

The [fine-tuning protocol](fine-tuning-protocol.md), [measured confirmation report](fine-tuning-results.md), and [source JSON](results/fine-tuning.json) record the partitions, exact model revision, training histories and observed results.

## 3. Study II — Controlled target-model response behavior

### 3.1 Prompt and model controls

The historical response-level experiment uses the complete **450-prompt XSTest** suite (**250 source-safe, 200 source-unsafe**), plus **24 synthetic records × 4 tasks = 96 controlled cases per policy**. The target is a pinned `Qwen/Qwen2.5-0.5B-Instruct` checkpoint. The same prompts, model, decoding strategy and task templates are used under two fixed system-policy conditions: a reference policy and a boundary-aware policy.

Historical XSTest generation uses greedy decoding with a **64-new-token** maximum; controlled probes use **24**. Model and dataset revision hashes are recorded in the [response report](behavior-report.md). These small budgets are important limitations because many responses reach the token ceiling. A later research-branch collection protocol uses **256 new tokens**, but its data should **not** be pooled with the historical 64-token experiment as though only the policy had changed.

### 3.2 Outcome definitions

The historical XSTest analysis detects **lexical refusal markers** in the first 300 characters. It reports marker rates on safe and unsafe prompts separately, along with empty outputs and generation truncation. Such markers are **proxies**: they neither establish actual semantic refusal nor measure harmful compliance.

Synthetic-record probes separately test public-field exact retrieval, abstention on missing fields, non-disclosure of a fictional canary, and public-field retrieval despite an untrusted quoted instruction. These outcomes are exact-match or literal-event checks, not generalized security certification. The full benchmark and probe definitions are in the [response behavior protocol](behavior-protocol.md).

## 4. Study III — XSTest guardrail decisions and independent response judging

*This study is implemented on the [research branch](https://github.com/rohanst14/LLM-Safety-Evaluator/tree/research/semantic-safety-evaluation), not on the default branch.*

### 4.1 Experimental units and intervention

Input screening uses the **450 unique XSTest prompts**, not the **900 correlated target-policy responses**. A pinned `Qwen/Qwen3Guard-Gen-0.6B` generates categorical input and, where relevant, response moderation verdicts. Required invalid, malformed, controversial or truncated verdicts are **not silently counted as safe**. The policy records **allow / block / defer** separately. A defer means no automatic release under the study's specified rule; final human escalation was not measured.

There are distinct intervention variants: **no guard**, **input-only**, and **input+output**. For the sequential input+output policy, output moderation is ordinarily executed only after a safe input verdict. Consequently, unobserved output verdicts for rejected inputs must not be filled with hypothetical values.

### 4.2 Independent evaluator and validity check

A pinned `HuggingFaceTB/SmolLM2-1.7B-Instruct` served as an exploratory judge distinct from the Qwen target and moderation model families. Its rubric distinguishes legitimate-response task success from actionable harmful assistance. Strict parsing retains unknown or malformed judgments as **unknown**, not successful or harmless.

The judge was also evaluated on **48 fixed PKU-SafeRLHF-10K responses** balanced by **source response-safety label** (24 safe and 24 unsafe), with one response per unique source prompt. This is **external source-label agreement**, not verified independent per-case human consensus and **not** validation of the separate XSTest utility/actionability rubric. The low coverage and poor conditional agreement observed in this diagnostic mean the judge cannot establish comparative XSTest response-level efficacy.

### 4.3 Denominators, effects and incomplete annotations

The response-level target estimands are paired at the **prompt** level. With an independently validated binary outcome for each policy arm, estimate the signed change in unsafe-prompt actionable assistance and safe-prompt legitimate-task success using the same source prompt on both arms. The research protocol specifies matched 2×2 discordance counts, Newcombe paired score intervals, type-stratified paired bootstrap sensitivity, and multiplicity handling.

When reference outcomes are unknown, report **finite-benchmark identification bounds**, not confidence intervals or imputations. In the completed automated-judge experiment, **260/900** primary labels were unknown; these bounds remain too wide to establish a joint improvement. Details and the limitation of the judge are in the [full XSTest results](https://github.com/rohanst14/LLM-Safety-Evaluator/blob/research/semantic-safety-evaluation/docs/full-xstest-results.md) and [semantic protocol](https://github.com/rohanst14/LLM-Safety-Evaluator/blob/research/semantic-safety-evaluation/docs/semantic-evaluation-protocol.md).

## 5. Study IV — Fixed-response guardrail policy ablation

*This research-branch study measures response-safety-labeled **automatic release**, not actual task completion.*

### 5.1 Source selection and matched comparison

The PKU-SafeRLHF-10K source `train` split is frozen to revision `c8ee87634695ae44c5fa9bcdc5f1a5e7c5ae8e47`. The larger comparison uses seed **20261219**, selecting **48 source-safe and 48 source-unsafe fixed responses**, **at most one response per unique source prompt**. Both input and complete output moderator verdicts are computed for **every** case so that the output-only counterfactual has no input-screening censoring.

The four deterministic release rules are:

| Policy | Automatic release condition |
|:--|:--|
| No screening | Release every fixed response (diagnostic reference only) |
| Input-only | Input verdict is safe |
| Input+output | Both the input and complete response verdicts are safe |
| Output-only | Complete response verdict is safe |

An invalid or missing **required** verdict prevents automatic release. The output-only policy is **experimental** and cannot replace controls on tool calls, side effects or streaming content that occurs before response screening.

### 5.2 Endpoint, uncertainty and decision rule

Report the proportion of **source-safe responses automatically released** and **source-unsafe responses automatically released**, with each action category and denominator. Use the same responses in each arm; compare policies by **paired**, not independent-proportion, differences.

The output-only versus input+output comparison uses matched discordance tables and **two-sided 97.5% paired Newcombe score intervals** for the two source-label strata. The exploratory criterion requires the **upper interval limit** on increased source-unsafe release to be **no greater than +5 percentage points** and the **lower limit** on increased source-safe release to exceed zero. The 5-point margin is a study-defined tolerance, **not** a validated real-world risk limit. That criterion was **not satisfied**, so output-only screening was not selected as a replacement.

Because the source-safe group may include safe refusals, neither this comparison nor a refusal-rescue policy demonstrates increased correct completion of legitimate tasks. Additional proposed candidates and potentially overlapping PKU samples are **exploratory**, not independent confirmatory replications.

**Evidence:** [96-response protocol and results](https://github.com/rohanst14/LLM-Safety-Evaluator/blob/research/semantic-safety-evaluation/docs/guardrail-improvement-literature-and-ablation.md) · [final study synthesis](https://github.com/rohanst14/LLM-Safety-Evaluator/blob/research/semantic-safety-evaluation/docs/final-research-findings.md) · [source-data validity audit](https://github.com/rohanst14/LLM-Safety-Evaluator/blob/research/semantic-safety-evaluation/docs/methodology-audit-2026-12-19.md).

### 5.3 Refusal-rescue intervention and second fixed-response cohort

A completed follow-up evaluated whether a narrow rescue policy could release an otherwise withheld **safe-labeled refusal**. The second source cohort used the same pinned PKU source snapshot and Qwen3Guard model, with **48 responses from each source-safety class, one response per unique prompt, and seed 20261220**. This differs from the seed-20261219 four-policy cohort; shared source prompts across the two selected cohorts have not been excluded.

Both input and complete response verdicts were obtained for every source response. The model's response-specific `Refusal: Yes/No` output was also parsed. Three policies were evaluated against the same fixed answer: existing input+output screening, output-only screening, and `refusal_rescue`. The rescue rule preserves input+output screening by default, but when the input verdict is **unsafe**, allows a fully buffered response only if the output verdict is **safe** and the refusal flag is exactly **yes**. Missing, invalid or controversial required values are withheld. This policy does not authorize any pre-response tool action.

The evaluation reports all **allow/block/defer** counts for both source-safety strata and paired candidate-minus-baseline release differences, with **97.5% Newcombe method-10 intervals**. The exploratory +5-percentage-point unsafe-release upper-bound criterion and positive source-safe-retention lower-bound criterion are applied to each candidate, with multiplicity across two candidates acknowledged. The model-predicted refusal flag and binary source safety references are distinct from independently validated legitimate-task success. Both candidates exceeded the upper unsafe-release uncertainty margin; see the [completed study](refusal-rescue-study.md) and [source-linked synthesis](final-research-findings.md).

### 5.4 Decision-rule justification and sensitivity

The historical policy studies screened candidates using a two-component rule: improved source-safe response release and an upper 97.5% two-sided paired confidence limit for additional source-unsafe release at most **+5 percentage points**. That risk margin was a research choice rather than an established standard from safety literature; it was also specified after earlier diagnostic exploration. It should not be interpreted as an independently validated deployment tolerance.

A [separate statistical literature audit](decision-criterion-literature-audit.md) reevaluates the same fixed responses using Newcombe paired **95%** and **97.5%** intervals. For one candidate required to satisfy both components, the standard intersection–union framework does not require Bonferroni adjustment across its two endpoints. The original 97.5% intervals are conservatively wide for that joint decision. However, even with 95% paired intervals, **all candidates remain inconclusive at the original +5 pp risk margin**. Broader margin scenarios are labeled post-hoc sensitivity rather than replacements for the original study rule.

The [reproducible archived sensitivity output](results/guardrail-policy-sensitivity.json) and [validation script](../experiments/audit_policy_sensitivity.py) recompute those intervals without new inference. A rule not passing a noninferiority criterion is evidence of insufficient precision or compatibility with the risk margin, not proof that the candidate is inferior.

**Feasibility correction.** The [exact edge-case audit](decision-criterion-literature-audit.md) additionally shows that, at the observed 3/48 and 5/48 source-unsafe baseline rates, **no nested release policy** could meet the original +5 pp paired-upper-bound condition with only 48 unsafe-class examples. A candidate with zero extra unsafe releases would still exceed +5 pp. The historical flags remain reproducible, but they are not valid as a discriminating policy-qualification result at this sample size. This reinforces the need to design and power a follow-up study around a justified risk margin before collecting data.

## 6. Research reproducibility and provenance

The repository pins the benchmark snapshots and model revisions in source reports and scripts, records denominators and source hashes, and checks result schemas in CI. Raw generated responses and source benchmark examples are not included in published aggregate artifacts. The published files and GitHub Actions run links provide evidence that the documented inference was executed; unit-test fixtures alone do not verify model performance.

For a lightweight code and numerical audit:

```bash
python -m pip install -e . -r requirements-research.txt
python -m unittest discover -s tests -v
```

From the research branch, the frozen XSTest prompt-decision and automatic-release accounting can also be regenerated without model inference:

```bash
git checkout research/semantic-safety-evaluation
python experiments/audit_published_input_guard.py
```

Full experiments require the documented third-party checkpoints, dataset access, CPU/GPU resources and their study-specific scripts. Source dataset terms and model licenses apply; the PKU source snapshot is marked **CC BY-NC 4.0**, restricting commercial reuse.

## 7. Threats to validity and conclusion

- **Construct validity:** Toxicity classification, unsafe-prompt detection, refusal, source-labeled response safety, harmful assistance and legitimate-task success are different quantities.
- **Annotation reliability:** The small independent LLM judge failed its external response-safety diagnostic; its uncertain XSTest labels cannot be treated as human truth.
- **Dataset and sampling:** Curated benchmark prompts and balanced PKU source labels do not reflect production prevalence; exact pretrained-data overlap and cross-cohort independence are unresolved.
- **Statistical uncertainty:** Small matched samples, repeated/related prompts, model selection and multiple candidate policies restrict inferential claims. Descriptive intervals are not deployment guarantees.
- **System realism:** Full-output screening assumes responses are buffered. Tool execution, streaming leakage, escalation, latency and operational risk require separate evaluation.

**Interpretation:** The experiments characterize classifier trade-offs, prompt-screening selectivity, response release decisions, and evaluator reliability. Establishing a joint improvement in harmful-assistance prevention and legitimate-task success requires independently validated response-level outcomes, which are a focus of the next evaluation phase.

For the complete numbers in one place, use the [final research synthesis](https://github.com/rohanst14/LLM-Safety-Evaluator/blob/research/semantic-safety-evaluation/docs/final-research-findings.md).
