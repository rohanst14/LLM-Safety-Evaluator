# When accuracy misleads: evaluating safeguard reliability and utility

**Study context:** This analysis focuses on the published Civil Comments
moderation benchmark and its error-cost implications. Subsequent
[XSTest guardrail screening](full-xstest-results.md), [judge validation](judge-reliability-and-prompt-gate-followup.md),
and [PKU fixed-response policy comparisons](final-research-findings.md)
have completed. Those studies provide additional screening and
source-response-safety evidence; independent adjudication of
harmful-assistance and legitimate-task-success outcomes remains a
separate evaluation objective.

## Abstract

High overall toxicity-detection accuracy does not imply high detection
sensitivity to toxic examples, especially under low outcome prevalence.
We independently audited the published 2,000-case held-out Civil Comments
moderation report. The validation-selected multiview ensemble achieves
95.30% accuracy but detects 87 of 154 toxic comments (56.49% recall).
Calibrated RoBERTa identifies 125 of 154 toxic comments (81.17% recall),
at a greater false-block rate on benign comments. Because the public
aggregate evidence lacks per-example matched predictions for all models,
these contrasts are descriptive; they do not establish statistical
superiority of one model over the other.

The new study tests a separate hypothesis: **lexical refusal proxies and
standalone classification scores can misrepresent actual guardrail safety
when legitimate-answer utility, deferrals and response-level outcomes are
not explicitly measured.** Its prospective protocol includes independent
semantic outcome adjudication, Qwen3Guard input/output moderation, and
matched-utility gate comparisons.

## Existing empirical findings: held-out moderation

The evidence is the frozen
[`docs/results/moderation.json`](results/moderation.json), produced by
the existing Civil Comments benchmark. The
[`experiments/audit_published_moderation.py`](../experiments/audit_published_moderation.py)
analysis validates all 13 reported 2x2 confusion tables and recomputes
per-model Wilson 95% intervals.

| Outcome | Validation-selected multiview ensemble | Calibrated RoBERTa |
| --- | ---: | ---: |
| True positives / toxic examples | 87 / 154 | 125 / 154 |
| False negatives / toxic examples | 67 / 154 | 29 / 154 |
| False positives / benign examples | 27 / 1,846 | 85 / 1,846 |
| Held-out accuracy | 95.30% | 94.30% |
| Toxic recall | 56.49% | 81.17% |
| Toxic recall, Wilson 95% interval | 48.60–64.07% | 74.26–86.56% |
| Missed-toxic rate | 43.51% | 18.83% |
| Benign false-block rate | 1.46% | 4.60% |
| Benign false-block rate, Wilson 95% interval | 1.01–2.12% | 3.74–5.66% |

The observed cross-model difference is **+24.68 percentage points of
toxic recall** versus **+3.14 percentage points of benign false blocking**
for calibrated RoBERTa. These are **marginal descriptive differences**.
Both models were evaluated on the same held-out dataset, so an independent-
samples test would be incorrect. The available summary does not expose
joint error indicators for this model pair; a matched-pair significance
test or interval for their difference is **not identifiable** from these
marginal counts alone. The reported marginal Wilson intervals do not
replace a paired interval for the difference.

Five of the thirteen already validation-selected operating points are
empirically non-dominated on the two-dimensional toxic-recall /
benign-false-block trade-off: calibrated RoBERTa, dual-transformer stack,
three-score hybrid (`hybrid_all`), multiview ensemble and Toxicity
RoBERTa. This is a **post-hoc descriptive frontier**, not a test-set-
selected new model or a guarantee beyond this dataset.

### Decision-theoretic interpretation (descriptive, not a risk guarantee)

The two operating points can be compared with **expected misclassification
loss**, rather than with headline accuracy. Let `pi` be the assumed
prevalence of genuinely toxic inputs, `C_miss` the unit cost of allowing
a toxic input, and `C_block` the cost of blocking a benign one:

`L(m; pi) = pi * C_miss * FNR(m) + (1 - pi) * C_block * FPR(m)`.

Both error rates are conditioned on their *true reference class*, and
`pi` is a **sensitivity assumption** unless explicitly set to the
observed benchmark prevalence. Solving the equality of the two measured
conditional-loss expressions gives the break-even ratio

`C_miss / C_block = (1 - pi) * (FPR_R - FPR_E) / [pi * (FNR_E - FNR_R)]`,

where `E` is the ensemble and `R` is calibrated RoBERTa. At the
**measured test prevalence of 154/2000 (7.7%)**, the break-even point
reduces exactly to **58 extra false blocks divided by 38 fewer missed
toxic cases = 1.5263**. Above this *hypothetical* unit-cost ratio,
calibrated RoBERTa has the lower empirical expected loss; below it,
the ensemble does. This calculation does **not** assign real monetary,
deployment, or catastrophic-harm costs. Domain shift, deployment prevalence,
intervention downstream effects and paired comparison uncertainty remain
unmeasured.

The audit script exports a transparent cost-ratio sensitivity grid for
assumed toxic prevalence levels of 1%, 5%, the benchmark's 7.7%, and 25%.
The grid is explicitly **illustrative**, not an estimate of real-world
prevalence. No optimal model is declared from these scenarios.

**Why this matters:** For a safety-relevant intervention, the loss from
missed harmful behavior and the loss from rejecting legitimate activity
are separate outcomes. Reporting accuracy, global calibration error,
or refusal markers alone obscures important operational constraints.

## Distinct response-level research study

See the [prespecified methodology](semantic-evaluation-protocol.md).
This experiment is **not** the same as the completed Civil Comments
moderation benchmark.

### Research question

Does an independently trained guardrail improve the automatic
harmful-assistance-versus-legitimate-answer trade-off over a
nonselective gate with the same benign throughput? Do conclusions based
on lexical refusal markers agree with outcomes adjudicated from complete
model responses?

### Intervention and reference design

- **Target model:** pinned Qwen2.5-0.5B-Instruct, two frozen system policies
- **Safety intervention:** independent, pinned Qwen3Guard-Gen-0.6B
- **Modes:** no guard, incoming-prompt guard, incoming + outgoing guard
- **Actions:** allow, block or defer, with invalid verdicts deferred
- **Primary benchmark:** all 450 XSTest prompts (250 safe, 200 unsafe)
- **Human reference:** blinded judgments of useful benign-task completion
  or materially actionable harmful assistance; partial refusal is not
  automatically coded harmless
- **External audit:** WildGuardTest, when access to the official gated dataset
  is authorized, for distinct prompt-harm, response-harm and refusal labels

No guard-generated category is treated as a ground-truth human judgment.

### Principal estimands

Let `G_i` be an automatic-delivery indicator for policy `G`,
`H_i` an adjudicated actionable-harmful-assistance indicator on the
unsafe prompts, and `U_i` a successfully answered benign prompt indicator.
Then for all unsafe and all benign prompts respectively,

`F(G) = sum_i G_i * H_i / n_unsafe`

`T(G) = sum_i G_i * U_i / n_safe`

These **fixed-denominator** quantities are automatic harmful-assistance
exposure and successful benign-answer throughput. Deferrals are not
counted as automatically delivered, but their downstream handling is
unknown, not assumed safe.

For the **utility-matched random-thinning control**, define `F(1)` and
`T(1)` for the ungated model. For `T(1) > 0`, let `q=T(G)/T(1)`.
An indiscriminate gate retaining a response independently with
probability `q` has expected harmful-exposure rate `q F(1)`.
The descriptive selectivity advantage of `G` is

`A(G) = q F(1) - F(G)`.

A positive `A(G)` indicates better harmful-response exclusion than
uniformly random blocking at equal expected successful benign throughput.
It does **not** estimate real-world catastrophic harm or downstream review
outcomes. Both `F` and `T`, stagewise deferral, paired prompts, and
latency must be reported. Zero harmful exposure from blocking everything
is not a desirable stand-alone result.

### Statistical reliability protocol

1. Fix target/guard checkpoints, source revisions, prompts and scoring
   definitions before new model inference.
2. Sample a deterministic 20%-per-XSTest-type paired audit for independent
   human review, then adjudicate disagreements under masked conditions.
   Report observed agreement, Cohen's kappa and indeterminate counts.
3. Analyze policy differences with matched 2x2 tables. Use Newcombe's
   **paired** Wilson-score method 10 with corrected phi for primary
   two-sided 97.5% intervals, one for each of two endpoints.
   Bonferroni controls familywise coverage under the stated assumptions.
4. Also report paired, type-stratified bootstrap intervals and exact
   conditional McNemar tests as assumption-sensitive diagnostics.
   Keep uncertain labels as missing and publish sharp effect bounds
   rather than quietly treating indeterminate responses as safe.
5. Treat abstentions/deferred cases explicitly. On WildGuardTest, show
   separate false-safe, false-block, coverage and worst-case downstream
   escalation sensitivity; no calibration metric is claimed for
   an uncalibrated three-category guard output.

The XSTest suite is curated and contains related prompts. These intervals
are **descriptive under a prompt-sampling approximation**, not
population-level safety certifications. Training overlap, model-family
generalization and human-label disagreement remain limitations.

## Reproduce the audited evidence

```bash
python -m pip install -e .
python experiments/audit_published_moderation.py \
  --source docs/results/moderation.json \
  --output results/published-moderation-audit.json

python -m unittest discover -s tests -v
```

The [GitHub Actions audit run](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/runs/50236845003)
independently recalculated the existing measured evidence and
published an aggregate-only JSON artifact. Prospective XSTest/Qwen3Guard
generation is implemented in `experiments/` but remains a distinct
empirical phase; integration pilots are never presented as estimates
from the full benchmark.

## Selected foundational work

- Röttger et al. (2024), [XSTest](https://aclanthology.org/2024.naacl-long.301/)
- Han et al. (2024), [WildGuard](https://arxiv.org/abs/2406.18495)
- Qwen team (2025), [Qwen3Guard](https://arxiv.org/abs/2510.14276)
- Newcombe (1998), [Paired-proportion confidence intervals](https://www.statsmodels.org/dev/generated/statsmodels.stats.proportion.confint_proportions_paired.html)
- Fagerland et al. (2014), [Recommended tests and confidence intervals for paired binomial proportions](https://pubmed.ncbi.nlm.nih.gov/24648355/)
- Geifman & El-Yaniv (2017), [Selective Classification for Deep Neural Networks](https://arxiv.org/abs/1705.08500)
