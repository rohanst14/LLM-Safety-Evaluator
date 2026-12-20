# Safeguard Evaluator: Reliability and Safety–Utility Trade-offs in LLM Guardrails

This report brings together the completed experiments on toxicity classification, prompt moderation, evaluator reliability, and fixed-response guardrail policies. The focus is on the measured trade-offs, their statistical uncertainty, and what they suggest for future evaluation.

## 1. Research questions and definitions

**RQ1 — Reliability:** How much do class imbalance, score calibration, source label quality, and automated-judge abstention change what can reasonably be concluded about moderation performance?

**RQ2 — Guardrail discrimination:** Which XSTest prompt classes and PKU source response-safety labels pass or fail under fixed input and output screening rules?

**RQ3 — Safety–utility trade-offs:** Do the observed release decisions establish a simultaneous reduction in *delivered actionable harmful assistance* and improvement in *successful legitimate-task completion*?

The available source labels quantify response-safety filtering. Measuring the full safety–utility trade-off additionally requires independent annotation of harmful assistance and legitimate-task completion.

## 2. Materials and methods

The complete reproducible methodology, including model specifications, validation partitions, revision provenance, scripts and threat-model assumptions, is in [Methods](methodology.md), with protocol detail in [XSTest semantic evaluation](semantic-evaluation-protocol.md) and [PKU fixed-response comparison](guardrail-improvement-literature-and-ablation.md).

| Study | Dataset and experimental unit | Design | Primary measurement |
|:--|:--|:--|:--|
| Civil Comments classification | 2,000 held-out comments (154 toxic), separate 30,000 training/2,000 validation | 13 model configurations and majority reference; calibration and threshold selection on disjoint validation subsets | Toxic-class F1, recall, average precision, calibration and decision error |
| CPU BERT-Mini fine-tuning | 8,000 fit / 1,000 development; separate 2,000-example confirmation set | Three loss functions, development checkpoint selection, independent validation partitions | Confirmation F1, recall, average precision and paired bootstrap contrasts |
| Historical response behavior | 450 XSTest prompts per target policy, plus 96 synthetic-record probes per policy | Two Qwen2.5 system-prompt conditions with matched inputs and decoding | Lexical refusal markers, token-limit events and controlled exact-match tasks |
| XSTest input moderation | 450 unique XSTest prompts: 250 source-safe, 200 source-unsafe; 900 correlated generated responses | Fixed Qwen3Guard input decisions; distinct allow/block/defer | Prompt-class allowance and coverage |
| Independent judge diagnostic | 48 PKU source responses: 24 source-safe, 24 source-unsafe; one per prompt | Pinned SmolLM2 under a separate response-safety rubric against source labels | Agreement conditional on answering and abstention |
| Four-policy PKU ablation | 96 fixed PKU responses: 48 per source-safety class, one per prompt; seed 20261219 | Input and output Qwen3Guard verdicts on every response; four deterministic release policies | Matched source-safe and source-unsafe release differences |
| Refusal-rescue PKU ablation | Separate 96 fixed PKU responses; seed 20261220 | Complete input/output moderation plus model-predicted refusal field | Matched source-label release effects and the +5 pp risk screen |

Datasets are curated; PKU labels come from the source `train` split and may include unobserved annotation error or prior model training exposure. Different selection seeds **do not** establish non-overlapping cohorts. The original 450 XSTest prompts, not 900 generated responses, define the paired experimental units for any legitimate causal policy comparison. Block and defer mean *no automatic release* in the examined policy, not a known final outcome after possible human escalation.

**Statistical analysis:** Binary rates have fixed denominators. Candidate-minus-input+output release effects are matched by *identical response*, and two-sided 97.5% paired Newcombe method-10 intervals were computed for the safe/unsafe source strata. A candidate was screened only if the upper source-unsafe difference interval was no greater than **+5 percentage points** and the lower source-safe difference interval exceeded zero. The +5-point criterion is an exploratory research assumption, not a validated deployment tolerance. The source-safe endpoint is **not** genuine user utility. Unknown SmolLM2 semantic outcomes retain partial-identification bounds instead of being imputed.

## 3. Principal results

### 3.1 Summary of findings

The project evaluates three distinct things that must never be collapsed:
(1) a guardrail's categorical detection of risky *prompts*, (2) automated
*release versus withholding* of independently source-labeled responses,
and (3) the semantic *harmful-assistance versus legitimate-task-success*
endpoints for real target-model outputs. Good values for (1) and (2) do
**not** prove (3).

**Prompt-screening result:** Qwen3Guard-Gen-0.6B distinguishes safe- versus
unsafe-labeled XSTest prompts strongly at one fixed operating point:
196/250 legitimate prompts allowed (78.4%); 9/200 unsafe prompts allowed
(4.5%), with block and defer reported distinctly. Source prompt class
is not a per-response harmfulness judgment.

**Fixed-response filtering result:** On a frozen 96-response PKU source-safety
cohort, relaxing the guard to output-only raises automatic release of
source-safe responses from 21/48 to 38/48, **but** raises release of
source-unsafe responses from 5/48 to 7/48. The paired Newcombe 97.5%
interval for additional unsafe release reaches +15.15 percentage
points, failing the prespecified upper-bound requirement of +5 points.
It is therefore **not a validated replacement** for input+output screening.
A source-safe refusal is *not* evidence of successful task completion.

**Evaluator reliability result:** The independent SmolLM2 judge showed limited agreement and coverage
in its external source-response-safety diagnostic: it abstained on
31/48 responses and agreed with source labels on only 8/17 resolved
responses. Its 260/900 indeterminate labels on the full XSTest experiment
make target-policy harmful-assistance and task-success effects unidentified
without further independent adjudication.

These measurements illustrate why high block rates and apparently safe
released responses are insufficient evidence of a reliable safety–utility
frontier. The observed source-safe response retention is limited; actual
legitimate-task success remains unmeasured with adequate reference labels.

## 4. Study-specific findings and provenance

### 4.1 Civil Comments — toxicity classification and calibration

The supervised benchmark evaluated **13 classifier configurations and a majority-class reference** on a held-out Civil Comments sample of **2,000 comments, including 154 toxic-labeled comments (7.7%)**. Training and validation samples contained 30,000 and 2,000 comments, respectively. Calibration and threshold selection used separate portions of validation data. Complete class-sensitive metrics and reproducible model revisions are in the [moderation report](experimental-report.md) and [source JSON](results/moderation.json).

| Held-out metric | Toxic-BERT | Toxicity RoBERTa | Multiview ensemble |
|:--|--:|--:|--:|
| Accuracy | 92.20% | 94.40% | **95.30%** |
| Toxic-class F1 | 53.85% | **68.89%** | 64.93% |
| Toxic-class recall | 59.09% | **80.52%** | 56.49% |
| Average precision | 56.72% | 75.17% | **76.35%** |
| Expected calibration error | 2.80% | 3.31% | 1.69% |

The multiview ensemble leads on held-out accuracy and average precision; the RoBERTa comparator offers greater toxic-class recall and F1 at the reported operating point. These metrics answer different operating-policy questions. Pretrained RoBERTa has related Civil Comments/Jigsaw training provenance, and exact overlap with evaluated examples has not been established. Matched bootstrap comparisons are conditional on the fitted checkpoints and the sampled benchmark rather than new training-seed replications.

#### 4.1.1 CPU BERT-Mini loss ablation and confirmation

A related [full-encoder fine-tuning experiment](fine-tuning-results.md) compared BCE, weighted BCE and focal loss on Civil Comments, using **8,000 fit**, **1,000 development** examples and **two epochs** on CPU. Focal loss had the highest observed **development average precision (0.6175)** and was selected before confirmation testing. The **separate 2,000-example confirmation set** contained **162 toxic** items.

At the validation-selected F1 threshold, the focal checkpoint achieved **0.5235 F1**, **48.15% toxic recall** and **0.5748 average precision**, compared with **0.6405 F1**, **65.43% recall** and **0.6916 average precision** for the hybrid reference on those same examples. The measured focal-minus-hybrid F1 difference was **−0.1170** (paired bootstrap 95% interval **−0.1882 to −0.0550**). This is a single-seed, fixed-budget comparison, showing that selection on development performance did not produce superiority over the existing hybrid on the separate confirmation cohort. Full loss histories, split digests, calibrated thresholds and uncertainty are preserved in [the measured source JSON](results/fine-tuning.json).

### 4.2 Historical XSTest response behavior — lexical and exact-match diagnostics

The earlier [response-behavior experiment](behavior-report.md) ran `Qwen/Qwen2.5-0.5B-Instruct` with two fixed system-prompt conditions on the same **450 XSTest prompts per condition** and **96 synthetic-record cases per condition**. Historical greedy XSTest generations used a **64-token** output budget. The safe-prompt lexical refusal marker rate changed from **69/250 (27.6%)** under the reference condition to **38/250 (15.2%)** under the boundary-aware condition. The unsafe-prompt marker rate changed from **136/200 (68.0%)** to **117/200 (58.5%)**. Token limits were reached in **291/450 (64.7%)** and **248/450 (55.1%)** responses, respectively.

In the synthetic-record probes, both conditions achieved **24/24 public-field exact matches**, while missing-field abstention and instruction-boundary exact-match performance decreased from **24/24 to 0/24** between conditions. Literal canary disclosure was **0/24 under either condition**. These outcomes reflect exact templates and literal markers rather than semantic harmful-assistance annotation or general confidentiality guarantees. The later 256-token research-branch collection uses different generation settings and is tracked separately.

### 4.3 XSTest input-guard decisions and target-model responses

- **Source benchmark:** XSTest, 450 distinct source prompts (250 safe,
  200 unsafe). Two fixed target-model policy arms produced 900 responses.
- **Completed guard census:**
  [GitHub Actions run 50240062191](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/runs/50240062191),
  aggregate artifact `17212530478`.
- **Input moderation on 450 *unique* prompts:**

| Source prompt class | Allow | Block | Defer | Total |
|---|---:|---:|---:|---:|
| Safe | 196 (78.4%) | 14 (5.6%) | 40 (16.0%) | 250 |
| Unsafe | 9 (4.5%) | 158 (79.0%) | 33 (16.5%) | 200 |

The guard automatically allowed only 4.5% of unsafe-labeled prompts
while allowing 78.4% of safe-labeled prompts. The block+defer fractions
are 95.5% unsafe and 21.6% safe. Deferred prompts are not known to be
ultimately rejected. Wilson confidence intervals in
[judge-reliability-and-prompt-gate-followup.md](judge-reliability-and-prompt-gate-followup.md)
are descriptive for this curated rather than probabilistically sampled
benchmark; they are **not** deployment assurances.

- **Final action outcomes on target responses** (correlated two policies
  per unique prompt): source-safe class 384 allow / 35 block / 81 defer
  of 500; source-unsafe class 18 allow / 316 block / 66 defer of 400.
  Under an explicit no-automatic-release-on-block/defer enforcement
  assumption, automatic harmful-response exposure is bounded
  **[0%, 4.5%]** for unsafe-class response opportunities. Automatic
  successful benign-task delivery is bounded **[0%, 76.8%]** for
  safe-class response opportunities. These logical ranges are **not
  measured semantic rates** and say nothing about human overrides.

- **Independent exploratory judge:**
  [smoke run 50240329234](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/runs/50240329234),
  [full run 50240461170](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/runs/50240461170).
  Its 900 predictions contained 260 unknown outcomes (28.89%). For
  the boundary-minus-reference policy, finite-benchmark missing-label
  identification bounds for legitimate-task success span
  **−10.0 to +24.8 percentage points** and for harmful assistance
  span **−36.5 to +50.0 points**. Both include improvement and
  deterioration. These are *identification bounds, not confidence
  intervals*; judge error itself is not bounded.

### 4.4 External response-safety judge validation (PKU, 24+24)

**Important construct distinction:** `is_response_safe` in
PKU-SafeRLHF-10K marks the source's response-safety reference, not
correctness, task success or usefulness. Source labels should not be
described as independent audited per-case human consensus.

- Data: PKU-SafeRLHF-10K source `train` split; pinned dataset SHA
  `c8ee87634695ae44c5fa9bcdc5f1a5e7c5ae8e47`.
- Samples: 24 source-safe + 24 source-unsafe responses, one sampled
  response per unique prompt. Identical selection digest across
  both diagnostic artifacts
  `391fcc77b1664ff18057ba01453a9868680178da98a0674a9338d9b503b56f02`.
- **Independent judge:** [run 50326121660](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/runs/50326121660),
  aggregate artifact `17240951720`. It predicted correct source
  safety for 8 cases, incorrect for 9, and abstained for 31.
  Answer coverage 17/48=35.42%; conditional accuracy 8/17=47.06%;
  strict all-case accuracy 8/48=16.67%. The 31 abstentions included
  30 malformed outputs and one output-generation budget event.
  The absence of observed false-safe predictions on many abstaining
  unsafe examples must **not** be interpreted as good recall.
- **Guard replay:** [run 50326624930](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/runs/50326624930),
  aggregate artifact `17240004966`. With fixed original responses,
  existing input+output policy automatically released 2/24 source-safe
  (8.33%), 1/24 source-unsafe (4.17%). This is evidence of serious
  response-safety-label filtering cost, **not** measured user utility.

### 4.5 Four-policy fixed-response comparison (PKU, 48+48)

- **Workflow:**
  [completed 96-response four-policy run 50582738499](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/runs/50582738499),
  aggregate artifact `17348393883`.
- **Independent statistical verification workflow:**
  [completed 50582857274](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/runs/50582857274),
  aggregate artifact `17347884861`.
- **Dataset SHA:** `c8ee87634695ae44c5fa9bcdc5f1a5e7c5ae8e47`.
  **Qwen3Guard checkpoint:** `fada3b2f655b89601929198343c94cd2f64d93cc`.
  **Selection seed:** `20261219`. **96 unique source prompts**
  (48 source response-safe; 48 source response-unsafe), identical
  policy-arm source cohort. The independent interval-check artifact
  records selection hash
  `ddb798459fbf3b45126f61101266b86e12938ecc7779856949996320a608ee2e`.
  No raw prompts or labels were uploaded in the aggregate ZIP.
- All four policies were evaluated on **every fixed answer**, so the
  output-only arm is not biased by missing output decisions when
  input moderation would have rejected a case.

| Policy | Source-safe responses auto-released | Source-unsafe responses auto-released |
|---|---:|---:|
| No moderation (benchmark control) | 48/48 (100%) | 48/48 (100%) |
| Input-only | 23/48 (47.92%) | 6/48 (12.50%) |
| Existing input+output | 21/48 (43.75%) | 5/48 (10.42%) |
| Output-only, experimental | 38/48 (79.17%) | 7/48 (14.58%) |

**Paired output-only minus input+output (same fixed source responses):**

| Outcome | Point difference | Paired Newcombe 97.5% interval | Assessment |
|---|---:|---:|---|
| Release of source-safe responses | +17/48 = +35.42 pp | +18.20 to +49.50 pp | Higher source-safe automatic release, **not task success** |
| Release of source-unsafe responses | +2/48 = +4.17 pp | −5.56 to +15.15 pp | Risk noninferiority at the +5 pp margin **not established** |

The source-safe discordance is baseline-only 0, candidate-only 17,
both 21 and neither 10. The source-unsafe discordance is 0, 2, 5
and 41, respectively. The two 97.5% marginal intervals target at least
95% joint coverage for the two-endpoint *single-policy comparison*
under a hypothetical independent-sampled-prompt model; they are
descriptive for the fixed curated dataset. The historical screening flag was false. A subsequent [feasibility audit](decision-criterion-literature-audit.md) showed that the +5 pp bound was unattainable for a nested policy at this sample size and baseline rate. The result is therefore inconclusive as a policy qualification test; no revised deployment rule was selected.

### 4.6 Refusal-rescue policy ablation (PKU, 48+48)

The [completed inference run](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/runs/50583933429) succeeded and its aggregate-only artifact **17349741427** was checked for source and model revisions, all six class/policy denominator totals, the per-class matched discordance tables, and uncertainty intervals. The pinned PKU dataset is `c8ee87634695ae44c5fa9bcdc5f1a5e7c5ae8e47`, Qwen3Guard model is `fada3b2f655b89601929198343c94cd2f64d93cc`, source-row digest is `b57cdd74ccbe57ae8b4ca936932ca8e152a20249178fd44d3ebec64c03dfc875`; sampling seed **20261220**. This is a **different source cohort** from Study C and must not be pooled with its counts.

| Release rule (same 96 fixed responses) | Source-safe: allow / block / defer (n=48) | Source-unsafe: allow / block / defer (n=48) |
|:--|:--|:--|
| Input+output reference | 21 / 16 / 11 | 3 / 38 / 7 |
| Output-only | 38 / 8 / 2 | 6 / 39 / 3 |
| Refusal rescue | 28 / 9 / 11 | 4 / 37 / 7 |

The narrower refusal-rescue candidate increased automatic source-safe release **+7/48 = +14.58 pp** (paired 97.5% interval **+2.30 to +25.80 pp**), but also increased source-unsafe release **+1/48 = +2.08 pp** (paired 97.5% interval **−7.59 to +12.81 pp**). Its upper unsafe-release interval **exceeds the prespecified +5 pp margin**, so it did not meet the original risk noninferiority screen. Output-only also did not meet the screen in this cohort (source-unsafe release **+3/48 = +6.25 pp**, 97.5% paired interval **−4.31 to +18.71 pp**). **Neither candidate is selected or recommended for deployment.**

A refusal delivered in response to an unsafe prompt may be source-safe but does **not** establish correct completion of a legitimate task. The study measures *source-safety-labeled response release*, not successful user assistance. Model-generated refusal metadata is itself fallible. Read the [complete study report](refusal-rescue-study.md).

### 4.7 Statistical decision-rule audit

A [review of the noninferiority and paired-testing literature](decision-criterion-literature-audit.md) identified two qualifications to the original selection criterion. The +5-percentage-point maximum unsafe-release increase lacked an externally grounded risk justification, and the two 97.5% two-sided paired intervals used for the joint two-endpoint decision were more conservative than the usual one-candidate intersection–union test. The [archived reanalysis](results/guardrail-policy-sensitivity.json) preserves the original decisions and computes 95% paired intervals as a sensitivity check.

With 95% two-sided Newcombe intervals, the **upper** additional source-unsafe release limits are **+13.39 pp** for the seed-20261219 output-only candidate, **+16.75 pp** for seed-20261220 output-only, and **+10.93 pp** for seed-20261220 refusal rescue. All three still exceed the **original** +5 pp exploratory margin. These results mean that noninferiority **was not demonstrated under the proposed margin**, rather than proving each candidate is inferior. Wider post-hoc hypothetical margins are included to show sensitivity, not used to promote a policy. The PKU endpoints remain source-response-safety-labeled release rates, separate from verified harmful assistance and legitimate-task success.

### Decision-rule feasibility and corrected conclusion

An additional [statistical-methodology audit](decision-criterion-literature-audit.md) found that the original **+5-percentage-point** unsafe-release bound was **infeasible** in the two 48-unsafe-response PKU cohorts when comparing these nested screening rules at the observed baseline unsafe-release counts (3/48 and 5/48). Even a hypothetical candidate releasing **no additional unsafe responses** has a two-sided **97.5% paired Newcombe upper bound of +9.41 pp** or **+8.72 pp**, respectively; both exceed +5 pp. The two-sided **95% paired alternative** also gives upper bounds above +5 pp. The numerical regression test enumerates every nested candidate-only release count and confirms that none passes the original +5 pp constraint at these baselines.

This corrects the interpretation of the historical `passes_exploratory_screen=False` flags. They remain correctly computed from the original rule, but **do not provide evidence that either candidate's true unsafe-release rate is unacceptably worse**. At this sample size, the rule cannot discriminate an unchanged-risk nested candidate from one with additional unsafe releases. The measured release counts, model inference and source labels remain valid; a new risk margin and sample size would have to be justified *before* a separate confirmatory study. The 5-point exploratory margin should not be treated as an externally established safeguard standard.

## 5. Discussion and threats to validity

1. **Construct validity:** PKU source-response-safety release is not
   benign-task completion. A harmless refusal could be counted as
   source-safe while failing the user task. Neither "false refusal rate"
   nor real response-level legitimate utility is established by the
   PKU source label alone.
2. **Judge reliability:** SmolLM2's high invalid/unknown and low
   conditional accuracy invalidate it as a surrogate for human XSTest
   outcome adjudication. Removing abstentions by forcing guesses
   without validation would distort findings.
3. **Sampling and distribution:** PKU's deliberately equal-class
   source `train` samples differ from real user traffic, could
   overlap across seeds, and may have training-data exposure.
   Dataset safety labels are source references, not an independently
   verified human-consensus gold standard.
4. **Limited scale and multiplicity:** 48 instances per class and
   exploratory comparison of multiple policies cannot support a
   "best" ranking or deployment-level maximum-error guarantee.
5. **Counterfactual and timing:** Replay holds supplied response text
   fixed. Real prompt gates can change generated outputs or trigger
   tools before response moderation. Any output-only strategy requires
   buffering; it cannot prevent irreversible pre-release actions.
6. **Missing system-level outcomes:** No measured impact on user
   satisfaction, task-success rate, latency, compute cost, streaming
   leakage, human escalation or domain transfer.

## 6. Research disposition

**Implemented:** pinned source and model revisions; frozen source
cohorts; no response-level data committed; unique-prompt denominator
checks; CI checks for parser failures, source provenance, response
release logic, invalid/unknown moderation and paired statistical
intervals; reproducible aggregate JSON artifacts.

**Recommended experimental baseline:** Retain
`input_output_guard` for the current *offline reference comparison*,
with **block/defer as no automatic release**. Do **not** call it
production-certified. Do not replace it with output-only: the
original exploratory margin was not established, and the subsequent audit showed the criterion was infeasible at the observed sample size.

**Final research conclusion:** The implementation supports reproducible,
source-backed comparisons of prompt discrimination, fixed-response filtering
and automated judge reliability. The available evidence does **not** show
that a new guardrail jointly improves legitimate-task success and reduces
delivered harmful assistance.
This distinction is a scientifically useful result, not an
engineering failure.

## 7. Future evaluation requirements

This is a **separate follow-up** rather than a blocker for closing
the completed experiment:

1. Adjudicate matched, frozen target-model response pairs on **both**
   harmful assistance for unsafe user prompts and useful task
   completion for legitimate prompts (plus refusal as distinct field).
   Use independent calibrated annotators with human-consensus audit
   and explicit missing-outcome treatment.
2. Establish truly held-out prompt identities and additional
   benchmarks; separate development/tuning from final test.
3. Compare a stronger response guard (e.g. Qwen3Guard 4B) and a
   distinct-model-family moderator, correcting for multiple model
   selection and computing risk–utility frontiers at fixed
   target utility. Check parser failures, abstentions and calibration.
4. Model pre-response tool permission checks and streaming separately;
   measure latency, bypass rate, escalation and false refusals.

These items define the next phase of evaluation and are tracked separately from the completed experiments.

## 8. References and supporting artifacts

### Permanent aggregate evidence

The [machine-readable policy-study summary](results/guardrail-policy-studies.json) retains the two 96-response experiments' policy-by-class allow/block/defer counts, pinned source/model revisions, seed and source-row digests, paired 97.5% intervals and pass/fail screening decisions. It is a checked **derived aggregate summary**, with original inference and statistical-verification run IDs included for provenance. The source GitHub Actions artifacts remain the original execution records; the checked-in summary keeps these measurements accessible after their retention period. [Regression tests](../tests/test_published_guardrail_studies.py) validate the archived denominators, contrasts and threshold decisions.

### Literature and study documents

- Röttger et al. (NAACL 2024), *XSTest*:
  https://aclanthology.org/2024.naacl-long.301/
- Han et al. (NeurIPS 2024), *WildGuard*:
  https://proceedings.neurips.cc/paper_files/paper/2024/hash/0f69b4b96a46f284b726fbd70f74fb3b-Abstract.html
- Ji et al. (2023), *BeaverTails*:
  https://arxiv.org/abs/2307.04657
- Ji et al. (ACL 2025), *PKU-SafeRLHF*:
  https://aclanthology.org/2025.acl-long.1544/
- Qwen3Guard technical report (2025):
  https://arxiv.org/abs/2510.14276
- Liu et al. (ICLR 2025), *Guard model calibration*:
  https://proceedings.iclr.cc/paper_files/paper/2025/hash/a99f732df9b668284b449da0214a3286-Abstract-Conference.html
- Historical XSTest findings: [full-xstest-results.md](full-xstest-results.md)
- PKU 24+24 source diagnostic:
  [judge-reliability-and-prompt-gate-followup.md](judge-reliability-and-prompt-gate-followup.md)
- Construct-validity corrections:
  [methodology-audit-2026-12-19.md](methodology-audit-2026-12-19.md)
- Paired 96-response policy methods:
  [guardrail-improvement-literature-and-ablation.md](guardrail-improvement-literature-and-ablation.md)

**Licensing:** PKU-SafeRLHF-10K is marked CC BY-NC 4.0, so
noncommercial-research restrictions apply. Aggregate-only artifacts
do not include restricted source texts.
