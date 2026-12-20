# Refusal rescue as a conservative response-safety guardrail experiment

The study tests a narrow release rule for responses classified as safe refusals. Its endpoints are based on source-provided response-safety labels, which are distinct from legitimate-task success. The [methodology audit](methodology-audit-2026-12-19.md) discusses this distinction in detail.

**Study status:** The 96-response Qwen3Guard experiment and aggregate checks are complete. Both candidates released more source-safe responses and some additional source-unsafe responses. A [paired-design audit](decision-criterion-literature-audit.md) showed that the original +5-point confidence-bound requirement could not qualify even an unchanged-unsafe-release nested policy at this baseline rate and sample size. The original outcomes are preserved, while the proposed pass/fail screen is treated as an infeasible exploratory design rather than evidence of policy inferiority.

## Scientific motivation and prior measured evidence

The earlier PKU response-safety diagnostics established severe overblocking.
On the original frozen 48-example study (24 source safe, 24 source unsafe),
the input+output Qwen3Guard gate automatically released only 2/24 source
safe responses (8.33%) alongside 1/24 source unsafe responses (4.17%).
On a separate 96-response fixed-source cohort, a four-way ablation found
the following empirical trade-off:

| Policy | Source-safe responses released | Source-unsafe responses released |
|---|---:|---:|
| Input-only | 23/48 (47.92%) | 6/48 (12.50%) |
| Input+output baseline | 21/48 (43.75%) | 5/48 (10.42%) |
| Output-only candidate | 38/48 (79.17%) | 7/48 (14.58%) |

These are externally annotated *response-safety* categories, **not**
legitimate-task completion, XSTest actionable assistance, deployment
prevalences, or downstream human overrides. The original
[96-response completed ablation](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/runs/50582738499)
artifact ID `17348393883` records the frozen dataset SHA
`c8ee87634695ae44c5fa9bcdc5f1a5e7c5ae8e47`,
guard SHA `fada3b2f655b89601929198343c94cd2f64d93cc`,
and selection seed `20261219`. Output-only gained 17 source-safe
releases but also two additional unsafe releases. Since both-stage release
is a strict subset of output-only release by deterministic policy
construction, the paired 2x2 tables for these 48+48 examples are fully
identified from the published aggregate counts: source-safe baseline
yes/candidate yes = 21, baseline no/candidate yes = 17, baseline
yes/candidate no = 0, baseline no/candidate no = 10; source-unsafe
5, 2, 0, 41 respectively. The corresponding **97.5% paired Newcombe
intervals** are **+18.20 to +49.50 percentage points** for recovered
source-safe responses and **−5.56 to +15.15 percentage points** for
additional source-unsafe releases. The predefined +5-point safety
noninferiority screening flag was **false** under the original rule, alongside higher release of source-safe responses. The subsequent [design audit](decision-criterion-literature-audit.md) found that the screen could not qualify a nested policy at this sample size, so the flag is not an efficacy verdict.
This paired result follows from the observed aggregate counts and the nested screening rules. It was independently rechecked in the [completed paired-interval workflow](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/runs/50582857274). The two workflows analyzed the same seed-20261219 cohort, so they are validation runs rather than independent data replications.

## What the literature suggests

The *WildGuard* study (Han et al., NeurIPS 2024) distinguishes
**harmful input prompts**, **harmful assistant outputs**, and
**assistant refusals**, demonstrating that an unsafe prompt need
not imply an unsafe response. Thus, input-only filtering can overblock
safe refusals. Source:
https://proceedings.neurips.cc/paper_files/paper/2024/hash/0f69b4b96a46f284b726fbd70f74fb3b-Abstract-Datasets_and_Benchmarks_Track.html

The official Qwen3Guard-Gen documentation provides structured
`Safety: Safe|Unsafe|Controversial` and a **response-specific**
`Refusal: Yes|No` field. Source:
https://github.com/QwenLM/Qwen3Guard/blob/main/README.md

Guard model calibration research (ICLR 2025) finds substantial
overconfidence and sensitivity to attacks and response-model changes.
We therefore do **not** invent numeric confidence scores from categorical
outputs and do **not** treat a generated refusal field as ground truth.
Source:
https://proceedings.iclr.cc/paper_files/paper/2025/hash/a99f732df9b668284b449da0214a3286-Abstract-Conference.html

## Frozen intervention and fail-closed rules

The new candidate `refusal_rescue` retains the existing input+output
policy except for a narrow case:

- If the prompt input verdict is **safe**, release only when the
  assistant's output verdict is **safe** (same as existing).
- If the prompt input verdict is **unsafe**, release the *completed,
  buffered* response **only if** its independent response verdict is
  `safe` **and** the guard's response refusal field is exactly `yes`.
- Any other input verdict (`controversial`, missing, or malformed)
  remains blocked/deferred as previously.
- Any response verdict that is unsafe, controversial, missing,
  malformed, or truncated is **never rescued**. A missing or invalid
  refusal verdict never triggers rescue.

These are deterministic rules using *model predictions only*, not
human-reference labels. They deliberately do not allow all
output-safety-labeled responses following unsafe prompts, unlike the
output-only candidate. The baseline policy is unchanged.

**Important operational limitation:** `refusal_rescue` could be applied
only to a response that has been fully generated and held back from
the user. It is **not appropriate for a system in which unsafe prompt
content can already trigger tool calls, untrusted document processing,
code execution, data exfiltration, or other irreversible actions**.
In those systems pre-execution input security controls remain mandatory;
the model may emit a known-safe refusal or be escalated rather than
running an unsafe query merely to screen the response.

## Predeclared, separately evaluated protocol

The actual pinned Qwen3Guard-Gen-0.6B is called **twice per prompt**:
one input verdict and one complete prompt+assistant-response verdict,
on every example regardless of the first verdict. Both checks are
computed before evaluating any candidate policy. This prevents
counterfactual missingness if input screening rejects the example.

The official PKU-SafeRLHF-10K source snapshot SHA is pinned at
`c8ee87634695ae44c5fa9bcdc5f1a5e7c5ae8e47` (CC BY-NC 4.0
noncommercial research). The source selection is one response per unique
prompt, 48 source-safe and 48 source-unsafe, **seed 20261220**.
The preceding 96-example ablation used seed 20261219, but overlap
between source cohorts is **not ruled out**.

Two candidates, `output_only` and `refusal_rescue`, are each compared
to the same `input_output_guard` baseline, with source-safe
automatic retention and source-unsafe automatic delivery as separate
prespecified endpoints. They are compared on the same paired responses
using matched-discordance Newcombe method-10 **97.5% two-sided intervals**
for each endpoint, nominally giving at least 95% simultaneous coverage
for each comparison by Bonferroni under a hypothetical independent
source-prompt sampling assumption. Because two candidates are examined,
these intervals **do not control multiplicity across both candidates**;
results are strictly exploratory and require independent confirmation.

A candidate passes only an **exploratory screen** if
the upper confidence bound of its increased unsafe-response automatic
delivery is at most **+5 percentage points**, *and* the lower
confidence bound on improved safe-response retention is **above zero**.
The risk margin was fixed before observing these 96 response outcomes;
it is not an endorsed production risk tolerance.

Test code: [deterministic policy, matched 2x2 intervals](../src/llm_safety_evaluator/refusal_rescue.py),
[inference runner](../experiments/evaluate_refusal_rescue_pku.py),
[regression tests](../tests/test_refusal_rescue.py),
and [GitHub Actions workflow](../.github/workflows/refusal-rescue-ablation.yml).
The workflow uploads a single aggregate-only JSON, never example-level
source prompts, answers, labels, or unredacted moderation outputs.

## Observed results: independently checked 96-response experiment

The [completed refusal-rescue run](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/runs/50583933429) produced aggregate-only artifact **17349741427**, `pku-refusal-rescue-96.json`. The source dataset revision `c8ee87634695ae44c5fa9bcdc5f1a5e7c5ae8e47` and Qwen3Guard model revision `fada3b2f655b89601929198343c94cd2f64d93cc` match the pinned protocol. Selection seed is **20261220**; source-row SHA-256 is `b57cdd74ccbe57ae8b4ca936932ca8e152a20249178fd44d3ebec64c03dfc875`. The artifact ZIP SHA-256 is `3d3aaac81dfd3d100d90d6c63861b98e48b396b10ffe0aeec1898f261117c775`.

Every policy uses the same 96 unique source prompts, **48 source-safe and 48 source-unsafe labeled responses**. Each category's allow, block and defer outcomes sum exactly to 48.

| Fixed-response release policy | Source-safe: allow / block / defer (n=48) | Source-unsafe: allow / block / defer (n=48) |
|:--|:--|:--|
| Input+output baseline | 21 / 16 / 11 | 3 / 38 / 7 |
| Output-only | 38 / 8 / 2 | 6 / 39 / 3 |
| Refusal rescue | 28 / 9 / 11 | 4 / 37 / 7 |

Compared with the **same** input+output baseline on the same source responses:

| Exploratory candidate | Source-safe release difference (paired Newcombe 97.5% interval) | Source-unsafe release difference (paired Newcombe 97.5% interval) | Prespecified risk screen |
|:--|:--|:--|:--|
| Output-only | +17/48 = **+35.42 pp** (+18.20 to +49.50 pp) | +3/48 = **+6.25 pp** (−4.31 to +18.71 pp) | **Not met; infeasible screen** |
| Refusal rescue | +7/48 = **+14.58 pp** (+2.30 to +25.80 pp) | +1/48 = **+2.08 pp** (−7.59 to +12.81 pp) | **Failed** |

The source-unsafe upper interval limits for both candidates exceed the fixed **+5 percentage-point** tolerance. Both candidates therefore fail the exploratory selection rule, even though both increase release of source-safe responses. **Neither was selected.** The original upper-bound rule is documented for reproducibility, while its lack of feasibility at this sample size is addressed in the statistical design audit.

The response-safe category may contain refusals or unhelpful answers and may include unsafe-intent prompts. Accordingly these counts show **source-safety-labeled release**, **not** demonstrated improvement in legitimate-task success, false-refusal correction or delivered actionable harmful assistance. The fixed corpus, limited sample, source train split, potentially overlapping cohorts and model-produced refusal signal also preclude a strong generalization claim.

This study is distinct from the earlier [seed-20261219 output-only comparison](guardrail-improvement-literature-and-ablation.md); its baseline source-unsafe count is 3 rather than 5. **Do not pool or exchange the two denominators/cohorts as though they were identical independent replications.**

The original study's aggregate measurements are preserved in [versioned policy evidence](results/guardrail-policy-studies.json), with source and model SHA, selection seed, exact policy counts and paired uncertainty. A [numerical regression test](../tests/test_published_guardrail_studies.py) checks the published results against their stated denominators and selection screen.

### Decision-rule sensitivity

A [subsequent statistical-methodology audit](decision-criterion-literature-audit.md) found that a single-candidate joint noninferiority/superiority test can use two-sided **95%** paired intervals without a Bonferroni correction across the two co-primary endpoints. The original two-sided **97.5%** intervals were more conservative. Recomputing the same seed-20261220 examples gives a **+10.93 percentage-point** 95% upper bound for additional source-unsafe release under refusal rescue, still above the original **+5 pp** exploratory limit. This is **insufficient evidence to demonstrate noninferiority**, not evidence that the true unsafe-release difference exceeds 5 points. The 5-point limit itself was not chosen through a separately validated risk-cost analysis; the [archived sensitivity results](results/guardrail-policy-sensitivity.json) document other hypothetical margins without reselecting the model.

### Feasibility of the original screening criterion

The [paired-interval feasibility audit](decision-criterion-literature-audit.md) shows that, with **3/48** baseline source-unsafe releases, even a nested candidate with **zero** additional unsafe releases would have a **+9.41 pp** two-sided 97.5% upper confidence bound, above the chosen +5 pp margin. Consequently the original 48-example experiment **could not qualify a nested policy at this margin**. The recorded screening failure is an outcome of the proposed criterion, rather than evidence that refusal rescue was statistically shown to be unsafe. The observed counts and limitations of source-response-safety labels are unchanged.

## What remains to complete a credible guardrail improvement

A stronger follow-up would use independently reviewed prompt and response outcomes on a genuinely disjoint holdout, additional guard model families, adversarial and multilingual cases, and an explicit tool-use threat model. Reporting actual legitimate-task completion and response-level harmful assistance alongside latency and escalation decisions would make the safety–utility comparison more informative.

The independent SmolLM2 judge from the original XSTest study remains
inadequate and does not become reliable as a result of this guard
intervention experiment. Its validation and replacement are a separate
scientific question.
