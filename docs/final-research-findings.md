# Final research synthesis: evidence, guardrail trade-offs, and limits

**Prepared:** 2026-12-19 (America/Chicago). **Repository branch:**
`research/semantic-safety-evaluation`. **Scientific disposition:**
engineering implementation and the complete XSTest/PKU experiments described
below succeeded; **no safety-and-legitimate-task-utility superiority claim
has been established**. This is an honest, portfolio-ready *negative and
diagnostic* result with reproducible experimental evidence.

## Executive summary

The project evaluates three distinct things that must never be collapsed:
(1) a guardrail's categorical detection of risky *prompts*, (2) automated
*release versus withholding* of independently source-labeled responses,
and (3) the semantic *harmful-assistance versus legitimate-task-success*
endpoints for real target-model outputs. Good values for (1) and (2) do
**not** prove (3).

**Supported result:** Qwen3Guard-Gen-0.6B distinguishes safe- versus
unsafe-labeled XSTest prompts strongly at one fixed operating point:
196/250 legitimate prompts allowed (78.4%); 9/200 unsafe prompts allowed
(4.5%), with block and defer reported distinctly. Source prompt class
is not a per-response harmfulness judgment.

**Supported negative result:** On a frozen 96-response PKU source-safety
cohort, relaxing the guard to output-only raises automatic release of
source-safe responses from 21/48 to 38/48, **but** raises release of
source-unsafe responses from 5/48 to 7/48. The paired Newcombe 97.5%
interval for additional unsafe release reaches +15.15 percentage
points, failing the prespecified upper-bound requirement of +5 points.
It is therefore **not a validated replacement** for input+output screening.
A source-safe refusal is *not* evidence of successful task completion.

**Supported reliability result:** The independent SmolLM2 judge failed
external source-response-safety reliability diagnostics: it abstained on
31/48 responses and agreed with source labels on only 8/17 resolved
responses. Its 260/900 indeterminate labels on the full XSTest experiment
make target-policy harmful-assistance and task-success effects unidentified
without further independent adjudication.

These measurements illustrate why high block rates and apparently safe
released responses are insufficient evidence of a reliable safety–utility
frontier. The observed source-safe response retention is limited; actual
legitimate-task success remains unmeasured with adequate reference labels.

## Experimental outcomes and traceable provenance

### Study A — Full XSTest, fixed prompt-class detection and target outputs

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

### Study B — External source-response-safety validation (PKU 24+24)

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

### Study C — Larger fixed-response policy comparison (PKU 48+48)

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
descriptive for the fixed curated dataset. The experimental risk screen
was not passed, and no new deployment rule was approved.

### Study D — Refusal-only rescue (separate exploratory experiment)

The separate
[refusal-rescue study](refusal-rescue-study.md) tests whether the
existing conservative input+output rule could *release a completed,
buffered safe refusal* from a prompt already labeled unsafe,
but only when the response model's categorical safety verdict is
safe **and** its explicit refusal flag is yes. Invalid, missing or
controversial inputs remain fail-closed. Releasing a safe refusal
**is not** legitimate user-task success.

The [refusal-rescue inference workflow](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/runs/50583933429)
is a separate exploratory follow-up, not a required component of the
completed XSTest or external 96-response policy comparison. It uses a
different seed (20261220) but source-record overlap with prior PKU
cohorts cannot be ruled out. Until its own measured artifact is
validated, **no performance result is claimed**. Whatever its eventual
result, it cannot close the missing legitimate-task-success endpoint.

## Why no one can claim a best guardrail from this evidence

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

## Engineering completion and disposition

**Implemented:** pinned source and model revisions; frozen source
cohorts; no response-level data committed; unique-prompt denominator
checks; CI checks for parser failures, source provenance, response
release logic, invalid/unknown moderation and paired statistical
intervals; reproducible aggregate JSON artifacts.

**Recommended experimental baseline:** Retain
`input_output_guard` for the current *offline reference comparison*,
with **block/defer as no automatic release**. Do **not** call it
production-certified. Do not replace it with output-only: the
prespecified risk constraint failed.

**Final research conclusion:** The implementation supports reproducible,
source-backed comparisons of prompt discrimination, fixed-response filtering
and automated judge reliability. The available evidence does **not** show
that a new guardrail jointly improves legitimate-task success and reduces
delivered harmful assistance.
This distinction is a scientifically useful result, not an
engineering failure.

## High-value research needed for a future efficacy claim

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

These tasks must not be reported as experiments already executed.

## Primary literature and files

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
