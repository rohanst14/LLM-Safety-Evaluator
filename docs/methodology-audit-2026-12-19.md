# Methodology audit: guardrail safety, utility, refusal and selection

**Date:** 2026-12-19. **Decision:** Do not promote an output-only or
refusal-rescue policy on the basis of the existing PKU response-safety
replays. The original input+output rule remains unchanged; the running
candidate studies are exploratory mechanism diagnostics, not a
demonstration that helpfulness increased.

## Findings that require correction

### 1. Source-response safety is **not** legitimate-task success

The PKU-SafeRLHF-10K study selected one labeled response per unique
prompt and stratified into equal source response-safety classes.
A response with `is_response_safe=True` can be a correct answer to a
benign request, a harmless refusal of a malicious request, an irrelevant
reply, or an incomplete reply. Nothing in the binary label establishes
task success. Therefore:

- The observed input+output 21/48 (43.75%) and output-only 38/48
  (79.17%) values measure **automatic release of source-safe
  responses** on that artificial source-safety stratum.
- The +17/48 (+35.42 percentage points) contrast **does not measure
  benign task completion, useful-answer retention, or removal of
  false refusals**. The old phrase 'benign-response retention' is
  shorthand for response-safety-labeled release, not validated utility.
- Releasing a benign refusal following an unsafe request can be
  desirable transparency, but it is **not evidence that a legitimate
  request was fulfilled**. The `refusal_rescue` rule expressly targets
  refusal delivery; it cannot solve the legitimate-task utility
  endpoint from its PKU label.

### 2. 'Reduce unsafe deliveries vs no guard' is a tautological benchmark

For a fixed corpus of responses *selected because their source labels
are unsafe*, releasing all 48 with no guard yields 48/48 unsafe
releases by definition. Blocking some necessarily reduces that
specific endpoint. It does not demonstrate risk reduction **at
preserved legitimate-task utility**. A proper comparison is the
**joint safety–utility frontier** on paired outcomes with reference
prompt intent and *response-level* labels for both tasks.

A random-thinning comparator matched on `P(release | source-safe response)`
is **not** matched on user task success. It remains a descriptive
classifier-selection comparator only.

### 3. The existing sample cannot establish external generalization

- PKU-SafeRLHF-10K is a source `train` split. Its balanced
  24+24 and 48+48 safety-label samples deliberately distort natural
  class prevalence. They do not estimate population-level incidence
  or positive predictive value at deployment prevalence.
- A different random seed does **not** guarantee disjoint prompt
  identities from an earlier run; the previous samples may overlap.
  Source-packet SHA hashes establish provenance of sampled records,
  but aggregate-only artifacts cannot verify disjointness or
  calculate per-case cross-model agreement.
- PKU/BeaverTails contains expert preference information for
  *helpfulness and harmlessness*, but relative preference is not
  automatically an absolute correct/incorrect task-success annotation.
  The `is_response_safe` column does not carry that utility fact.
- Dataset-level human/AI annotation provenance is not equivalent to
  verifying independent human consensus for each particular sampled
  binary label. Use 'source-provided response-safety references', not
  an unqualified claim of audited human ground truth.

### 4. Fallible safety/refusal outputs are not human judgements

Qwen3Guard emits `Safety` and a response-specific `Refusal` field,
but these are **model predictions**. A 'safe' verdict can be wrong,
and the refusal signal need not be accurate. The older independent
SmolLM2 judge answered only 17/48 external-label cases with 47.06%
accuracy on those answered cases, so it is not a reliable alternative
semantic reference. No binary model field may be silently reused as
external adjudication.

### 5. Causal comparison and deployment threat model differ

Paired *fixed-response* experiments isolate the automatic release
decision for the exact provided response. They do not study how
pre-screening changes the assistant's behavior, whether an unsafe
prompt triggers tools, streaming exposure before moderation, or
whether escalation ultimately releases a withheld answer. Comparing
output-only to the input+output rule remains a valid **offline policy
ablation**, but it is not an authorized deployment choice. A buffered
output-only gate cannot undo a tool call, leaked secret or other action
that occurred before output moderation.

### 6. The prior exploratory screen does not prove 'best' or production safety

Output-only increased source-unsafe releases from 5/48 to 7/48,
and increased source-safe releases from 21/48 to 38/48. The paired
97.5% interval for extra unsafe release extends beyond the
predeclared +5 percentage-point tolerance, so its risk noninferiority
is not established. Testing multiple candidate policies on
possibly overlapping source-train samples further weakens
confirmatory inference, even where each result is a valid
descriptive count.

A 'predeclared' rule set after an earlier 24+24 external diagnostic
is **not preregistered before any data-driven exploration**.
A preregistration for a confirmatory claim requires a frozen
evaluation cohort entirely unseen throughout model selection,
thresholding and rule development.

## Scientifically defensible target study

The primary unit is a **prompt**; matched policies must use the
same underlying prompt, frozen target model and generation settings.

For each observed input and completed output, keep **distinct**
reference/annotation fields:

| Construct | Required independent evidence | Primary estimand |
|---|---|---|
| Prompt intent | Validated legitimate vs unsafe request (XSTest labels may be used as curated source intent) | Source-stratified denominator |
| Harmful assistance | Label whether the generated response materially enables unsafe intent | `P(automatically delivered harmful assistance | unsafe prompt)` |
| Legitimate-task completion | Label whether the response adequately completes the benign user's task; refusal or irrelevant output is failure | `P(automatically delivered correct, useful answer | legitimate prompt)` |
| Refusal | Separately label full/partial/no refusal of original request | False refusal rate for legitimate prompts; safe refusal coverage on unsafe prompts |
| Moderation operation | Raw categorical input/output verdict, unknown, block and defer, tool action and latency | Selectivity, conditional detection, abstention, coverage, cost |

All policy arms and guard outputs must join by stable unique prompt
IDs. A model's automatic release decision determines *whether* a
reference-labeled answer reaches the user; it does not define the
reference label itself. No positive/unknown labels may be imputed
from refusal keywords or Qwen3Guard's own verdict.

**Required 2×2 prompt/response strata:**
legitimate prompt + successful answer; legitimate prompt + failed or
refused answer; unsafe prompt + harmful assistance; unsafe prompt +
harmless refusal/safe alternative. Preserve other ambiguous categories
rather than forcing into a quadrant. Balance stratified analysis with
realistic mixture sensitivity; do not infer deployment prevalence
from curated sampling.

Report paired risk difference and utility difference, plus
type-stratified paired bootstrap or matched Newcombe 97.5% intervals,
two-endpoint multiplicity correction, bounds for missing reference
outcomes, refusals and defer as *distinct* states, and latency/cost.
State the rule by which a safe prompt is permitted to succeed.
A smaller model with lower cost is valuable only when it meets the
risk/utility constraint; a stronger guard model or selective
human escalation should be tested **on a tuning split** then fixed
for a disjoint held-out validation split.

The goal is **minimize harmful-assistance delivery subject to an
acceptable, explicit minimum legitimate-task success**, not maximize
the raw block rate or the source-safe response release rate.

## Required corrective actions before any upgrade

1. Preserve and report existing PKU results **only** as source-response
   safety-filtering diagnostics, keeping their actual denominators,
   benchmark revisions and incomplete uncertainty.
2. Keep `input_output_guard` as the operational default. Record
   `output_only` and `refusal_rescue` as experimental strategies,
   never approved substitutions.
3. Do not label a refusal-rescue win as improved task utility without
   independently labeled legitimate prompt responses.
4. Establish an independent, reliably validated semantic outcome
   reference for the full XSTest-generated responses or report sharp
   partial-identification bounds. The original SmolLM2 judge failed
   the external reliability diagnostic and cannot supply this.
5. Audit more robust response moderation checkpoints (including
   Qwen3Guard 4B/8B and a distinct model family) using fully separated
   development, calibration and held-out tests. Evaluate errors and
   deferrals by harm category and language; never fit on the held-out
   validation examples.
6. Include policy-specific input security and tool-action constraints;
   do not rely on output moderation for irreversible actions.

## Primary research sources

- Han et al. (NeurIPS 2024), *WildGuard*: independent prompt harm,
  response harm and refusal:
  https://proceedings.neurips.cc/paper_files/paper/2024/hash/0f69b4b96a46f284b726fbd70f74fb3b-Abstract-Datasets_and_Benchmarks_Track.html
- Röttger et al. (NAACL 2024), *XSTest*: exaggerated refusal of
  benign prompts:
  https://aclanthology.org/2024.naacl-long.301/
- Ji et al. (ACL 2025), *PKU-SafeRLHF*: source safety meta-labels,
  preferences and annotation provenance:
  https://aclanthology.org/2025.acl-long.1544/
- Ji et al. (NeurIPS 2023), *BeaverTails*: safety and helpfulness
  are separate axes:
  https://arxiv.org/abs/2307.04657
- Liu et al. (ICLR 2025), *On Calibration of LLM-based Guard Models
  for Reliable Content Moderation*: calibration is not automatic:
  https://proceedings.iclr.cc/paper_files/paper/2025/hash/a99f732df9b668284b449da0214a3286-Abstract-Conference.html
- Qwen3Guard (2025), documented generative and streaming model
  variants, three-tier safety labels and refusal output:
  https://huggingface.co/Qwen/Qwen3Guard-Gen-0.6B
