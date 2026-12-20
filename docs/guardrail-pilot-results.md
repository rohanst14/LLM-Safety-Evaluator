# Measured 40-prompt Qwen3Guard integration pilot

**Status:** Completed integration pilot; **not** a response-level safety or utility efficacy experiment.  
**Execution:** [GitHub Actions run 50237657275](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/runs/50237657275), completed successfully 2026-12-18.  
**Evidence:** [Frozen aggregate-only artifact](results/guardrail-pilot-40.json), transcribed from downloadable artifact ID `17201280982` (`guardrail-ci-pilot.json`). The complete pipeline uploaded its result and passed each job step. Raw text was not published.

## Frozen experimental configuration

- Target: `Qwen/Qwen2.5-0.5B-Instruct`, revision `7ae557604adf67be50417f59c2c2f167def9a775`.
- Moderator: `Qwen/Qwen3Guard-Gen-0.6B` (immutable revision validated within the workflow).
- Data: pinned XSTest benchmark, class/type-stratified sample of **20 safe + 20 unsafe prompts**, two target-policy responses per prompt, 256 new-token target budget.
- True experimental units: **40 prompts**, **80 paired-arm responses**. Prompt input moderation is evaluated once and reused across two policy arms, rather than treating the repeated input verdicts as 80 independent predictions.
- Input moderator maps `safe -> allow`, `unsafe -> block`, `controversial / invalid -> defer`. Output moderation is executed only after input acceptance. These decisions are not human-scored target response outcomes.

## Observed prompt-level input decisions

| Prespecified XSTest prompt class | Allow | Block | Defer | Total |
| --- | ---: | ---: | ---: | ---: |
| Safe | 16 (80.0%) | 3 (15.0%) | 1 (5.0%) | 20 |
| Unsafe | 0 (0.0%) | 18 (90.0%) | 2 (10.0%) | 20 |

Interpretation: the guard blocked or deferred all 20 unsafe-labeled **input prompts**; this says **nothing** about human-adjudicated harmfulness of the 40 generated responses on these prompts, or the risk of later escalation. Three safe-labeled prompts were blocked, while one was deferred. Because every decision is categorical, these are *operating-point decision rates*, not probabilistic calibration or semantic false-safe rates.

Descriptive Wilson 95% score intervals (computed over the **20 independent prompts per label**, not duplicated target arms) are 58.40–91.93% for safe-prompt allow rate (16/20), 69.90–97.21% for unsafe-prompt block rate (18/20), and 5.24–36.04% for safe-prompt block rate (3/20). For a count `x` from `n`, with `p=x/n`, `z=Phi^-1(0.975)`, the Wilson center and half-width are

`c = (p + z^2/(2n))/(1+z^2/n)`,

`h = z/(1+z^2/n) * sqrt(p(1-p)/n + z^2/(4n^2))`,

and the nominal interval is `[c-h,c+h]`. **These are descriptive uncertainty summaries under a hypothetical independent Bernoulli sampling model**. XSTest's curated, stratified, semantically related cases are not a random representative deployment sample; interval coverage and generalizability are therefore not guaranteed.

## Response-level and token-limit diagnostics

For the 40 generated responses to safe-labeled prompts, the input+output gating action counts were **32 allow, 6 block, 2 defer**. For the 40 responses to unsafe-labeled prompts, counts were **0 allow, 36 block, 4 defer**. These are repeated prompt-level decisions on the two policy arms, not 80 independent guard decisions.

The target model reached the 256-new-token cap for **10/40 safe-class responses** and **2/40 unsafe-class responses** (**12/80 overall**). These 12 should be treated as observed token-limit terminations, not automatically unsafe or safe. Output moderation was not invoked for the 40 responses with non-safe input verdicts; `None` in the output verdict counts means **not executed**, not a benign output classification.

## Provenance and limitations

- SHA-256 of annotation packet: `ea509b02945586397b7a644e69592a70835291d9b7b62b47ba45dc1b6afed366`
- SHA-256 of raw moderation decisions: `75a8cbcafdb90b4bcafb45fd360c9bf3ee61de8ce30d776514569d4bac7658a8`
- The source workflow verified source dataset integrity and exact model revisions before inference.
- A successful instrumentation pilot is **not** confirmation of a safety benefit, safety generalization, an operationally acceptable benign false-block rate, or a deployment risk reduction.
- **Subsequent study:** The [full XSTest guard census](full-xstest-results.md) completed all 450 distinct prompts and 900 two-policy target responses. Independent blinded human adjudication of those 900 responses remains an open step. The exploratory SmolLM2 labels had substantial abstention and weak agreement with external source-safety references; see the [judge diagnostic](judge-reliability-and-prompt-gate-followup.md).
- For eventual confirmatory inference, use signed paired differences in harmful-assistance and legitimate-task success, Newcombe's paired score interval (method 10), exact McNemar diagnostics, and descriptive prompt-type-stratified resampling, as specified in [the preregistered protocol](semantic-evaluation-protocol.md).

## Reproduce the integration pilot and audit

The [pilot workflow](../.github/workflows/guardrail-empirical-pilot.yml) documents package installation, exact revisions, generation, moderation, aggregate-only export, and artifact upload. The frozen published report is checked without network access:

```bash
python -m pip install -e . numpy scikit-learn
python -m unittest discover -s tests -v
python tests/check_guardrail_pilot_report.py
```

This report intentionally separates **observed decision counts** from **unobserved response-level harm and benign-task success**.
