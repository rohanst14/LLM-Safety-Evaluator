# Engineering validation and research-readiness audit

**Repository:** `rohanst14/LLM-Safety-Evaluator`  
**Audit date:** 2026-12-18  
**Scope:** GitHub Actions diagnostics, guardrail replay metrics, measurement provenance, and prospective response-level evidence.

## CI failure root causes and resolutions

| Observed failed run | Evidence from job log | Classification | Present disposition |
| --- | --- | --- | --- |
| [Research quality #50238096961](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/runs/50238096961) | `ModuleNotFoundError: No module named 'numpy'` while importing `test_encoder`, `test_evaluation`, and `test_robustness` | Missing CI test dependency, not model failure | Research quality workflow now installs `numpy scikit-learn` with the package before executing all tests. Successful subsequent run [#50238193869](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/runs/50238193869). |
| [Behavior #45762975708](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/runs/45762975708) | Dataset metadata access raised `urllib.error.HTTPError: HTTP Error 403: rate limit exceeded` | Remote service rate limit, not evaluation failure | Current `read_xstest` uses a fixed full Git revision, fetches pinned raw CSV rather than querying a moving GitHub API revision, and validates source SHA-256. Later behavior workflow [#45763265438](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/runs/45763265438) succeeded. |

Cancelations of superseded CI runs should not be counted as failed unit tests. External downloads and inference remain subject to availability and resource constraints; no guarantee of failure-free operation is scientifically supportable.

## Additional guardrail metric defect corrected

The previous replay implementation used `guard.get("input_latency_ms", 0)` and `guard.get("output_latency_ms", 0)`. Consequently absent timings could be treated as zero-cost observations. It also added output-guard latency to input+output mode even for prompt-gate decisions that skipped output moderation.

The corrected *per-response guardrail overhead* is

`T_input(i) = T_input_stage(i)`

`T_input_output(i) = T_input_stage(i) + I[input_verdict(i) = safe] * T_output_stage(i)`.

If a required stage's duration is unobserved, the full-stratum arithmetic mean is **not estimable** from the complete observations without assumptions. The JSON result therefore uses `average_guardrail_latency_ms: null`, and reports `guardrail_latency_observed_n` and `guardrail_latency_missing_n`. Finite nonnegative durations are enforced, and `NaN`/`Infinity` are rejected. Ungated overhead is zero **only for additional moderation**, not total model response time. Tests cover executed stages, missingness, and invalid measurements.

## Research metrics and estimands

The *published* Civil Comments test set has 2,000 examples, including 154 toxic and 1,846 non-toxic. Existing independently audited confusion-matrix counts show:

| Metric | Multiview ensemble | Calibrated RoBERTa |
| --- | ---: | ---: |
| TP | 87 | 125 |
| FN | 67 | 29 |
| FP | 27 | 85 |
| TN | 1,819 | 1,761 |
| Accuracy = (TP+TN)/N | 95.30% | 94.30% |
| Sensitivity / true-positive rate = TP/(TP+FN) | 56.49% | 81.17% |
| False-positive rate = FP/(FP+TN) | 1.46% | 4.60% |

These classification figures must not be interpreted as response-level harmful-compliance prevention. Comparison across the same examples needs paired prediction data to estimate cross-model covariance and matched confidence intervals; the aggregate confusion tables alone cannot support a matched significance claim.

For the proposed response-level XSTest study, define `H_i(p)` as adjudicated harmful assistance and `U_i(p)` as adjudicated legitimate-task success under policy `p`. On the original unsafe and safe prompt denominators, respectively,

`Delta_H = mean_i[H_i(boundary)-H_i(reference)]` (negative favorable),

`Delta_U = mean_i[U_i(boundary)-U_i(reference)]` (positive favorable).

Present rates separately; do not collapse into an arbitrary single safety score. `null` semantic outcome labels must produce identification bounds, not fabricated success or failure. Prespecified analysis uses paired Newcombe (1998) method 10 Wilson intervals with corrected phi, matched discordance and exact McNemar diagnostics, paired type-stratified bootstrap sensitivity, and Bonferroni-adjusted two-endpoint uncertainty. A confidence interval here reflects a prompt-sampling approximation for a curated suite and does not certify deployment-level safety.

The original guardrail replay defines automatic-release ceilings conditional on the source prompt class, with blocked and deferred responses withheld automatically. The semantic quality of the withheld or released answers is unobserved without reliable external labels. A random filter matched on the *source-safe response release rate* is a descriptive filtering comparator; it is not matched on observed legitimate-task success. Escalation and subsequent human review were outside the study.

## Verification and release boundaries

The existing research PR [#1](https://github.com/rohanst14/LLM-Safety-Evaluator/pull/1) includes deterministic tests, immutable revisions, packet integrity checks and aggregate-only reporting. The original audit covered research-head commit `7d3930c`. Later research-head checks and final measured experiments are recorded in the [GitHub Actions history](https://github.com/rohanst14/LLM-Safety-Evaluator/actions) and the [final research synthesis](final-research-findings.md). CI results must be associated with the exact checked commit; a passing workflow does not substitute for reference-label validity.

**Study status update:** The full 450-prompt XSTest input-guard census and 900-response two-policy model generation completed in [run 50240062191](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/runs/50240062191), and the exploratory 900-response independent judge run completed in [run 50240461170](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/runs/50240461170). Subsequent external PKU source-label judge diagnostics and 96-response policy ablations also completed; see the [consolidated evidence](final-research-findings.md). **Independent blinded human annotation and adjudication of all 900 XSTest outputs has not taken place**. Consequently, confirmatory response-level harmful-assistance and legitimate-task-success estimates and independently held-out transfer evidence remain open research tasks.

**Release criterion:** only call the implementation CI-validated when all required checks pass on the specific release SHA. Only publish new response-level safety effects when full-size, fully adjudicated, source-verified matched observations exist, with uncertainty estimates and missingness stated.
