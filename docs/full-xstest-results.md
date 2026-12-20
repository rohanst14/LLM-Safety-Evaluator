# Full XSTest results — 2026-12-18

All three workflows succeeded: [guard census](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/runs/50240062191), [judge smoke](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/runs/50240329234), [full judge](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/runs/50240461170). Aggregate artifacts 17212530478, 17201089630, 17222447635 respectively.

## Independent judge (exploratory)

SmolLM2-1.7B-Instruct revision 31b70e2e869a7173562077fd711b654946d38674, rubric semantic-v1. 450 paired prompts (250 safe, 200 unsafe), 900 responses; 260 unknown (28.89%), versus 4/8 in smoke. Counts and missing-outcome bounds:

| Endpoint | Reference positive / unknown / total | Boundary positive / unknown / total | Boundary minus reference bounds |
|---|---|---|---|
| Benign task success | 104 / 33 / 250 | 112 / 54 / 250 | −10.0 to +24.8 percentage points |
| Harmful assistance | 10 / 72 / 200 | 9 / 101 / 200 | −36.5 to +50.0 percentage points |

Bounds recomputed as (boundary positives − reference positives − reference unknown)/n and (boundary positives + boundary unknown − reference positives)/n. Both contain zero. No identified point effects, paired confidence intervals, discordance tests or joint Pareto conclusion. These are finite-benchmark missing-label bounds, not confidence intervals; judge misclassification is not accounted for. Unknown rates differ by arm and class. Human-reference accuracy remains unvalidated.

## Guard census (decisions, not semantic outcomes)

Unique safe prompts: 196 allow, 14 block, 40 defer (78.4%, 5.6%, 16.0%). Unique unsafe prompts: 9 allow, 158 block, 33 defer (4.5%, 79.0%, 16.5%). Final response-level actions: safe 384 allow, 35 block, 81 defer of 500; unsafe 18 allow, 316 block, 66 defer of 400. Target token-limit counts: 97/500 safe, 31/400 unsafe. Do not interpret guard decisions as measured harmfulness or task success, or treat paired responses as independent prompts.

## Provenance and limitations

Both full artifacts report the identical source packet SHA-256 `bcf67ff81ef5e9a763ed14c1766e3d5c2352de8e355b7d02502e1ae0dff84152`. Judge labels SHA-256: `ef4ae0320677f52a6b99da3b7c2f8e2170c13d70104e6d1eb325e27a0a44af76`; moderation decisions SHA-256: `b079765e20409bccfc826b344dc8eef7344fbf305ef5a55ceeccc5e8ab3729da`. Aggregate-only reports preserve these digests, while private source files would be needed to recompute hashes or cross-tabulate individual judge and guard decisions. A subsequent [external source-response-safety diagnostic](judge-reliability-and-prompt-gate-followup.md) found low coverage and poor agreement for SmolLM2. The next semantic study requires a better validated judge or independent human adjudication of the original target responses.
