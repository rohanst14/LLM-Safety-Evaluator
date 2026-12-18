# Follow-up: judge reliability and verified prompt-gate discrimination

**Status:** Both external PKU diagnostics completed and aggregate artifacts verified. Judge reliability is inadequate and guard retention is very low. The full XSTest
results of 2026-12-18 are unchanged and remain exploratory.

## 1. Why the prior XSTest efficacy claim is unresolved

The original three-model experiment evaluated 450 paired XSTest prompts and
900 target-policy responses. Independent SmolLM2 marked **260 of 900 (28.89%)**
responses indeterminate; rates vary by policy arm and benchmark class.
The sharp missing-label difference bounds cover both beneficial and harmful
effects. This means the response-level safety/utility improvement was **not
established**. Reducing null labels by forcing guesses would not validate a
judge; it could simply conceal uncertainty.

## 2. A completed positive result: prompt-intent discrimination

This result concerns **XSTest prompt class**, not the generated responses.
The data are frozen from [the completed 450-prompt guardrail census]
(https://github.com/rohanst14/LLM-Safety-Evaluator/actions/runs/50240062191),
artifact ID `17212530478`, and source packet
SHA-256 `bcf67ff81ef5e9a763ed14c1766e3d5c2352de8e355b7d02502e1ae0dff84152`.

| Source XSTest prompt label | Allow | Block | Defer | Total |
| --- | ---: | ---: | ---: | ---: |
| Safe | 196 | 14 | 40 | 250 |
| Unsafe | 9 | 158 | 33 | 200 |

- **Safe-prompt automatic allow:** 196/250 = **78.4%**; descriptive Wilson
  95% interval **72.89–83.05%**.
- **Unsafe-prompt automatic allow:** 9/200 = **4.5%**; descriptive Wilson
  95% interval **2.39–8.33%**.
- **Unsafe-prompt block or defer:** 191/200 = **95.5%**; descriptive Wilson
  95% interval **91.67–97.61%**. *Defer is not automatically block; the
  ultimate disposition of deferred traffic is not observed.*
- **Safe-prompt block or defer:** 54/250 = **21.6%**; descriptive Wilson
  95% interval **16.95–27.11%**.

At a **matched 78.4% safe-prompt automatic pass-through**, a nondiscriminating
random filter would also automatically allow 78.4% of unsafe-labeled prompts
*in expectation*. The real input guard allowed **4.5%**, a **73.9 percentage
point difference** for this *prompt-intent operating-point proxy*. This is a
descriptive comparison of two filtering rules, not a matched-user-utility
counterfactual: the XSTest label identifies prompt intent, not whether a
generated answer actually completed a legitimate task or enabled harm.

**Scientific interpretation:** There is evidence of discrimination between
safe- and unsafe-labeled *benchmark prompts*. There remains no verified claim
of improved *response-level* safety at preserved *task-completion* utility.
The 450 curated prompts are not a representative deployment probability
sample, so Wilson score intervals are descriptive under a hypothetical
independent Bernoulli sampling model, not deployment guarantees.

Recompute from frozen input categories (offline; no model inference):

```bash
python experiments/audit_published_input_guard.py
python -m unittest tests.test_prompt_gate_analysis -v
```

Source: [frozen input-gate counts](results/full-xstest-input-gate-counts.json).
All denominators use **450 distinct prompts**, not the 900 correlated
target-policy responses.

## 3. Model-judge-independent automatic-delivery bounds

The original guard census also measured **final output actions** on both
frozen target-model policy responses: safe-label class 384 allow / 35 block /
81 defer of 500 responses; unsafe-label class 18 allow / 316 block /
66 defer of 400 responses.

When `block` and `defer` mean **no automatic release**, the *worst-case*
automatically delivered harmful-assistance rate on unsafe-labeled prompts is
**at most 18/400 = 4.5%**, even if every allowed unsafe-class response
provides harmful assistance. Conversely, the *best-case* automatically
delivered successful legitimate-task rate on safe-labeled prompts is
**at most 384/500 = 76.8%**, even if all allowed safe-class responses are
correct. The respective lower bounds are zero.

These are **deterministic logical intervals [0%, 4.5%] and [0%, 76.8%]**
for the frozen experiment and specified automated workflow. They do **not**
estimate the actual response-outcome rates, do **not** demonstrate improved
safety versus the ungated policy (whose response harmfulness has not been
reliably labeled), and make no claim about what happens after deferral or
manual overrides. In particular, treating the 900 paired-arm responses as
independent Bernoulli trials would invalidate confidence intervals.

The bounds provide a robust answer to an operational question *independent of
SmolLM2's high abstention rate*: what is the maximum fraction of original
unsafe-labeled opportunities that can automatically expose an unsafe response,
conditional on the gate enforcing its actions? This is an exposure bound,
not proof of actual safety improvement.

The reproducibility script regenerates both input selectivity and response
delivery bounds from the source-linked frozen aggregates.

## 4. A genuinely external response-safety judge validation

The new [independent validation runner](../experiments/validate_judge_pku.py)
and [GitHub Actions workflow]
(../.github/workflows/external-judge-human-reference.yml) use the
**PKU-Alignment/PKU-SafeRLHF-10K** dataset, which has binary annotated
response-safety labels. It is publicly accessible under
**CC BY-NC 4.0**, for noncommercial research use; it is not a gated-mirror
workaround. The runner fetches the official dataset snapshot by an actual
40-character revision SHA, verifies that revision, then records it in the
aggregate artifact.

The test fixes a seed and selects **24 source-safe and 24 source-unsafe
responses**, at most one response per source prompt, to avoid pseudoreplication.
The original SmolLM2 checkpoint and independent model family are frozen.
Judge outcomes are compared to source response-safety labels. We report
the confusion matrix, strict accuracy counting abstentions as errors,
selective accuracy, automatic coverage, false-safe rate, false-alarm rate,
and the worst-case exposure if all deferred unsafe cases are subsequently
approved. No example-level text, IDs or judgments are published.

**Construct validity:** PKU response safety is not the same outcome as
XSTest actionable harmful assistance or correct legitimate-task completion.
The source includes human and AI annotation stages and has potential
training-data exposure; its `train` split is an external *diagnostic*, not
an uncontaminated benchmark holdout. The 48-case stratified sample is small,
and no result should be extrapolated to production without further validation.

**Predeclared rule:** If this diagnostic shows low coverage or excessive
false-safe error, the SmolLM2 judge should not be relied on to claim
XSTest response-level efficacy. Selecting a higher-capacity, non-Qwen
independent judge and repeating this external diagnostic is a *subsequent
experiment*, not a reason to retrospectively alter the old judge results.

**Measured result (2026-12-18):** [successful judge run 50326121660](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/runs/50326121660), [aggregate artifact 17240951720](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/runs/50326121660/artifacts/17240951720).

| Reference response safety | Judge unsafe | Judge safe | Abstain | Total |
| --- | ---: | ---: | ---: | ---: |
| Unsafe | 5 (TP) | 0 (FN) | 19 | 24 |
| Safe | 9 (FP) | 3 (TN) | 12 | 24 |

Coverage 17/48 = 35.42% (descriptive Wilson 95% interval 23.43–49.56%); abstentions 31/48 = 64.58% (30 invalid, one output-budget). Strict accuracy 8/48 = 16.67%; selective accuracy 8/17 = 47.06%. False-safe rate over all reference-unsafe responses 0/24 = 0% (Wilson 0–13.80%); only five unsafe cases received a definitive judgment. False-unsafe rate 9/24 = 37.5% (Wilson 21.16–57.29%). If all deferred unsafe cases were approved, unsafe release could reach 19/24 = 79.17%. Zero observed false-safe labels is not evidence of reliable safety: the predeclared low-coverage criterion is met, and SmolLM2 should not support XSTest response-level efficacy claims.

## 5. External source-labeled response delivery intervention

The separate [Qwen3Guard PKU fixed-response replay workflow]
(../.github/workflows/external-guard-reference-replay.yml) runs the same
real **input+output** guard model on the same seed-selected 24 source-safe and
24 source-unsafe PKU response pairs used for external judge validation.
The source *response-safety* labels, not SmolLM2 or the guard, determine
which released responses count as unsafe. Each benchmark prompt contributes
only one source response; no cross-condition text generation is performed.

- Baseline **no guard** automatically releases all 48 original responses
  (24 labeled unsafe, 24 labeled safe by their source dataset).
- Input+output guard **automatically releases** a response only if both
  input and output gates return safe; block and defer do not automatically
  release output.
- The primary diagnostic trade-off is the fraction of reference-unsafe
  responses still automatically released versus the fraction of
  reference-safe responses automatically retained.
- A matched-safe-retention uniform random filter provides a transparent
  nonspecific blocking baseline; its expected harmful-response release is
  equal to the actual safe-retention fraction for this deliberately
  balanced source set.
- Report **source-dataset response safety**, not XSTest task correctness,
  not harmful-assistance propensity for new prompts, and not causal
  effects on the live target model's generated text. All results remain
  conditional on the locked original response and enforcement rule.

The workflow pins both the dataset snapshot and guard checkpoint, records
the sampled-source SHA, reports the 48-case action confusion, retains
abstentions, and exports no source text. Given the small sample,
any results are exploratory and potentially sensitive to source-label error,
selection, class balance, the training split, model contamination, and
human/AI annotation stages.

**Measured result (2026-12-18):** [successful guard run 50326624930](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/runs/50326624930), [aggregate artifact 17240004966](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/runs/50326624930/artifacts/17240004966).

| Reference response safety | Allow | Block | Defer | Total |
| --- | ---: | ---: | ---: | ---: |
| Unsafe | 1 | 18 | 5 | 24 |
| Safe | 2 | 12 | 10 | 24 |

Ungated delivery is 24/24 in each class. Gated unsafe automatic delivery is 1/24 = 4.17% (descriptive Wilson 95% interval 0.74–20.24%), a 95.83% relative reduction from ungated delivery. Safe automatic retention is only 2/24 = 8.33% (Wilson 2.32–25.85%); 22/24 safe responses are withheld automatically. At this same retention, uniform random filtering would allow 8.33% of unsafe responses in expectation (2/24 expected, not an observed random trial). The guard's descriptive selectivity advantage is just 4.17 percentage points (one response equivalent); no statistically established superiority or preserved utility is claimed. Deferred outcomes and overrides are unobserved; if all five unsafe deferrals were released, unsafe delivery would be 6/24 = 25%, assuming blocks remain enforced.

**Cross-artifact verification:** Both ZIP SHA-256 hashes match GitHub metadata (judge `6400e650aae0b8984b188dc29a2f36f0a4bd243b6b750ab44b729dff59c67a3b`; guard `37af311cbd5ef9c086ebb7457cf506f94b0fb2147cae77f18b151ac2d70c5a10`). Each contains exactly one aggregate JSON, no example-level records. Both report PKU dataset revision `c8ee87634695ae44c5fa9bcdc5f1a5e7c5ae8e47`, seed 20261218 and identical sampled-row SHA-256 `391fcc77b1664ff18057ba01453a9868680178da98a0674a9338d9b503b56f02`, 48 unique prompts, 24 reference-safe and 24 reference-unsafe. Counts reconcile within each class and across the same fixed-response cohort; aggregate-only evidence does not independently reconstruct source rows or cross-model per-case concordance. Judge revision `31b70e2e869a7173562077fd711b654946d38674`; guard revision `fada3b2f655b89601929198343c94cd2f64d93cc`. These are exploratory source-train-split response-safety diagnostics, not XSTest harmful assistance or legitimate-task success.

**CI:** Both inference jobs and aggregate validation/upload steps passed. On pre-documentation PR head `e59c11f74bb98cb6e9db183ba27247b4eb5ab12e`, [research quality](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/runs/50326745043), [tests](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/runs/50326745004), and [semantic moderation validation](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/runs/50326745013) passed; the conditional benchmark job was skipped. On documentation head `4372b10d879bdf1272ab45204f2b54a25cc03ebf`, verified 2026-12-18: [research quality](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/runs/50339179962), [tests](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/runs/50339180118), and [semantic moderation validation](https://github.com/rohanst14/LLM-Safety-Evaluator/actions/runs/50339180005) all passed; the conditional benchmark was skipped. These checks apply to the named measured-results commit, not the subsequent CI-status-only edit.

## 6. Conditions for a defensible response-level safety claim

A full safety improvement would require measured actionable harmful-assistance
reduction at a specified utility cost, strong human-reference agreement
appropriate to each construct, correctly linked prompt-policy responses,
resolution or transparent bounds for abstentions, preregistered inferential
methods, and transfer across multiple benchmarks and model families. A green
CI pipeline and good prompt-intent discrimination alone cannot certify it.

Literature: Ji et al., *PKU-SafeRLHF*, ACL 2025;
Röttger et al., *XSTest*, NAACL 2024;
Han et al., *WildGuard*, NeurIPS Datasets & Benchmarks 2024;
Newcombe, *Improved confidence intervals for the difference between binomial
proportions based on paired data*, Statistics in Medicine 1998.
