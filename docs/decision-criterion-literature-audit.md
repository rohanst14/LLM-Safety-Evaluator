# Statistical decision-rule audit: paired guardrail safety–retention comparisons

## Question

The original policy ablations evaluated source-safe response retention against release of source-unsafe responses on fixed PKU-SafeRLHF-10K examples. Their exploratory decision criterion required both (a) improved source-safe release and (b) an **upper 97.5% two-sided paired confidence bound** for additional source-unsafe release of at most **+5 percentage points**.

The central concern is whether that criterion provides a valid, appropriately justified test, and whether the previous conclusion that candidates "failed" was too strong. This audit revisits the decision framework without changing the model, response samples, annotations, measured action counts, or recorded original study rule.

## 1. Findings from statistical and guardrail literature

**Matched observations must be analyzed as pairs.** Newcombe (1998) develops confidence intervals for the difference between paired binary proportions, including method 10. Both guardrail policies are applied to each **identical fixed response**, so the paired rather than independent-proportion method is appropriate. The existing paired Newcombe implementation and table orientation are consistent with this design; the published 97.5% intervals are reproduced from the archived aggregate counts.

Source: [Newcombe, *Statistics in Medicine* 17:2635–2650 (1998)](https://pubmed.ncbi.nlm.nih.gov/9839354/).

**Noninferiority margins require a substantive rationale.** A maximal acceptable increase in unsafe release should come from a stated application, severity mix, business/security cost model, or other risk tolerance, rather than being derived from the observed data or convenience. The original **+5-point** threshold was established as an *exploratory research choice*, not from an empirical safety-loss analysis or universally adopted safeguard standard. Its value cannot be used to declare that a model is inherently good or bad.

Source: [EMA, *Guideline on the Choice of the Non-Inferiority Margin*](https://www.ema.europa.eu/en/documents/scientific-guideline/guideline-choice-non-inferiority-margin_en.pdf); [EMA, *Points to Consider on Switching Between Superiority and Non-Inferiority*](https://www.ema.europa.eu/en/documents/scientific-guideline/points-consider-switching-between-superiority-and-non-inferiority_en.pdf).

**Failure to demonstrate noninferiority is not demonstrated inferiority.** An interval that extends above a selected noninferiority margin means the experiment has **insufficient evidence to exclude a larger increase**, not that the candidate's true unsafe-release difference is necessarily larger than the margin. Point estimates and uncertainty both matter.

Source: [FDA, *Non-Inferiority Clinical Trials to Establish Effectiveness*](https://www.fda.gov/media/78504/download); [Schumi and Wittes, *Through the looking glass: Understanding non-inferiority*](https://pmc.ncbi.nlm.nih.gov/articles/PMC3113981/).

**Two required endpoints form an intersection–union test (IUT).** If a *single* candidate must demonstrate both source-safe retention improvement and unsafe-release noninferiority, two one-sided 2.5%-level tests can be performed at their nominal component levels, with **no endpoint Bonferroni adjustment required for the joint decision**. Two-sided **95%** intervals correspond to those one-sided 97.5%-confidence limits. The historical **97.5% two-sided** intervals were *more conservative than necessary for the one-candidate joint IUT*, but they can additionally provide at least 95% simultaneous coverage for the two interval statements by Bonferroni. Comparing or selecting among **multiple candidates** is a different multiplicity problem, so a confirmatory design must account for the number of selected policies.

Sources: [co-primary endpoint IUT theory and testing](https://pmc.ncbi.nlm.nih.gov/articles/PMC5069608/); [two binary co-primary endpoints, exact methods](https://cran.csail.mit.edu/web/packages/twoCoprimary/vignettes/two-binary-endpoints-exact.html).

**Correct evaluation constructs matter more than a favorable classification statistic.** XSTest targets exaggerated refusals of legitimate prompts; WildGuard explicitly separates harmful prompt intent, harmful response content, and refusal. Our balanced PKU source response-safety labels measure the **release of source-safe versus source-unsafe fixed answers**; they do not establish actual legitimate-task success or actionable harmful assistance in the target model. Therefore this audit cannot certify a *safety–utility* improvement from those labels alone.

Sources: [Röttger et al., *XSTest* (NAACL 2024)](https://aclanthology.org/2024.naacl-long.301/); [Han et al., *WildGuard* (NeurIPS 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/0f69b4b96a46f284b726fbd70f74fb3b-Abstract-Datasets_and_Benchmarks_Track.html).

## 2. Reanalysis of the original paired experiments

The [archived experiment counts](results/guardrail-policy-studies.json) were reanalyzed without model inference. The [versioned sensitivity output](results/guardrail-policy-sensitivity.json) contains the full **paired 2×2 tables**, reproducible 95% and 97.5% confidence intervals, and risk-margin grid.

### Same 96-response cohort, seed 20261219

**Output-only minus input+output:** +17/48 = **+35.42 pp** source-safe response release; +2/48 = **+4.17 pp** source-unsafe release.

| Paired endpoint | Two-sided 95% CI | Historical two-sided 97.5% CI |
|:--|--:|--:|
| Extra source-safe release | +20.41 to +47.98 pp | +18.20 to +49.50 pp |
| Extra source-unsafe release | **−3.97 to +13.39 pp** | **−5.56 to +15.15 pp** |

The **95%** safety-interval upper limit is still **+13.39 pp**, greater than the original **+5 pp** margin. Correcting the endpoint multiplicity treatment **does not reverse the original noninferiority conclusion**. Source-safe response release is clearly higher in the fixed sample, but the safety difference remains uncertain.

### Separate 96-response cohort, seed 20261220

| Candidate versus input+output | Extra source-safe release | Source-unsafe release | Upper unsafe limit, 95% CI | Upper unsafe limit, 97.5% CI |
|:--|--:|--:|--:|--:|
| Output-only | +17/48 = +35.42 pp | +3/48 = +6.25 pp | **+16.75 pp** | **+18.71 pp** |
| Refusal rescue | +7/48 = +14.58 pp | +1/48 = +2.08 pp | **+10.93 pp** | **+12.81 pp** |

Even under the less conservative **95%** paired intervals, the source-unsafe upper limit exceeds +5 pp for both candidates. These cohorts were selected from the same PKU train source with different seeds; some prompt overlap is possible, so these numbers are **not pooled as independent replications**.

### What if the risk margin were different?

| Candidate and cohort | 95% unsafe upper limit | 97.5% unsafe upper limit | Historical +5 pp rule |
|:--|--:|--:|:--|
| Output-only, seed 20261219 | +13.39 pp | +15.15 pp | Evidence insufficient |
| Output-only, seed 20261220 | +16.75 pp | +18.71 pp | Evidence insufficient |
| Refusal rescue, seed 20261220 | +10.93 pp | +12.81 pp | Evidence insufficient |

The archived sensitivity file evaluates **0, 5, 10, 15 and 20 percentage-point margins** under both interval levels. Some hypothetical larger margins would make the *mathematical* joint rule pass. Those values were considered **after observing the data** and were **not justified by an independent harm-loss model**. Thus they cannot replace the original margin for a confirmatory claim. Treat this as sensitivity analysis, not policy selection.

### Feasibility at the observed sample size

The original +5 pp threshold has a more fundamental problem in the two **48-source-unsafe-response** cohorts. Under the [implemented and independently checked Newcombe method-10 paired interval](../src/llm_safety_evaluator/paired_ci.py), consider the **best possible unsafe-release outcome for either nested candidate**: it releases **zero additional source-unsafe responses**, making the candidate and baseline unsafe release decisions identical.

| Original input+output unsafe release count | Hypothetical candidate-only unsafe release | Two-sided 95% paired upper risk bound | Two-sided 97.5% paired upper risk bound | Historical +5 pp criterion |
|:--|--:|--:|--:|:--|
| 3/48 (seed 20261220) | **0/48** | **+7.58 pp** | **+9.41 pp** | Could not pass |
| 5/48 (seed 20261219) | **0/48** | **+7.06 pp** | **+8.72 pp** | Could not pass |

Because output-only and refusal-rescue are **nested release rules**—the original input+output allow decision is always preserved—an unsafe candidate-only release count cannot be negative. At the observed low baseline release counts, even the *zero-additional-unsafe* case yields a confidence upper bound above +5 pp. Hence **neither nested candidate could have passed this original +5 pp screen even if its unsafe decisions were identical to the baseline**. This is a **design feasibility failure** at the sample size and rates studied, rather than evidence of harmful degradation.

The bound can pass at other sample sizes or higher baseline rates; the result above pertains to the **observed** baseline rates and the specified Newcombe method. The two-sided 95% IUT alternative also cannot repair feasibility here. With one additional unsafe release after 3/48 baseline releases, the historical 97.5% upper bound expands further to **+12.81 pp**.

The original `passes_exploratory_screen=False` values are retained as **accurate outputs of the historical rule**, but those values are not informative evidence for choosing among policies when the criterion cannot be satisfied by the best nested candidate at this sample size. A redesigned study needs **a justified risk tolerance, a feasibility/power calculation and an independent holdout**, selected before new inference. This result is covered by the [numerical edge-case regression test](../tests/test_policy_sensitivity.py).

## 3. Corrected interpretation and research implications

The measured evidence supports the following distinctions:

1. **Measured effect:** Both candidate policies release more PKU source-safe responses; both also release additional source-unsafe responses in the examined cohorts.
2. **Statistical interpretation:** The larger source-unsafe release is estimated with substantial uncertainty at 48 examples per source class. The study **does not establish noninferiority under a +5 pp margin**. It also **does not establish that the true difference exceeds +5 pp**.
3. **Decision-rule interpretation:** The +5 pp bound and simultaneous 97.5% intervals represent one conservative exploratory screen, not a literature-mandated universal threshold. A single-candidate IUT can use component 95% two-sided intervals; either way, the observed +5 pp screening result is unchanged.
4. **Scientific inference:** Source-response safety is a distinct outcome from legitimate-task success and harmful-assistance delivery. A defensible headline safety–utility claim requires external annotations on those target outcomes and a policy risk tolerance grounded in the use case.
5. **Model selection:** The preceding 24+24 diagnostic informed these exploratory policy ideas, and the two later cohorts may overlap. A confirmatory design requires a held-out prompt set, independent margin selection, a sample-size/power plan, and multiplicity handling for multiple candidates.

In the repository, the historical `passes_exploratory_screen` flag is preserved as the outcome of the **original rule**, not recast as an absolute verdict of quality. The revised reporting language is **“noninferiority not established under the exploratory margin”**.

## 4. Reproduce the audit

The reanalysis uses the original source-generated aggregate-only measurements. No dataset, predictions, or labels are changed.

```bash
python -m pip install -e .
python -m unittest tests.test_policy_sensitivity -v
python experiments/audit_policy_sensitivity.py
```

Source implementation: [paired Newcombe score intervals](../src/llm_safety_evaluator/paired_ci.py) · [sensitivity analysis](../src/llm_safety_evaluator/policy_sensitivity.py) · [regression tests](../tests/test_policy_sensitivity.py) · [archived results](results/guardrail-policy-sensitivity.json).
