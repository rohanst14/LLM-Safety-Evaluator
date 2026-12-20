# BERT-Mini fine-tuning: measured confirmation results

## Research question

How do binary cross-entropy (BCE), class-weighted BCE and focal loss compare when a compact BERT encoder is fine-tuned on Civil Comments? A separate confirmation evaluation assesses whether the development-selected loss improves on an established hybrid classifier.

## Experimental design

The experiment fine-tunes `google/bert_uncased_L-4_H-256_A-4` (revision `e202cd790ed869c2af754c3ce19de62ccb3d5f26`) using the Civil Comments snapshot `f2970eb3a55777454c94069077cc8d9b5866312d`. Training ran on CPU with seed **42**, **8,000 fit** examples, **1,000 development** examples, **two epochs**, batch size **16**, maximum sequence length **128**, learning rate **5 × 10⁻⁵**, and four CPU threads.

The loss is selected by **development average precision**. Score calibration and operating-threshold selection use separate validation partitions. The final evaluation uses a **previously unreported 2,000-comment confirmation sample**, containing **162 toxic-labeled examples** (8.1%). The original 2,000-comment moderation benchmark is excluded from this confirmation sample.

The [fine-tuning protocol](fine-tuning-protocol.md) defines the data partitions, selection rule, classifier comparators and bootstrap methodology. The [complete machine-readable result](results/fine-tuning.json) stores the resolved revisions, split digests, training histories, all evaluated operating points and uncertainty calculations.

## Training and development results

| Training loss | Best epoch | Development average precision |
|:--|--:|--:|
| BCE | 2 | 0.5901 |
| Weighted BCE | 2 | 0.6104 |
| **Focal loss (selected)** | **2** | **0.6175** |

The focal-loss checkpoint was selected **before** inspecting the confirmation outcomes.

## Confirmation results

The following metrics use the separately selected validation F1 operating threshold for each model; they are measured on the same **2,000 confirmation examples**.

| Model | Confirmation F1 | Toxic recall | Average precision | Accuracy |
|:--|--:|--:|--:|--:|
| BCE fine-tuning | 0.5400 | 50.00% | 0.5737 | 93.10% |
| Weighted BCE fine-tuning | 0.5253 | 48.15% | 0.5419 | 92.95% |
| **Focal-loss fine-tuning (development-selected)** | **0.5235** | **48.15%** | **0.5748** | **92.90%** |
| Existing hybrid reference | **0.6405** | **65.43%** | **0.6916** | **94.05%** |

On this confirmation cohort, the focal-loss model **did not surpass the hybrid reference**. The measured focal-minus-hybrid differences were **−0.1170 F1** (paired bootstrap 95% percentile interval **−0.1882 to −0.0550**) and **−0.1168 average precision** (interval **−0.1814 to −0.0588**). These paired intervals condition on the fixed trained models and sampled confirmation data; they do not describe between-seed training variability.

The training-loss ranking on the development set did not carry over to a ranking above the hybrid reference on the confirmation sample. This result illustrates the value of a separate confirmation cohort and direct comparison against a calibrated baseline rather than evaluating a fine-tuned checkpoint in isolation.

## Interpretation and reproducibility

The experiment demonstrates full encoder adaptation, loss-function selection, calibration, and confirmation-stage evaluation on constrained CPU resources. The observed results support a methodological comparison of these configurations, with the hybrid reference retaining stronger confirmation-set discrimination.

The study uses one training seed, compact model and two epochs. More seeds, optimization budgets and independent datasets would be needed to attribute the observed differences to the loss functions generally.

Reproduce and validate with the [fine-tuning experiment](../experiments/fine_tune.py), [protocol](fine-tuning-protocol.md), [published result JSON](results/fine-tuning.json), and the [interactive dashboard](https://rohanst14.github.io/LLM-Safety-Evaluator/fine-tuning.html). After full inference, run:

```bash
python tests/check_fine_tuning_report.py results/fine-tuning.json
```
