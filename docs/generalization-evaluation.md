# Unseen-Pump Generalization Evaluation

## Objective

Determine whether the Random Forest can generalize
to recordings associated with pump identifiers
excluded from model training.

## Methodology

Leave-One-Group-Out cross-validation was performed
using Pump_ID as the grouping variable.

The original Random Forest hyperparameters and
classification threshold of 0.50 were retained.

Each of the 868 recordings was evaluated exactly
once by a model trained without its pump group.

Pump-group overlap: zero.

## Fold-level results

| Held-out pump | Test size | Accuracy | Balanced accuracy | ROC-AUC |
|---|---:|---:|---:|---:|
| id_00 | 153 | 79.74% | 61.26% | 0.738112 |
| id_02 | 120 | 89.17% | 53.30% | 0.552052 |
| id_04 | 354 | 39.27% | 48.28% | 0.571024 |
| id_06 | 241 | 42.32% | 50.00% | 0.603541 |

## Comparison of evaluation protocols

| Metric | Recording-level | LOPO pooled |
|---|---:|---:|
| Accuracy | 88.51% | 54.15% |
| Precision | 87.37% | 53.96% |
| Recall | 91.21% | 86.62% |
| F1 score | 89.25% | 66.50% |
| ROC-AUC | 0.9597 | 0.6231 |

Macro-average fold ROC-AUC: 0.616182.

## Pooled confusion matrix

| Actual / Predicted | Normal | Abnormal |
|---|---:|---:|
| Normal | 75 | 337 |
| Abnormal | 61 | 395 |

Specificity: 18.20%.
False positive rate: 81.80%.

## Interpretation

The recording-level evaluation substantially
overstates performance expected on unseen pump
identifiers.

High recall alone does not establish reliable
generalization because the false positive rate
is also high.

For id_06, all recordings were classified as
abnormal at the selected threshold.

Class imbalance and pump-specific acoustic
characteristics may contribute to the observed
performance degradation. Their individual
causal contributions have not been isolated.

## Operational implications

Applying the model to unseen equipment without
validation could result in unnecessary maintenance
interventions.

The existing model is retained as a reproducible
research baseline rather than a universal
industrial fault detector.

Future work should investigate additional pump
groups, group-aware model selection, domain
adaptation, probability calibration and external
industrial validation.

## Reproduction

Run from the repository root:

    python -m src.generalization

This evaluation does not overwrite the
maintained analytical artifacts.
