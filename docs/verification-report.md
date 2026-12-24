# Analytical and Engineering Verification Report

## Release

Version: v1.1.0

Project: Industrial Pump Condition Monitoring and
Maintenance Optimization.

Validation environment: Python 3.14.3 on macOS.

## 1. Dataset and acoustic feature reproducibility

- Raw recordings: 868
- Pump identifiers: 4
- Sampling frequency: 16,000 Hz
- Channels: 8
- Recording duration: 10 seconds
- Encoding: PCM_16
- Acoustic features: 18
- Feature values compared: 15,624
- Matching values within tolerance: 15,624
- Exact numerical matches: 2,310
- Mismatched values: 0
- Maximum absolute difference: 1.52343749846e-05
- Absolute tolerance: 1e-5
- Relative tolerance: 1e-6
- Full audit execution times: 17.22 and 18.20 seconds

The historical feature dataset was not overwritten.
Numerical equivalence within tolerance does not imply
bit-for-bit equality.

## 2. Dataset partition and model integrity

- Training recordings: 694
- Testing recordings: 174
- Recording overlap: zero
- Canonical normal class: 0
- Canonical abnormal class: 1
- Random Forest trees: 200
- Classification threshold: 0.50

The original dataset and permanent split are protected
by SHA-256 fingerprints.

The canonical class migration preserved all 174
historical abnormal-condition probabilities.

## 3. Recording-level classification results

| Metric | Result |
|---|---:|
| Accuracy | 88.5057% |
| Precision | 87.3684% |
| Recall | 91.2088% |
| F1 score | 89.2473% |
| ROC-AUC | 0.959685 |
| Brier score | 0.084407 |
| Log loss | 0.283256 |

Confusion matrix:

| Actual / Predicted | Normal | Abnormal |
|---|---:|---:|
| Normal | 71 | 12 |
| Abnormal | 8 | 83 |

These results describe recording-level performance
for represented pump identifiers.

## 4. SHAP verification

- Explained recordings: 174
- Features per recording: 18
- Total feature attributions: 3,132
- Maximum historical/canonical probability difference: 0
- Maximum base value difference: 0
- Maximum attribution difference: 0
- Maximum additivity error: 8.88e-16

SHAP explains the model's behavior rather than
establishing physical fault causation.

## 5. Economic model verification

Nine derived quantities were independently
reconstructed for each of 174 candidates.

Total derived quantities verified: 1,566.

The audit covered severity, normalized severity,
failure consequence, maintenance cost, duration,
expected loss proxy, net benefit, benefit per hour
and high-risk classification.

All comparisons passed the specified tolerances.

## 6. Independent optimization verification

The MILP objective was independently reproduced
using dynamic programming.

| Metric | Result |
|---|---:|
| Economic optimum (INR) | 2,101,517.097786 |
| Risk-constrained optimum (INR) | 2,101,517.097786 |
| Objective difference | 0 |
| Selected candidates | 37 |
| Maintenance hours | 148 |
| Abnormal selected | 36 |
| Normal selected | 1 |
| High-risk selected | 37 |
| Minimum required high-risk selections | 36 |
| High-risk constraint slack | 1 |
| Improvement over ML ranking | 8.402814% |

All three greedy benchmarks and 14 reported
optimization KPIs were independently verified.

The risk constraint is nonbinding in this scenario.

Financial benefits are hypothetical modeled values,
not realized industrial savings.

## 7. Pipeline equivalence

The corrected analytical pipeline reproduced:

- Six CSV analytical artifacts
- Two JSON analytical artifacts
- All 174 abnormal-condition probabilities

Three SHAP images were checked for existence and
nonzero size, not pixel-level equivalence.

The isolated execution generated 12 required
artifacts, including the trained model.

Existing reference results were preserved.

## 8. Publication and recovery

Verified experiments:

- Successful staged publication
- Preservation of the active run after injected failure
- Failed staging directory cleanup
- Detection of a corrupted published artifact
- Dashboard integration with the active run

Atomic publication provides local filesystem
visibility of completed runs. It is not a
distributed transaction or comprehensive
hardware-failure recovery mechanism.

## 9. Automated regression tests

| Category | Passed |
|---|---:|
| Analytical pipeline | 13 |
| Analytical integrity | 13 |
| Dashboard integration | 4 |
| Publication integrity | 2 |
| Total | 32 |

Latest recorded execution time: 1.311 seconds.

Failures: 0.
Skipped tests: 0.
Dependency conflicts: 0.

Test success rate is not a measurement of
source-code coverage.

## 10. Scientific limitations

Leave-One-Pump-Out evaluation produced:

- Pooled accuracy: 54.15%
- Pooled balanced accuracy: 52.41%
- Pooled ROC-AUC: 0.6231
- Macro-average fold ROC-AUC: 0.6162

The model demonstrates weak generalization to
unseen pump identifiers.

The dataset contains only four pump identifiers,
and maintenance candidates are recordings rather
than independent physical assets.

The project remains an offline research and
decision-support prototype.


## v1.2.0 Business Decision-Support Verification

### Automated Tests

| Test group | Passed |
|---|---:|
| Original regression suite | 32 |
| Business engine | 29 |
| Risk precision | 6 |
| Interactive business dashboard | 10 |
| Total | 77 |

The combined suite completed successfully in 6.543 seconds
in the local release audit.

Python dependency integrity and Git diff checks passed.

### Isolated Analytical Reproduction

The complete five-stage analytical pipeline was executed
using isolated results and model directories.

- Reported analytical stage time: 1.13 seconds.
- Total measured subprocess and audit time: 3.301 seconds.
- Generated artifacts: 12.
- Original protected artifact fingerprints preserved: 41/41.
- CSV reference comparisons passed: 6/6.
- JSON reference comparisons passed: 2/2.
- SHAP images regenerated: 3/3.

The reproduced benchmark retained 37 selected candidates,
148 maintenance hours, 37 high-risk selections and modeled
net benefit of INR 2,101,517.10.

### Business Functional Verification

The automated tests cover financial scenario changes,
pump-specific overrides, infeasible policies, zero capacity,
repeated submissions, sensitivity analysis, serialization
and historical result preservation.

Browser exports were also exercised locally.

### Verification Boundaries

The isolated release reproduction starts from existing
processed acoustic features. The earlier raw-audio feature
audit remains separate.

The regenerated model binary was not independently compared
byte-for-byte. SHAP image checks establish successful
generation, not pixel equality.

These are local research-prototype verification results,
not independent industrial certification.
