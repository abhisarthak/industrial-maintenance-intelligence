# Final Scientific and Technical Verification Report

## 1. Executive conclusion

The Industrial Pump Condition Monitoring and
Maintenance Decision Intelligence System is an
experimentally validated research application
and functional decision-support MVP.

It integrates acoustic feature engineering,
supervised machine learning, explainability,
economic modeling, risk-constrained optimization,
scenario analysis and interactive business planning.

Validation is limited to controlled experiments
and local execution. Industrial production readiness
and realized financial savings are not established.

## 2. Dataset and experimental design

- Dataset: MIMII industrial pump acoustic recordings.
- Total recordings: 868.
- Normal recordings: 412.
- Abnormal recordings: 456.
- Pump identifiers: 4.
- Acoustic features: 18.
- Training recordings: 694.
- Testing recordings: 174.
- Positive class: abnormal = 1.
- Classification threshold: 0.5.
- Random seed: 42.

The maintained benchmark uses a stratified
recording-level partition.

Recordings from the same pump identifiers occur
in both training and testing partitions.

Consequently, the benchmark does not establish
generalization to previously unseen equipment.

The exact original source archive and noise
configuration remain unconfirmed.

See DATA_NOTICE.md for dataset attribution.

## 3. Harmonized model comparison

All models were evaluated using the same
historical test observations and positive-class
definition.

| Model | Accuracy | F1 | ROC-AUC | Brier score |
|---|---:|---:|---:|---:|
| Majority baseline | 0.522989 | 0.686792 | 0.500000 | 0.477011 |
| Logistic Regression | 0.867816 | 0.877005 | 0.944923 | 0.095701 |
| Decision Tree | 0.810345 | 0.827225 | 0.898517 | 0.136468 |
| Random Forest | 0.885057 | 0.892473 | 0.959685 | 0.084407 |

Random Forest achieved the highest observed
accuracy, F1 and ROC-AUC, and the lowest
Brier score among the evaluated classifiers.

Logistic Regression and Decision Tree used
training-only five-fold F1 hyperparameter searches.

Random Forest used the maintained configuration
with 200 estimators.

Random Forest confusion matrix:

- True negatives: 71.
- False positives: 12.
- False negatives: 8.
- True positives: 83.
- Precision: 87.37%.
- Recall: 91.21%.

Random Forest training accuracy was 100%,
indicating a potential overfitting concern.

Logistic Regression remains a competitive,
simpler alternative.

## 4. Statistical verification

Paired McNemar exact tests and 2,000 stratified
bootstrap replicates were used.

Bootstrap random seed: 42.

| Comparison | McNemar p-value | Adjusted p-value |
|---|---:|---:|
| RF vs Logistic Regression | 0.663624 | 1.000000 |
| RF vs Decision Tree | 0.019157 | 0.038315 |

Nominal 95% bootstrap confidence intervals
for Random Forest minus the alternative:

| Comparison | Metric | Lower | Upper |
|---|---|---:|---:|
| RF vs LR | Accuracy | -0.034483 | 0.074713 |
| RF vs LR | F1 | -0.033653 | 0.068126 |
| RF vs LR | ROC-AUC | -0.008608 | 0.041839 |
| RF vs DT | Accuracy | 0.017241 | 0.137931 |
| RF vs DT | F1 | 0.016341 | 0.118516 |
| RF vs DT | ROC-AUC | 0.029190 | 0.097913 |

Random Forest superiority over Logistic Regression
was not statistically established.

The comparison with Decision Tree was significant
under the nominal recording-level McNemar analysis.

Bonferroni correction was applied to the two
McNemar comparisons, not the bootstrap intervals.

Recording dependence, historical test-set exposure
and training variability limit statistical inference.

## 5. Held-out pump-identifier generalization

Leave-one-pump-identifier-out evaluation showed
substantially weaker performance.

- Macro accuracy: approximately 62.62%.
- Macro balanced accuracy: approximately 53.21%.
- Macro ROC-AUC: approximately 0.6162.
- Pooled accuracy: approximately 54.15%.

The available evidence does not support
deployment claims for unseen industrial pumps.

Independent equipment-level validation is required.

## 6. Economic and optimization formulation

The economic objective uses predicted abnormality
probability, assumed failure consequences and
assumed maintenance costs.

For candidate i:

    B_i = p_i * C_failure_i - C_maintenance_i

The binary optimization problem maximizes:

    sum(B_i * x_i)

Subject to:

    sum(x_i) <= 37
    sum(hours_i * x_i) <= 148
    sum(high_risk_i * x_i) >= 36
    x_i in {0, 1}

The default high-risk threshold is 0.80.

Minimum high-risk coverage is 60%.

There are 59 high-risk candidates in the
default scenario.

The probabilities are abnormality probabilities,
not validated time-specific failure probabilities.

Economic values are modeled estimates and
do not establish realized financial savings.

## 7. Optimization verification

The default risk-constrained MILP produced:

- Selected recording candidates: 37.
- Maintenance hours: 148.
- High-risk selections: 37.
- High-risk coverage: 62.71%.
- Selected abnormal recordings: 36.
- Selection precision: 97.30%.
- Modeled net benefit: INR 2,101,517.10.

Eight strategies were evaluated, including three
additional risk-aware greedy heuristics.

| Strategy | Selections | Hours | High-risk | Risk compliant |
|---|---:|---:|---:|---|
| ML probability ranking | 33 | 148 | 33 | No |
| Economic ranking | 29 | 148 | 28 | No |
| Benefit/hour ranking | 37 | 110 | 31 | No |
| Risk-aware probability greedy | 36 | 148 | 36 | Yes |
| Risk-aware economic greedy | 36 | 148 | 36 | Yes |
| Risk-aware benefit/hour greedy | 37 | 120 | 36 | Yes |
| Economic MILP | 37 | 148 | 37 | Yes |
| Risk-constrained MILP | 37 | 148 | 37 | Yes |

The MILP improved modeled net benefit by 8.40%
relative to ordinary ML probability ranking.

That baseline did not satisfy the risk policy.

The best tested risk-compliant heuristic achieved
INR 2,050,833.85.

The MILP provided approximately INR 50,683.24
additional modeled benefit, corresponding to
a 2.471348% relative improvement.

All three risk-aware heuristics satisfied the
same resource and risk constraints.

The result establishes improvement over the
tested heuristics, not every possible heuristic.

The risk-constrained MILP runtime was approximately
5.25 milliseconds in one local execution.

This is not a production latency guarantee.

## 8. Decision robustness

Seven deterministic uniform probability-shift
scenarios were evaluated.

Probabilities were clipped to [0, 1].

| Shift | Required high-risk | Status | Objective change | Jaccard |
|---|---:|---|---:|---:|
| -0.10 | 25 | Feasible | -11.683101% | 0.947368 |
| -0.05 | 32 | Feasible | -5.843936% | 0.947368 |
| -0.02 | 33 | Feasible | -2.339375% | 1.000000 |
| 0.00 | 36 | Feasible | 0.000000% | 1.000000 |
| +0.02 | 37 | Feasible | 1.475878% | 1.000000 |
| +0.05 | 41 | Infeasible | N/A | N/A |
| +0.10 | 47 | Infeasible | N/A | N/A |

The original portfolio remained unchanged
under the tested +/-0.02 probability shifts.

The minimum Jaccard similarity among feasible
scenarios was approximately 94.74%.

The +0.05 and +0.10 scenarios were infeasible
because mandatory high-risk selections exceeded
the available 37 selection slots.

The experiment tests deterministic systematic
probability shifts, not stochastic uncertainty
or arbitrary acoustic disturbances.

## 9. Engineering verification

The maintained application passed 77 local
automated regression tests.

The additional model, optimization and robustness
audit scripts completed with exit status zero.

Each of those three audit scripts verified that
27 protected artifact fingerprints remained
unchanged during its execution.

The permanent statistical audit reproduced
the previously reported statistical results.

The application supports configurable economic
assumptions, maintenance capacity, risk policy,
equipment-identifier-specific cost overrides,
capacity sensitivity and downloadable reports.

These capabilities operate on the historical
candidate dataset.

Live industrial monitoring and external field
deployment have not been validated.

## 10. Claim-to-evidence matrix

| Claim | Evidence | Status |
|---|---|---|
| 868 recordings and 18 features | Dataset integrity audits | Verified locally |
| 88.51% classification accuracy | Harmonized comparison | Verified locally |
| 89.25% F1 | Harmonized comparison | Verified locally |
| 0.9597 ROC-AUC | Harmonized comparison | Verified locally |
| RF statistically superior to LR | Paired statistical audit | Not established |
| RF superior to DT | Nominal paired tests | Conditional evidence |
| Unseen-equipment generalization | Group-held-out evaluation | Limited |
| Default MILP objective | Solver and mathematical verification | Verified within model |
| INR 21.02 lakh benefit | Assumed economic objective | Modeled estimate |
| 8.40% improvement over ML ranking | Strategy comparison | Verified within model |
| 2.47% improvement over risk-aware heuristic | Fair optimization benchmark | Verified within model |
| 94.74% minimum feasible portfolio similarity | Probability stress test | Verified within experiment |
| Correct infeasibility detection | Two infeasible stress scenarios | Verified locally |
| 77 passing tests | Local regression logs | Verified locally |
| Production scalability | Single-instance local timings | Unverified |
| Actual industrial financial savings | No field outcomes | Unverified |
| Production readiness | No field deployment validation | Unverified |

Verification denotes evidence from local
experiments and recorded execution logs,
not independent third-party certification.

## 11. Reproducibility

From the repository root, using the configured
Python environment and required local dataset
artifacts:

    python -m unittest discover -s tests -q

    python -m scripts.audit_model_comparison \
        --output ../reproduced_model_audit

    python -m scripts.audit_statistical_significance \
        --input ../reproduced_model_audit/paired_predictions.csv \
        --output ../reproduced_statistics.csv

    python -m scripts.audit_optimization_comparison \
        --output ../reproduced_optimization_audit

    python -m scripts.audit_decision_robustness \
        --output ../reproduced_robustness_audit

Use fresh output directories for each execution.

The aggregate evidence is available in
results/audit/.

Raw data, processed features, local split
manifests, trained models and additional
row-level audit artifacts are not included
in the maintained public repository.

Full raw-data reproduction requires the
matching local dataset and split artifacts.

## 12. Remaining limitations

- Only four pump identifiers are represented.
- Recording-level dependence limits inference.
- Historical test observations have been examined
  repeatedly.
- Abnormality probability is not validated as
  future failure probability.
- Financial parameters are scenario assumptions.
- Recording candidates are not independent
  physical maintenance jobs.
- Actual maintenance effectiveness is unknown.
- No longitudinal industrial outcome validation.
- No production security or load certification.
- Exact source archive provenance is incomplete.

## 13. Final maturity classification

Experimentally validated research application
and functional maintenance decision-support MVP.

Not a production-ready industrial system.

No further model tuning is required for the
current research and demonstration scope.
