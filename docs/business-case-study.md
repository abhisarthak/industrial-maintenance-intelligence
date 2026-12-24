# Business Case Study

## Industrial Pump Maintenance Decision Intelligence

### Executive Summary

Industrial maintenance teams must decide which equipment
conditions deserve intervention when workforce, time and
financial resources are limited.

A classification model alone cannot solve this allocation
problem. This project combines acoustic condition monitoring,
explainable machine learning, financial scenario modeling
and constrained optimization into a decision-support system.

Under the default research scenario, the optimized portfolio
achieves INR 2,101,517.10 in modeled net benefit, an 8.40%
improvement over probability-based maintenance ranking.

### Business Problem

Maintenance managers face competing objectives:

- Reduce exposure to abnormal equipment conditions.
- Allocate limited maintenance resources.
- Avoid unnecessary interventions.
- Prioritize high-consequence conditions.
- Comply with mandatory risk policies.

The decision is which candidate interventions to select,
not simply which recordings receive abnormal classifications.

### Data and Analytical Approach

The MIMII subset contains 868 acoustic recordings associated
with four pump identifiers. Eighteen acoustic features are
used to reproduce a Random Forest classifier.

The historical recording-level evaluation uses 694 training
and 174 testing recordings.

| Metric | Result |
|---|---:|
| Accuracy | 88.51% |
| Precision | 87.37% |
| Recall | 91.21% |
| F1 score | 89.25% |
| ROC-AUC | 0.9597 |

SHAP explanations identify features contributing to
model predictions. They do not establish physical causes.

### Decision Framework

1. Estimate abnormal-condition probabilities.
2. Calculate statistical acoustic severity.
3. Apply financial and maintenance-duration assumptions.
4. Construct candidate-level modeled net benefits.
5. Optimize maintenance selections using binary MILP.
6. Compare alternative decision strategies.
7. Evaluate capacity sensitivity.
8. Present recommendations and export decision reports.

### Default Business Scenario

| Input | Value |
|---|---:|
| Base failure consequence | INR 50,000 |
| Base maintenance cost | INR 6,000 |
| Maintenance capacity | 148 hours |
| Maximum selections | 37 |
| High-risk threshold | 80% |
| Required high-risk coverage | 60% |

There are 59 high-risk recording-level candidates, requiring
at least 36 high-risk selections.

### Quantified Results

| Strategy | Modeled net benefit (INR) |
|---|---:|
| ML probability ranking | 1,938,618.58 |
| Economic ranking | 1,772,662.75 |
| Benefit per hour ranking | 1,812,322.86 |
| Economic MILP | 2,101,517.10 |
| Risk-constrained MILP | 2,101,517.10 |

The recommended portfolio selects 37 candidates, consumes
148 hours and includes 37 high-risk candidates.

Of the selected recordings, 36 have observed abnormal labels.

The modeled incremental benefit over ML ranking is
INR 162,898.52, approximately 8.40%.

The default risk requirement does not reduce the economic
optimum. This relationship can change under alternative
financial and operational assumptions.

### Capacity Planning

The sensitivity engine evaluates the optimized objective
at multiple maintenance-hour limits while holding other
scenario assumptions fixed.

It reports feasible and infeasible scenarios, resource
utilization, incremental benefit and modeled benefit per
added hour.

Management can use this information to assess whether
additional maintenance capacity deserves further investigation.

Incremental modeled benefit is not a guaranteed return on
additional staffing or a continuous LP shadow price.

### Business Deliverables

- Interactive maintenance planning dashboard.
- Recommended maintenance candidate portfolio.
- Five-strategy comparison.
- Applied scenario assumptions.
- Capacity sensitivity report.
- Historical ML performance and SHAP explanations.

### Engineering Evidence

The release includes 77 passing automated tests, an isolated
end-to-end analytical reproduction and preservation of 41
original artifact fingerprints.

### Limitations and Deployment Requirements

This is a research prototype, not an operational industrial
maintenance system.

The 174 test candidates are recordings, not 174 physical
pumps. The classifier estimates abnormal-condition scores,
not validated failure probabilities over a defined horizon.

Unseen-pump pooled accuracy is 54.15%, with balanced
accuracy of 52.41%. Generalization is weak.

The economic objective uses assumed costs and implicitly
assumes maintenance prevents the modeled loss.

A real deployment would require asset-level validation,
maintenance histories, failure outcomes, calibrated risk,
validated maintenance efficacy and actual cost information.

### Conclusion

The project's contribution is the integration of predictive
analytics with economic and operational decision-making.

It demonstrates how analytical outputs can be transformed
into transparent, constrained and configurable business
recommendations without claiming realized industrial savings.
