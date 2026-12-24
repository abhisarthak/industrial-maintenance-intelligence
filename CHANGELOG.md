# Changelog

## v1.2.0 - Interactive Business Decision Intelligence

### Added

- Configurable financial and operational scenario modeling.
- Pump-identifier-specific cost overrides.
- In-memory business maintenance planning service.
- Dynamic comparison of five maintenance strategies.
- Risk-policy compliance and infeasibility diagnostics.
- Maintenance capacity sensitivity analysis.
- Incremental modeled benefit per added maintenance hour.
- Interactive Business Planner as the default dashboard tab.
- Human-readable INR formatting.
- Maintenance plan, strategy comparison, assumptions and
  sensitivity exports.
- Business case study, user guide and mathematical model.
- Twenty-nine business engine tests.
- Six numerical precision regression tests.
- Ten interactive dashboard tests.

### Fixed

- Floating-point ceiling errors in minimum risk requirements.
- Consistent risk requirement calculation across services.
- Explicit handling of infeasible business recommendations.
- Portable application paths in interactive dashboard tests.
- Separation of applied scenario assumptions from
  unsubmitted widget values.

### Verified

- All 77 automated tests passed in one execution.
- No broken Python dependency requirements.
- All five analytical pipeline stages reproduced.
- Six CSV and two JSON reference artifacts matched.
- Three SHAP images regenerated.
- All 41 protected original artifact fingerprints preserved.
- Default modeled net benefit remained INR 2,101,517.10.
- Default improvement over ML ranking remained 8.40%.
- Interactive scenario and export serialization tests passed.

### Extended Scientific Verification

- Benchmarked four classification approaches.
- Added paired bootstrap confidence intervals and
  McNemar statistical comparisons.
- Compared eight maintenance optimization strategies.
- Verified 2.47% modeled benefit improvement over the
  best tested risk-compliant heuristic.
- Evaluated seven deterministic probability stress scenarios.
- Identified five feasible and two infeasible scenarios.
- Observed minimum portfolio Jaccard similarity of
  94.74% among feasible stress scenarios.
- Re-executed all 77 automated tests successfully.
- Added aggregate experimental evidence and sanitized logs.
- Added the final scientific verification report.
- Simplified the README for business stakeholders while
  preserving the complete technical reference.

### Limitations

- No validated industrial failure probability or savings.
- Weak generalization to unseen pump identifiers.
- Recording-level candidates are not independent assets.
- Scenario sensitivity is not causal evidence.
- Local research prototype; no production deployment claim.


## v1.1.0 - Reproducibility and Analytical Integrity

### Added

- Centralized analytical configuration.
- SHA-256 dataset and split verification.
- Deterministic historical split reconstruction.
- Prediction artifact validation.
- Economic artifact validation.
- Permanent acoustic feature extraction module.
- Sample and full acoustic reproducibility audits.
- Leave-One-Pump-Out generalization evaluation.
- Staged analytical execution and atomic publication.
- Published artifact fingerprint verification.
- Fifteen additional automated integrity tests.
- Verification and reproducibility documentation.

### Fixed

- Unified canonical normal and abnormal class encoding.
- Preserved the historical train-test partition.
- Centralized economic and optimization assumptions.
- Corrected dashboard probability interval boundaries.
- Added handling for undefined percentage improvement.
- Strengthened optimization input validation.
- Removed unnecessary raw-audio dependency from the
  processed-feature analytical pipeline.

### Verified

- All 174 historical test probabilities preserved.
- All 3,132 SHAP attributions preserved.
- All 15,624 acoustic feature values reproduced
  within specified tolerances.
- Independent dynamic programming optimum matched
  the MILP objective.
- All 32 automated regression tests passed.
- Failed publication preserved the active run.
- Corrupted published artifacts were rejected.

### Limitations

- Weak unseen-pump generalization.
- Scenario-based economic parameters.
- No validated time-dependent failure probability.
- No external industrial deployment validation.
- Dataset redistribution permissions remain subject
  to the original dataset terms.

## v1.0.0 - Verified Research Baseline

- Modular machine learning and optimization pipeline.
- Corrected abnormal-condition probability semantics.
- SHAP explanations.
- Economic maintenance prioritization.
- Five-strategy maintenance benchmarking.
- Streamlit decision-support dashboard.
- Seventeen automated regression tests.
