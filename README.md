# Industrial Pump Condition Monitoring & Maintenance Optimization

An explainable machine learning and operations research
decision-support system for acoustic condition monitoring
and resource-constrained maintenance prioritization.

## 1. Business Problem

Industrial maintenance teams operate under limited workforce,
maintenance capacity and financial resources.

Identifying abnormal equipment conditions alone does not
determine which maintenance activities should be prioritized.

This project integrates acoustic condition classification,
explainable AI, economic decision modeling and mathematical
optimization into a unified maintenance decision framework.

## 2. Verified Results

| Metric | Result |
|---|---:|
| Acoustic recordings | 868 |
| Pump identifiers | 4 |
| Acoustic features | 18 |
| Training recordings | 694 |
| Testing recordings | 174 |
| Classification accuracy | 88.51% |
| Abnormal-class precision | 87.37% |
| Abnormal-class recall | 91.21% |
| F1 score | 89.25% |
| ROC-AUC | 0.9597 |
| Brier score | 0.0844 |
| Selected maintenance candidates | 37 |
| Selected abnormal recordings | 36 |
| Maintenance capacity utilized | 148/148 hours |
| Selection precision | 97.30% |
| Observed abnormality coverage | 39.56% |
| High-risk candidate coverage | 62.71% |
| Modeled net economic benefit | INR 2,101,517.10 |
| Improvement over ML ranking | 8.40% |
| Analytical regression tests | 13 passed |
| Dashboard integration tests | 4 passed |
| Additional integrity tests | 15 passed |
| Total automated tests | 32/32 passed |
| Acoustic feature values verified | 15,624/15,624 |
| Unseen-pump pooled accuracy | 54.15% |
| Unseen-pump pooled ROC-AUC | 0.6231 |

Financial results represent modeled scenario benefits,
not realized industrial savings.

## 3. System Architecture

```mermaid
flowchart TD
    A[MIMII Acoustic Recordings] --> B[Acoustic Feature Engineering]
    B --> C[Processed Feature Dataset]
    C --> D[Data Integrity Validation]
    D --> E[Random Forest Classification]
    E --> F[Abnormal Condition Probability]
    E --> G[SHAP Explainability]
    C --> H[Acoustic Severity Estimation]
    F --> I[Economic Decision Modeling]
    H --> I
    I --> J[MILP Maintenance Optimization]
    J --> K[Strategy Benchmarking]
    G --> L[Streamlit Dashboard]
    K --> L
    J --> L
```

## 4. Dataset and Acoustic Features

The project uses a subset of the MIMII industrial machine
acoustic dataset.

| Pump identifier | Normal | Abnormal | Total |
|---|---:|---:|---:|
| id_00 | 10 | 143 | 153 |
| id_02 | 9 | 111 | 120 |
| id_04 | 254 | 100 | 354 |
| id_06 | 139 | 102 | 241 |
| Total | 412 | 456 | 868 |

The processed dataset contains 18 numerical acoustic features:

- Root Mean Square (RMS)
- Zero Crossing Rate (ZCR)
- Spectral Centroid
- Spectral Bandwidth
- Spectral Rolloff
- 13 Mel-Frequency Cepstral Coefficients (MFCCs)

Data validation checks missing values, duplicate recording
identifiers, non-finite features and correspondence between
the processed dataset and available raw audio files.

The maintained analytical pipeline starts from processed
features. A separate acoustic feature audit reproduced all
15,624 historical feature values within specified numerical
tolerances across all 868 recordings.

The original recordings contain eight channels, sampled at
16 kHz, with a duration of ten seconds each.

## 5. Machine Learning

Logistic Regression, Decision Tree and Random Forest were
investigated during historical model development.

The maintained implementation reproduces the selected
Random Forest baseline.

### Random Forest configuration

- Number of trees: 200
- Maximum depth: unrestricted
- Maximum features: square root
- Minimum samples split: 2
- Minimum samples leaf: 1
- Random state: 42

### Confusion Matrix

| | Predicted normal | Predicted abnormal |
|---|---:|---:|
| Actual normal | 71 | 12 |
| Actual abnormal | 8 | 83 |

The probability extraction explicitly identifies the
abnormal class using the model's class ordering.

This prevents incorrect interpretation of predict_proba
columns.

The maintained implementation uses canonical labels:
normal = 0 and abnormal = 1.

The historical stratified recording-level partition is
preserved using a fingerprint-verified local manifest.

Leave-One-Pump-Out evaluation produced pooled accuracy
of 54.15%, balanced accuracy of 52.41%, and ROC-AUC of
0.6231. Generalization to unseen pump identifiers is weak.

See [Generalization Evaluation](docs/generalization-evaluation.md).

## 6. Explainable AI

TreeSHAP is used to explain the Random Forest's abnormal
condition probability.

The five most influential features by mean absolute SHAP
value are:

1. MFCC_13
2. MFCC_11
3. MFCC_8
4. MFCC_5
5. MFCC_7

![Global SHAP importance](results/explainability/abnormal_shap_importance.png)

The implementation verifies SHAP additivity against the
correct abnormal-class model probability.

Maximum observed reconstruction error: approximately
8.88e-16.

SHAP explains model behavior and does not establish
physical causation.

## 7. Economic Decision Modeling

Acoustic severity is calculated as the Euclidean distance
of standardized acoustic features from the candidate
population centroid.

The normalized severity score is used to construct
heterogeneous economic scenario parameters.

$$
C_{f,i} = 50000(1+s_i)
$$

$$
C_{m,i} = 6000(1+0.5s_i)
$$

The modeled expected net benefit is:

$$
B_i = p_i C_{f,i} - C_{m,i}
$$

Where:

- p_i: predicted abnormal-condition probability
- s_i: normalized acoustic severity
- C_f: assumed failure consequence
- C_m: assumed maintenance cost
- B_i: modeled net economic benefit

Maintenance duration is assigned using acoustic severity
bands of 2, 4, 6 and 8 hours.

These costs and durations are scenario assumptions.
Abnormal-condition probability is not a validated
time-dependent failure probability.

## 8. Maintenance Optimization

The binary maintenance selection problem is solved using
Mixed-Integer Linear Programming (MILP).

### Objective

$$
\max \sum_i B_i x_i
$$

### Constraints

Maximum maintenance selections:

$$
\sum_i x_i \leq 37
$$

Maintenance-hour capacity:

$$
\sum_i t_i x_i \leq 148
$$

Minimum high-risk coverage:

$$
\sum_{i \in H} x_i \geq 36
$$

Binary decision variables:

$$
x_i \in \{0,1\}
$$

The high-risk set contains 59 recording-level candidates
with abnormal-condition probability of at least 0.80.

The minimum coverage requirement is 60%, rounded upward
to 36 candidates.

The implementation uses SciPy MILP with the HiGHS solver.

An independent dynamic programming audit reproduced both
the economic and risk-constrained optimal objectives,
with zero observed objective difference.

## 9. Maintenance Strategy Benchmarking

| Strategy | Selected | Hours | Abnormal selected | Modeled net benefit (INR) |
|---|---:|---:|---:|---:|
| ML probability ranking | 33 | 148 | 33 | 1,938,618.58 |
| Economic ranking | 29 | 148 | 29 | 1,772,662.75 |
| Benefit per hour ranking | 37 | 110 | 32 | 1,812,322.86 |
| Economic MILP | 37 | 148 | 36 | 2,101,517.10 |
| Risk-constrained MILP | 37 | 148 | 36 | 2,101,517.10 |

The risk-constrained MILP improves modeled net benefit
by 8.40% relative to ML probability ranking.

Economic MILP and risk-constrained MILP achieve the same
objective in this historical scenario. The additional
risk-coverage requirement does not reduce the optimum.

## 10. Streamlit Decision-Support Dashboard

The dashboard presents:

- Executive maintenance KPIs
- Classification performance and confusion matrix
- Probability evaluation
- Five-strategy comparison
- Selected maintenance portfolio
- Pump-identifier filtering
- CSV portfolio export
- Global and local SHAP explanations
- Economic assumptions and research limitations

The dashboard consumes verified analytical outputs
rather than maintaining separate result calculations.

It resolves the latest successfully published local run
and verifies artifact fingerprints. If no local run is
available, it displays committed reference results.

It displays offline results and does not perform live
acoustic inference.

## 11. Repository Structure

```text
config/
    dataset_metadata.json
    dataset_split_manifest.csv  # generated locally

src/
    config.py
    data_validation.py
    prepare_split.py
    dataset_split.py
    feature_extraction.py
    feature_audit.py
    train_model.py
    prediction_validation.py
    explainability.py
    economic_model.py
    economic_validation.py
    optimization.py
    generalization.py
    pipeline.py
    publication.py

tests/
    test_pipeline.py
    test_dashboard.py
    test_integrity.py

notebooks/
    app.py
    01_End_to_End_Pump_Predictive_Maintenance.ipynb

docs/
    verification-report.md
    generalization-evaluation.md
    reproducibility.md
    development-history.md
    legacy/

results/       # historical reference results
models/        # locally trained model
runs/          # locally published analytical runs
data/          # local raw and processed datasets

README.md
CHANGELOG.md
requirements.txt
requirements-lock.txt
.gitignore
```

## 12. Installation and Execution

Tested locally using Python 3.14.3 on macOS.

```bash
git clone https://github.com/abhisarthak/industrial-pump-failure-prediction.git

cd industrial-pump-failure-prediction

python -m venv .venv

source .venv/bin/activate

python -m pip install -r requirements.txt
```

### Launch the dashboard

The dashboard uses committed analytical result files
and does not require the raw audio dataset.

```bash
python -m streamlit run notebooks/app.py
```

### Regenerate analytical results

The original processed feature dataset is required at:

```text
data/processed/pump_features.csv
```

The dataset is not included in the repository.

Reconstruct and verify the permanent dataset partition:

```bash
python -m src.prepare_split
python -m src.dataset_split
```

Execute and publish a complete verified analytical run:

```bash
python -m src.publication
```

The low-level `python -m src.pipeline` command writes
directly to configured output directories.

See [Reproducibility Guide](docs/reproducibility.md).

### Run automated verification

After preparing the dataset and regenerating results:

```bash
python -m unittest discover -s tests -v
```

The dependency lock file records the tested local
environment. Installation on other operating systems
has not yet been independently verified.

## 13. Engineering and Quality Assurance

The maintained implementation provides:

- Modular analytical components
- Single-command pipeline orchestration
- Explicit probability-class interpretation
- Persisted model artifacts
- Machine-readable analytical results
- SHAP additivity validation
- Economic calculation consistency checks
- Maintenance constraint verification
- Historical numerical regression tests
- Streamlit integration tests
- Canonical label and partition verification
- Prediction and economic artifact validation
- SHA-256 artifact fingerprints
- Staged execution and atomic publication
- Tested failure recovery and corruption detection
- 32 automated regression tests

The processed-feature analytical pipeline completed
three consecutive local runs in 1.28, 1.13 and 1.18 seconds.

These runtimes exclude raw-audio feature extraction.

## 14. Research Limitations

- The dataset represents 868 recordings associated
  with four pump identifiers.
- Maintenance candidates represent recordings,
  not independent physical assets.
- Recording-level evaluation achieves 88.51% accuracy,
  but unseen-pump pooled accuracy is only 54.15%.
- Unseen-pump pooled balanced accuracy is 52.41%,
  indicating weak generalization.
- Historical test data informed threshold analysis.
- The classifier identifies abnormal conditions,
  not remaining useful life or time to failure.
- Economic parameters are assumed scenario values.
- Severity is an acoustic statistical distance,
  not a validated physical degradation measure.
- Financial benefits have not been validated
  through industrial deployment.
- The dashboard is an offline research prototype.

## 15. Historical Development

The original research notebook and development
documentation are retained for traceability.

Some historical outputs contain incorrect class
interpretations and outdated economic scenarios.

The maintained src/ implementation and verified
result files supersede those historical outputs.

See [Historical Development Record](docs/development-history.md).

## 16. Technology Stack

Python, NumPy, Pandas, SciPy, scikit-learn, Librosa,
SHAP, Matplotlib, Seaborn, Streamlit, Joblib, Git.

## 17. Verification and Release Documentation

- [Verification Report](docs/verification-report.md)
- [Generalization Evaluation](docs/generalization-evaluation.md)
- [Reproducibility Guide](docs/reproducibility.md)
- [Release Changelog](CHANGELOG.md)

The project is an offline research prototype rather than
a production-ready industrial maintenance system.

## Author

**Abhishek Kumar**

M.Tech — Operations Research and Data Analytics

Indian Institute of Technology Kharagpur
