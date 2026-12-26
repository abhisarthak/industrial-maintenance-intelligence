# Industrial Maintenance Intelligence

**Acoustic pump condition monitoring, explainable machine learning and resource-constrained maintenance optimization**

Machine Learning · Signal Processing · Explainable AI · Operations Research · Decision Intelligence

**Release:** v1.2.1 | Functional decision-support research prototype

Industrial maintenance does not end with identifying an abnormal machine. Maintenance managers must decide which interventions to prioritize, what the economic consequences might be, and how to allocate limited resources while meeting operational risk requirements.

This project develops an end-to-end decision-support system using industrial pump acoustic recordings. It integrates acoustic feature engineering, supervised classification, explainability, economic modeling, mathematical optimization and an interactive Streamlit application.

[Portfolio Case Study](https://abhishek-portfolio-sepia.vercel.app/projects/predictive-maintenance) · [Business User Guide](docs/business-user-guide.md) · [Technical Reference](docs/technical-reference.md) · [Final Verification Report](docs/final-verification-report.md)

![Industrial maintenance intelligence — application overview](docs/images/dashboard-overview.png)

## Results at a Glance

| Indicator | Verified result |
|---|---:|
| Acoustic recordings analyzed | 868 |
| Pump identifiers / acoustic features | 4 / 18 |
| Historical test recordings | 174 |
| Classification accuracy | 88.51% |
| Abnormal-condition F1 / recall | 89.25% / 91.21% |
| ROC-AUC | 0.9597 |
| Default modeled net economic benefit | INR 2,101,517.10 (21.02 lakh) |
| Improvement over best tested risk-compliant heuristic | 2.47% |
| Maintenance capacity utilized | 148/148 hours |
| High-risk candidate coverage | 62.71% |
| Automated tests passed in release verification | 77/77 |

> **Interpretation:** Classification metrics refer to a historical recording-level test set. Economic figures are modeled scenario benefits, not measured or realized industrial savings. The system selects recording-level maintenance candidates, not independently identified physical assets.

## Contents

- [Business Problem and Solution](#1-business-problem-and-solution)
- [End-to-End Workflow and System Architecture](#2-end-to-end-workflow-and-system-architecture)
- [Dataset and Data Validation](#3-dataset-and-data-validation)
- [Acoustic Feature Engineering](#4-acoustic-feature-engineering)
- [Exploratory Data Analysis](#5-exploratory-data-analysis)
- [Preprocessing and Reproducibility](#6-preprocessing-and-reproducibility)
- [Machine Learning and Model Evaluation](#7-machine-learning-and-model-evaluation)
- [Explainable AI](#8-explainable-ai)
- [Risk and Economic Decision Modeling](#9-risk-and-economic-decision-modeling)
- [Maintenance Optimization](#10-maintenance-optimization)
- [Strategy Benchmarking](#11-strategy-benchmarking)
- [Interactive Business Decision-Support Application](#12-interactive-business-decision-support-application)
- [Scientific Verification and Engineering Quality](#13-scientific-verification-and-engineering-quality)
- [Repository Structure](#14-repository-structure)
- [Installation and Execution](#15-installation-and-execution)
- [Limitations and Deployment Considerations](#16-limitations-and-deployment-considerations)
- [Documentation, Evidence and Release History](#17-documentation-evidence-and-release-history)

## 1. Business Problem and Solution

Manufacturing organizations face competing maintenance needs under limited workforce, time and financial resources. A high abnormality score is useful, but does not by itself establish whether an intervention should be selected.

The project addresses four practical questions:

1. **Condition monitoring:** Which acoustic recordings exhibit abnormal operating conditions?
2. **Financial evaluation:** What is the modeled economic consequence of deferring or undertaking an intervention?
3. **Resource allocation:** Which interventions should be prioritized within available maintenance hours and intervention limits?
4. **Risk governance:** Does the recommended plan satisfy the configured minimum coverage of high-risk candidates?

The solution separates three fundamentally different analytical tasks.

| Analytical layer | Question | Method |
|---|---|---|
| Predictive analytics | What condition does the recorded sound indicate? | Acoustic features + Random Forest |
| Diagnostic analytics | What influences the model's output? | TreeSHAP |
| Prescriptive analytics | Which interventions should be selected under the scenario assumptions? | Economic modeling + constrained MILP |

The application allows a maintenance planner to change business assumptions, compare strategies and generate transparent recommendations without having to modify the machine learning or optimization code.

## 2. End-to-End Workflow and System Architecture

The architecture preserves the complete analytical chain from raw acoustic recordings to a manager-operated decision-support application.

```mermaid
flowchart TD
    A["MIMII pump acoustic recordings"] --> B["Raw audio and label validation"]
    B --> C["Acoustic feature extraction"]
    C --> D["Processed dataset: 868 × 18 features"]
    D --> E["EDA and data integrity checks"]
    E --> F["Fingerprint-verified train/test partition"]
    F --> G["Model development and benchmarking"]
    G --> H["Random Forest: abnormal-condition probability"]
    G --> I["Model evaluation and generalization audit"]
    H --> J["TreeSHAP explainability"]
    D --> K["Acoustic severity estimation"]
    H --> L["Risk and economic decision modeling"]
    K --> L
    M["Business inputs: costs, hours, risk policy"] --> L
    L --> N["Maintenance candidate dataset"]
    N --> O["MILP portfolio optimization"]
    N --> P["Alternative maintenance strategies"]
    O --> Q["Feasibility and capacity sensitivity"]
    P --> R["Strategy and KPI comparison"]
    O --> R
    I --> S["Streamlit decision-support dashboard"]
    J --> S
    Q --> S
    R --> S
    S --> T["Recommendations, explanations and CSV/JSON reports"]
```

The maintained analytical pipeline starts from the processed acoustic feature dataset. Raw-audio feature reproduction is verified separately by the acoustic feature audit.

| Stage | Principal output |
|---|---|
| Data ingestion and quality checks | Validated acoustic recording inventory |
| Signal processing | Structured numerical feature dataset |
| Exploratory analysis | Distribution, class and feature relationship assessments |
| Preprocessing | Reproducible, stratified training/test partition |
| Model training and evaluation | Class predictions, scores and evaluation metrics |
| Explainability | Global and local abnormal-class SHAP values |
| Economic modeling | Candidate-level modeled costs, benefits and hours |
| Optimization | Feasible maintenance portfolio |
| Verification | Independent objective, constraint and numerical checks |
| Application | Configurable business decisions and downloadable results |

## 3. Dataset and Data Validation

The project uses a subset of the **MIMII (Malfunctioning Industrial Machine Investigation and Inspection) acoustic dataset**.

The source recordings contain eight audio channels, are sampled at 16 kHz and have a duration of ten seconds.

### Dataset composition

| Pump identifier | Normal | Abnormal | Total |
|---|---:|---:|---:|
| id_00 | 10 | 143 | 153 |
| id_02 | 9 | 111 | 120 |
| id_04 | 254 | 100 | 354 |
| id_06 | 139 | 102 | 241 |
| **Total** | **412** | **456** | **868** |

The unit of observation is an acoustic recording. These four pump identifiers must not be interpreted as 868 distinct physical pumps.

### Data integrity

The workflow checks recording identities, operating-condition labels, missing values, duplicate identifiers, non-finite features and the correspondence between processed feature rows and available raw audio.

The canonical label convention is:

```text
Normal   = 0
Abnormal = 1
```

The label convention and probability-class ordering are explicitly checked by the maintained implementation.

An independent acoustic feature audit reproduced **15,624 of 15,624** historical feature values (868 recordings × 18 features) within the specified numerical tolerances.

See [data validation](src/data_validation.py), [feature audit](src/feature_audit.py) and [dataset notice](DATA_NOTICE.md).

## 4. Acoustic Feature Engineering

Raw audio is transformed into a fixed-length feature vector using Librosa. The feature representation captures signal energy, temporal behavior and the frequency structure of each recording.

```mermaid
flowchart TD
    A["Raw WAV recording"] --> B["Load audio and process signal"]
    B --> C["Energy: RMS"]
    B --> D["Temporal: zero crossing rate"]
    B --> E["Spectral: centroid, bandwidth, roll-off"]
    B --> F["Cepstral: MFCC 1–13"]
    C --> G["18-dimensional acoustic feature vector"]
    D --> G
    E --> G
    F --> G
    G --> H["Structured feature dataset"]
```

### Acoustic feature representation

| Feature | Count | Interpretation |
|---|---:|---|
| Root Mean Square (RMS) | 1 | Signal amplitude and energy |
| Zero Crossing Rate (ZCR) | 1 | Frequency of sign changes in the waveform |
| Spectral centroid | 1 | Weighted center of the frequency spectrum |
| Spectral bandwidth | 1 | Spread of spectral components around the centroid |
| Spectral roll-off | 1 | Frequency below which a specified fraction of spectral magnitude is concentrated |
| Mel-Frequency Cepstral Coefficients (MFCCs) | 13 | Compact representation of spectral shape on the Mel frequency scale |
| **Total** | **18** | Numerical predictors per recording |

For example, the RMS of a signal with samples $a_1,\ldots,a_N$ is

$$
\operatorname{RMS} = \sqrt{\frac{1}{N}\sum_{n=1}^{N}a_n^2}.
$$

MFCCs summarize the log Mel-filterbank spectrum through a cepstral transformation. They capture complementary acoustic information beyond conventional energy and spectral descriptors.

The resulting 868 × 18 feature matrix provides the input to EDA and machine learning. Recording identifiers and labels are associated metadata, not additional acoustic predictors.

Implementation: [src/feature_extraction.py](src/feature_extraction.py).

## 5. Exploratory Data Analysis

Before modeling, the project investigated data quality, variable ranges, distribution shapes, outliers, class representation and correlations between acoustic characteristics.

### Feature distributions

![Exploratory acoustic feature histograms](results/feature_distribution_histogram.png)

Histograms and descriptive statistics help assess differences in scale, skewness and variation across recordings.

### Feature-level variability

![Exploratory feature boxplots](results/feature_boxplot.png)

Boxplots support the investigation of unusual acoustic observations. An unusual feature value is not automatically treated as invalid; it may contain meaningful condition information.

The original exploratory analysis also examined differences between conditions and relationships among spectral and cepstral features. These analyses informed the choice of multivariate classification rather than relying on a single acoustic indicator.

The figures in this section are retained exploratory artifacts, not evidence of the maintained classifier's performance. Consult the canonical label counts above and the verified evaluation below for current results.

## 6. Preprocessing and Reproducibility

The data is separated into 18 numerical predictors and a binary operating-condition target.

| Partition | Recordings |
|---|---:|
| Training | 694 |
| Test | 174 |
| Total | 868 |

The historical stratified recording-level partition is preserved using a fingerprint-verified local split manifest.

```mermaid
flowchart TD
    A["Validated dataset"] --> B["Canonical label encoding"]
    B --> C["Stratified, verified partition"]
    C --> D["Training set: 694"]
    C --> E["Test set: 174"]
    D --> F["Fit model and applicable training-only preprocessing"]
    F --> G["Trained classifier"]
    G --> H["Test predictions and abnormal-class probabilities"]
    E --> H
    H --> I["Classification and probability metrics"]
    H --> J["Explainability and decision modeling"]
```

Scaling was investigated where relevant to scale-sensitive models. For example, standardization transforms a feature as

$$
z = \frac{x-\mu_{\mathrm{train}}}{\sigma_{\mathrm{train}}}.
$$

The historical development investigated SMOTE and hyperparameter search. These are retained as experimentation history, not described as mandatory stages of the maintained Random Forest baseline.

The maintained workflow checks dataset fingerprints, stable identifiers, label semantics and prediction artifacts. Information from the test set should not be used to fit training transformations or select model parameters. Historical threshold exploration did use test data, so the historical benchmark is not equivalent to a fresh, independently reserved threshold-validation experiment.

See [split preparation](src/prepare_split.py), [split validation](src/dataset_split.py) and [reproducibility guide](docs/reproducibility.md).

## 7. Machine Learning and Model Evaluation

### Classification problem

Given a recording's acoustic feature vector, the model predicts whether it corresponds to a normal or abnormal operating condition.

The downstream decision model uses the probability estimate for the abnormal class, $p_i$, rather than only the binary predicted label.

This probability is an abnormal-condition classification output. It is **not** a validated probability of failure over a specified future time horizon.

### Model development and selection

The project explored multiple classification approaches. The extended scientific audit compared four approaches under a harmonized benchmark.

| Model family | Why it was investigated | Main trade-off |
|---|---|---|
| Logistic Regression | Interpretable linear probability baseline | May miss nonlinear acoustic interactions |
| Decision Tree | Nonlinear decision rules and feature interactions | Individual trees can be sensitive to sampling variability |
| Random Forest | Ensemble of trees for nonlinear tabular classification | Greater complexity and need for explainability |

Random Forest produced the strongest observed benchmark performance and is the maintained classifier. Its ability to capture nonlinear interactions, produce class probability estimates and support TreeSHAP makes it suitable for the decision-support architecture.

The extended statistical audit did **not** establish superiority over Logistic Regression. Model selection reflects the observed benchmark and implementation requirements, rather than a claim that Random Forest is universally superior.

Full comparison: [model comparison evidence](results/audit/model_comparison/model_comparison.csv) and [paired statistical results](results/audit/statistical_significance/paired_statistical_results.csv).

### Maintained Random Forest configuration

| Hyperparameter | Value |
|---|---|
| Number of trees | 200 |
| Maximum depth | Unrestricted |
| Maximum features per split | Square root |
| Minimum samples to split | 2 |
| Minimum samples per leaf | 1 |
| Random state | 42 |

The maintained model reproduces the selected baseline. Earlier GridSearchCV and threshold experiments are recorded in the [historical development record](docs/development-history.md), but their superseded numerical outputs are not used as headline results.

### Verified classification performance

| Metric | Historical test result |
|---|---:|
| Accuracy | 88.51% |
| Abnormal precision | 87.37% |
| Abnormal recall | 91.21% |
| Abnormal F1 score | 89.25% |
| ROC-AUC | 0.9597 |
| Brier score | 0.0844 |

### Confusion matrix

| Observed condition | Predicted normal | Predicted abnormal | Total |
|---|---:|---:|---:|
| Normal | 71 | 12 | 83 |
| Abnormal | 8 | 83 | 91 |
| **Total** | **79** | **95** | **174** |

There are 83 true positives, 71 true negatives, 12 false positives and 8 false negatives for the abnormal class.

Precision measures the proportion of abnormal predictions that were correct. Recall measures the proportion of actual abnormal observations detected. F1 combines precision and recall, ROC-AUC measures discrimination across thresholds, and the Brier score evaluates squared probability error.

$$
\mathrm{Precision}=\frac{TP}{TP+FP},\qquad
\mathrm{Recall}=\frac{TP}{TP+FN}
$$

$$
F_1=\frac{2\,\mathrm{Precision}\,\mathrm{Recall}}
{\mathrm{Precision}+\mathrm{Recall}}
$$

Missed abnormal conditions deserve particular attention in maintenance applications, but reducing false negatives can increase false positives. The classifier threshold and the downstream business high-risk threshold are distinct decisions.

### Generalization to unseen pump identifiers

The recording-level split shares the four pump identifiers across the historical data. Leave-One-Pump-Out evaluation tests the more demanding question of transfer to an unseen identifier.

| Metric | Pooled held-out pump-identifier result |
|---|---:|
| Accuracy | 54.15% |
| Balanced accuracy | 52.41% |
| ROC-AUC | 0.6231 |

This reveals weak generalization to unseen equipment identifiers. The strong recording-level score should not be interpreted as proven reliability on new industrial assets.

Evidence: [verified model metrics](results/verified_model_metrics.json), [test predictions](results/verified_test_predictions.csv), [generalization evaluation](docs/generalization-evaluation.md).

## 8. Explainable AI

TreeSHAP explains the Random Forest's abnormal-condition probability by attributing its output to the acoustic input features.

For a recording, the explanation decomposes the model output into a baseline and feature contributions:

$$
p_i = \phi_0 + \sum_{j=1}^{18}\phi_{ij}.
$$

Here $\phi_0$ is the baseline model output and $\phi_{ij}$ is the contribution attributed to feature $j$ for recording $i$.

### Global feature importance

![Verified abnormal-class SHAP feature importance](results/explainability/abnormal_shap_importance.png)

The five leading features by mean absolute SHAP value in the verified technical reference are MFCC_13, MFCC_11, MFCC_8, MFCC_5 and MFCC_7.

### Global distribution of contributions

![Verified abnormal-class SHAP beeswarm](results/explainability/abnormal_shap_beeswarm.png)

The beeswarm view shows how feature values are associated with positive or negative contributions to the modeled abnormal-condition probability across the evaluated recordings.

### Local prediction explanation

![Verified abnormal-class SHAP waterfall](results/explainability/abnormal_shap_waterfall.png)

The waterfall view illustrates how the feature contributions for an individual recording move the prediction away from the reference output.

The implementation verifies additivity against the correct abnormal-class probability. The maximum observed reconstruction error was approximately $8.88\times10^{-16}$.

SHAP explains model behavior; it does not establish physical root cause, fault mechanism or causal effects of individual acoustic features.

Evidence: [SHAP implementation](src/explainability.py), [feature importance data](results/explainability/shap_feature_importance.csv).

## 9. Risk and Economic Decision Modeling

A classification probability alone cannot determine the best maintenance portfolio. A decision must also consider the consequence of an adverse condition, intervention cost and limited maintenance time.

```mermaid
flowchart TD
    A["Abnormal-condition probability"] --> C["Modeled economic exposure"]
    B["Acoustic severity and user-defined costs"] --> C
    B --> D["Maintenance cost and duration"]
    C --> E["Modeled avoided loss minus intervention cost"]
    D --> E
    E --> F["Candidate net benefit and benefit per hour"]
    A --> G["High-risk set from business policy"]
    F --> H["Maintenance decision dataset"]
    G --> H
    D --> H
    H --> I["Constrained portfolio selection"]
```

### Acoustic severity

The severity index is constructed from the Euclidean distance of standardized acoustic features from the candidate-population centroid. With standardized feature vector $\mathbf{z}_i$ and centroid $\bar{\mathbf{z}}$:

$$
d_i=\lVert\mathbf{z}_i-\bar{\mathbf{z}}\rVert_2.
$$

The normalized severity score $s_i$ supplies a scenario-dependent measure of acoustic deviation. It is not a calibrated physical degradation or remaining-life measure.

### Default economic assumptions

| Parameter | Setting |
|---|---:|
| Base modeled failure consequence | INR 50,000 |
| Base maintenance cost | INR 6,000 |
| Maintenance cost severity multiplier | 0.50 |
| Maintenance duration bands | 2, 4, 6 or 8 hours |
| High-risk abnormality threshold | 0.80 |

The economic model constructs candidate-specific costs using

$$
C_{f,i}=50000(1+s_i),
$$

$$
C_{m,i}=6000(1+0.5s_i).
$$

For each modeled intervention, the economic objective coefficient is

$$
B_i=p_iC_{f,i}-C_{m,i}.
$$

Benefit per maintenance hour is $B_i/t_i$, where $t_i$ is modeled intervention duration.

| Symbol | Meaning |
|---|---|
| $p_i$ | Predicted abnormal-condition probability |
| $s_i$ | Normalized acoustic severity |
| $C_{f,i}$ | Assumed consequence |
| $C_{m,i}$ | Assumed intervention cost |
| $t_i$ | Assumed intervention duration |
| $B_i$ | Modeled net economic benefit |

This is a decision-modeling proxy. It uses abnormality probability in an assumed economic consequence model and implicitly treats maintenance as preventing the modeled loss. Neither actual failure probabilities nor intervention efficacy has been validated.

The candidate dataset combines identity, scores, severity, economic values, duration and risk policy information for optimization.

Implementation: [economic model](src/economic_model.py), [economic validation](src/economic_validation.py), [mathematical business model](docs/business-model.md).

## 10. Maintenance Optimization

### Problem formulation

The maintenance planner selects a subset of candidate interventions to maximize modeled net benefit subject to available resources and a minimum high-risk coverage requirement.

Let $x_i=1$ when candidate $i$ is selected, and $0$ otherwise.

The general binary linear optimization model is:

$$
\max_{\mathbf{x}}\ \sum_{i\in I}B_ix_i
$$

subject to:

$$
\sum_{i\in I}x_i\le K
$$

$$
\sum_{i\in I}t_ix_i\le T
$$

$$
\sum_{i\in H}x_i\ge\lceil q|H|\rceil
$$

$$
x_i\in\{0,1\},\qquad H=\{i\in I:p_i\ge\tau\}.
$$

Here $K$ is the maximum number of interventions, $T$ the available maintenance hours, $q$ the minimum high-risk coverage fraction, and $\tau$ the high-risk probability threshold.

### Default scenario and solution

| Decision parameter | Value |
|---|---:|
| Candidate recordings | 174 |
| Maximum interventions, $K$ | 37 |
| Available hours, $T$ | 148 |
| High-risk threshold, $\tau$ | 0.80 |
| High-risk candidates, $|H|$ | 59 |
| Required coverage, $q$ | 60% |
| Required high-risk selections, $\lceil0.60\times59\rceil$ | 36 |

SciPy MILP with the HiGHS solver produces the optimized selection.

| Result | Verified default plan |
|---|---:|
| Selected maintenance candidates | 37 |
| Hours allocated | 148 |
| High-risk candidates selected | 37 / 59 |
| High-risk coverage | 62.71% |
| Observed abnormal recordings selected | 36 / 37 |
| Selection precision | 97.30% |
| Observed abnormality coverage | 36 / 91 = 39.56% |
| Modeled net economic benefit | INR 2,101,517.10 |

High-risk coverage measures coverage of candidates flagged by the model at the business threshold; observed abnormality coverage measures the fraction of actual abnormal test recordings selected. These are different indicators.

The recommendation uses the full available maintenance capacity without violating the configured count or risk constraints. An independent dynamic programming audit reproduced the economic and risk-constrained MILP objective values with zero observed objective difference.

Implementation: [optimization engine](src/optimization.py), [business planner](src/business_planner.py), [verified optimization metrics](results/verified_optimization_metrics.json), [selected portfolio](results/verified_maintenance_portfolio.csv).

## 11. Strategy Benchmarking

The project compares probability-based ranking, economic heuristics and mathematical optimization to evaluate the incremental benefit of constrained decision-making.

### Maintained historical comparison

| Strategy | Selected | Hours | Observed abnormal selected | Modeled net benefit (INR) |
|---|---:|---:|---:|---:|
| ML probability ranking | 33 | 148 | 33 | 1,938,618.58 |
| Economic ranking | 29 | 148 | 29 | 1,772,662.75 |
| Benefit per hour ranking | 37 | 110 | 32 | 1,812,322.86 |
| Economic MILP | 37 | 148 | 36 | 2,101,517.10 |
| Risk-constrained MILP | 37 | 148 | 36 | 2,101,517.10 |

The economic MILP and risk-constrained MILP achieved the same objective in the default historical scenario: imposing the risk requirement did not reduce the optimum in this particular case.

### Fair comparison under identical constraints

The extended audit benchmarks eight strategies, including risk-compliant heuristics.

- **2.47% improvement** in modeled net benefit over the best tested risk-compliant heuristic under identical constraints.
- **8.40% improvement** relative to ordinary ML probability ranking, which does not meet the configured minimum risk coverage.

The 2.47% value is the primary like-for-like comparison. The 8.40% value is a comparison with an infeasible baseline under the imposed risk policy, not a claim of an 8.40% advantage over a feasible alternative.

The objective is aggregate modeled economic value subject to the requirements; it does not separately maximize every evaluation metric.

See [historical strategy comparison](results/verified_strategy_comparison.csv) and [extended optimization comparison](results/audit/optimization_comparison/optimization_comparison.csv).

## 12. Interactive Business Decision-Support Application

The Streamlit application brings together the analytical pipeline and business decision engine in three complementary views.

### Business Planner

![Business recommendations and optimization results](docs/images/business-results.png)

A maintenance manager can:

- Modify global and pump-identifier-specific financial assumptions.
- Configure available maintenance hours and maximum intervention count.
- Specify a high-risk threshold and mandatory minimum coverage.
- Compare alternative maintenance strategies.
- Examine the recommended portfolio and its modeled economic value.
- Investigate infeasible policies and alternative capacity levels.
- Export maintenance recommendations and scenario reports in CSV and JSON.

### Example scenarios

| Scenario parameter | Default | Alternative |
|---|---:|---:|
| Base consequence (INR) | 50,000 | 150,000 |
| Base maintenance cost (INR) | 6,000 | 12,000 |
| Available maintenance hours | 148 | 200 |
| Maximum selections | 37 | 45 |
| High-risk threshold | 80% | 85% |
| Minimum high-risk coverage | 60% | 70% |
| Selected candidates | 37 | 45 |
| Modeled net benefit (INR) | 2,101,517.10 | 8,065,065.15 |

Scenario values change with financial and operational assumptions. The alternative scenario's higher objective is not evidence of a corresponding increase in real business savings.

### Capacity sensitivity and infeasibility

The application investigates how the modeled optimum changes at tested maintenance capacity levels and reports when a requested risk policy cannot be satisfied. For example, a mandatory number of high-risk selections greater than the maximum permitted selections is infeasible irrespective of the economic ranking.

### Historical Results

The historical results view provides verified classification metrics, maintenance strategy comparisons, economic KPIs, candidate information and portfolio exports.

### Machine Learning and Explainability

The explainability view exposes the classifier's performance and SHAP results, making the analytical basis of the recommendations more transparent.

The dashboard consumes the latest successfully published, fingerprint-verified local analytical run when one is available. Otherwise it uses committed reference results. Interactive scenario calculations are evaluated in memory without overwriting the historical benchmarks.

It is an offline research application and does not perform live acoustic inference or execute maintenance work orders.

## 13. Scientific Verification and Engineering Quality

### Verification beyond a single model score

| Verification layer | Evidence |
|---|---|
| Acoustic feature reproducibility | 15,624/15,624 feature values reproduced within tolerance |
| Classification comparison | Four approaches, paired statistical comparisons and confidence intervals |
| Class integrity | Canonical normal/abnormal encoding and explicit probability-column selection |
| Explainability | Abnormal-class SHAP additivity check |
| Generalization | Leave-One-Pump-Out evaluation |
| Economic consistency | Candidate and portfolio calculations verified |
| Optimization | Eight benchmarked strategies; independent dynamic programming objective check |
| Robustness | Seven deterministic probability stress scenarios |
| Constraint behavior | Two stress scenarios correctly identified as infeasible |
| Feasible stress portfolios | Minimum reported portfolio similarity of 94.74% |
| Application and numerical testing | 77/77 automated tests passed in release verification |

The probability stress experiments are deterministic sensitivity checks, not probabilistic uncertainty guarantees for deployment.

### Automated regression and integration tests

| Test group | Passing tests |
|---|---:|
| Analytical pipeline | 13 |
| Dashboard integration | 4 |
| Analytical integrity | 15 |
| Business engine | 29 |
| Numerical risk precision | 6 |
| Interactive business dashboard | 10 |
| **Total** | **77** |

The architecture also includes SHA-256 artifact fingerprints, staged execution, atomic publication, protection of committed reference artifacts and tested failure/corruption recovery.

The isolated v1.2.0 release verification reproduced the five analytical stages in 1.13 seconds of reported stage time (3.301 seconds including subprocess and audit overhead). These timings exclude raw-audio feature extraction and reflect the local test environment, not a production performance guarantee.

See the [final verification report](docs/final-verification-report.md), [engineering verification report](docs/verification-report.md), [robustness evidence](results/audit/decision_robustness/probability_stress_test.csv) and [audit logs](results/audit/logs/).

## 14. Repository Structure

```text
industrial-maintenance-intelligence/
├── config/
│   ├── dataset_metadata.json
│   └── dataset_split_manifest.csv    # generated locally
├── data/                            # local raw/processed data
├── notebooks/
│   ├── 01_End_to_End_Pump_Predictive_Maintenance.ipynb
│   └── app.py
├── src/
│   ├── data_validation.py
│   ├── feature_extraction.py
│   ├── feature_audit.py
│   ├── prepare_split.py
│   ├── dataset_split.py
│   ├── train_model.py
│   ├── prediction_validation.py
│   ├── explainability.py
│   ├── economic_model.py
│   ├── economic_validation.py
│   ├── optimization.py
│   ├── generalization.py
│   ├── pipeline.py
│   ├── publication.py
│   ├── business_config.py
│   ├── business_planner.py
│   ├── business_dashboard.py
│   ├── dashboard_formatting.py
│   ├── sensitivity.py
│   └── sensitivity_dashboard.py
├── scripts/                         # experimental and verification scripts
├── results/
│   ├── explainability/
│   ├── audit/
│   └── verified reference artifacts
├── tests/                           # automated regression/integration tests
├── models/                          # locally trained model artifacts
├── runs/                            # locally published analytical runs
├── docs/
│   ├── images/
│   ├── business-case-study.md
│   ├── business-model.md
│   ├── business-user-guide.md
│   ├── technical-reference.md
│   ├── final-verification-report.md
│   ├── verification-report.md
│   ├── generalization-evaluation.md
│   ├── reproducibility.md
│   └── development-history.md
├── requirements.txt
├── requirements-lock.txt
├── DATA_NOTICE.md
├── CHANGELOG.md
└── README.md
```

### Technology stack

| Layer | Technologies |
|---|---|
| Acoustic analysis | Librosa, SoundFile, NumPy |
| Data analysis | Pandas, NumPy, Matplotlib, Seaborn |
| Machine learning | scikit-learn, Random Forest, Joblib |
| Explainability | SHAP |
| Mathematical optimization | SciPy MILP / HiGHS |
| Decision-support interface | Streamlit |
| Engineering | Python, Git, automated unittest verification, fingerprinted artifacts |

## 15. Installation and Execution

The release was tested locally with Python 3.14.3 on macOS.

```bash
git clone https://github.com/abhisarthak/industrial-maintenance-intelligence.git
cd industrial-maintenance-intelligence

python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The dependency lock file records the tested local environment. Installation on other operating systems has not been independently verified.

### Run the dashboard using committed reference artifacts

```bash
python -m streamlit run notebooks/app.py
```

Open the local URL printed in the terminal. Raw audio is not required to explore the dashboard using the committed historical analytical results.

### Reproduce the analytical pipeline

For analytical regeneration, prepare the original processed feature dataset locally:

```text
data/processed/pump_features.csv
```

The dataset is not distributed in the repository. Follow [DATA_NOTICE.md](DATA_NOTICE.md) and the [reproducibility guide](docs/reproducibility.md) for preparation and verification instructions.

Reconstruct and validate the permanent split:

```bash
python -m src.prepare_split
python -m src.dataset_split
```

Execute and publish a verified analytical run:

```bash
python -m src.publication
```

The low-level command `python -m src.pipeline` writes directly to configured output directories. Prefer the publication workflow for verified, staged runs.

### Run automated verification

After preparing the dataset and regenerating the required artifacts:

```bash
python -m unittest discover -s tests -v
```

## 16. Limitations and Deployment Considerations

The project is a functional research prototype and decision-support MVP, not a production industrial maintenance system.

- The dataset covers four pump identifiers, and maintenance candidates represent recordings rather than independently identified physical assets.
- Recording-level prediction accuracy is not evidence of generalization to a new pump. The held-out pump-identifier evaluation showed weak performance.
- Abnormality probability is not a validated time-to-failure, survival probability or remaining useful life estimate.
- Acoustic severity is statistical deviation, not validated physical degradation.
- Historical test data informed threshold exploration; independent operating-threshold validation is needed.
- Financial consequences, durations and maintenance efficacy assumptions require client-specific validation.
- Economic gains are modeled estimates. No actual industrial savings, client ROI or deployed operational outcomes have been established.
- Sensitivity results apply to tested scenarios and capacity levels.
- The application does not implement live acoustic inference, production scheduling, work-order execution or industrial asset management.

A production implementation would require independent equipment-level validation, prospective monitoring, verified economic and intervention-effectiveness data, plant-system integration, security review and maintenance-engineering approval.

## 17. Documentation, Evidence and Release History

### Business documentation

| Document | Purpose |
|---|---|
| [Business Case Study](docs/business-case-study.md) | Business problem, solution and potential value |
| [Business User Guide](docs/business-user-guide.md) | Application operation and scenario analysis |
| [Mathematical Business Model](docs/business-model.md) | Economic assumptions and decision formulation |

### Technical documentation and evidence

| Resource | Purpose |
|---|---|
| [Technical Reference](docs/technical-reference.md) | Methodology, architecture and implementation |
| [Final Verification Report](docs/final-verification-report.md) | Extended scientific and decision robustness audit |
| [Verification Report](docs/verification-report.md) | Engineering and numerical quality assurance |
| [Generalization Evaluation](docs/generalization-evaluation.md) | Held-out pump-identifier results |
| [Reproducibility Guide](docs/reproducibility.md) | Data preparation and analytical reproduction |
| [Verified results](results/) | Reference metrics, predictions, strategies and explainability |
| [Scientific audit evidence](results/audit/) | Model, statistical, optimization and robustness comparisons |
| [Verification scripts](scripts/) | Reproducible experimental and verification code |
| [Automated tests](tests/) | Regression, integrity and integration assurance |
| [Historical Development](docs/development-history.md) | Original research journey and superseded experiments |
| [Changelog](CHANGELOG.md) | Release history |

The historical notebook and development record are retained for traceability. Historical outputs can contain earlier class-interpretation errors and superseded economic scenarios. The maintained implementation, verified result files and current reports take precedence.

The recorded release history includes v1.0.0, v1.1.0, v1.2.0 and v1.2.1.

### Dataset attribution

MIMII industrial machine sound dataset. See [DATA_NOTICE.md](DATA_NOTICE.md) for source attribution, licensing, data availability and usage considerations.

## Author

**Abhishek Kumar**
M.Tech — Operations Research and Data Analytics
Indian Institute of Technology Kharagpur

Engineering · Machine Learning · Operations Research · Applied AI

[Professional Portfolio](https://abhishek-portfolio-sepia.vercel.app) · [GitHub](https://github.com/abhisarthak) · [LinkedIn](https://www.linkedin.com/in/abhisarthak25/)

Developed through an AI-assisted engineering workflow involving analytical design, implementation, debugging, evaluation and documentation.

---

**From acoustic data to explainable, economically informed maintenance decisions.**
