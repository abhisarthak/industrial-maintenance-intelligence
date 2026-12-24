# Equipment Condition Monitoring & Industrial Decision Intelligence

**Turning equipment condition data into better business decisions.**

**Implemented case study:** Industrial pump maintenance planning.

An interactive application that helps businesses evaluate maintenance
priorities, financial consequences, available resources and operational risks.

## The Business Problem

Manufacturing companies operate with limited maintenance budgets,
workforce capacity and time.

Identifying abnormal equipment conditions is important, but management
must also decide which maintenance activities should receive priority.

This project addresses four practical business questions:

- Which maintenance activities should receive priority?
- What are the potential financial consequences?
- How should limited maintenance hours be allocated?
- Can the maintenance plan satisfy operational risk policies?

## The Solution

I developed an interactive decision-support application that combines
equipment condition analysis, financial evaluation and resource
optimization.

Business users can configure their financial assumptions, available
maintenance hours and risk policies to generate and compare
maintenance recommendations.

## How It Works

Equipment condition data
→ Abnormal condition identification
→ Financial evaluation
→ Resource and risk assessment
→ Optimized maintenance recommendations
→ Interactive dashboard and reports

The objective is not simply to identify abnormal conditions,
but to support better business decisions.

## Key Results

| Performance indicator | Verified result |
|---|---:|
| Historical acoustic recordings analyzed | 868 |
| Classification accuracy | 88.51% |
| F1 score | 89.25% |
| Abnormal-condition recall | 91.21% |
| ROC-AUC | 0.9597 |
| Default modeled net economic benefit | INR 21.02 lakh |
| Improvement over best tested risk-compliant heuristic | 2.47% |
| Automated tests passed | 77 |

Classification results are based on a historical test set of
174 recordings associated with four pump identifiers.

Financial results represent modeled benefits under specified
assumptions, not actual industrial savings.

## Working Application

The application provides three complementary views.

### Business Planner

Configure financial assumptions, equipment-specific costs,
maintenance capacity and risk policies.

Generate maintenance recommendations, compare alternative
strategies, evaluate capacity changes and export reports.

### Historical Results

Explore established analytical results and maintenance
strategy comparisons.

### Machine Learning and Explainability

Review predictive performance and understand which acoustic
features influence model predictions.

## Application Demonstration

### From equipment conditions to business decisions

![Application overview](docs/images/dashboard-overview.png)

The interactive application allows decision-makers to
configure financial assumptions, maintenance resources
and operational risk policies.

### Recommended maintenance decisions

![Business decision results](docs/images/business-results.png)

Under the default scenario, the recommended portfolio
selects 37 maintenance candidates within 148 available
hours, achieving 62.71% high-risk coverage and approximately
INR 21.02 lakh in modeled net economic benefit.

The displayed 8.40% improvement is relative to ML probability
ranking, which does not satisfy the configured risk policy.
The improvement over the best tested risk-compliant
heuristic is 2.47%.

These are modeled scenario benefits, not realized
industrial savings.

## Example Business Scenario

A maintenance manager has limited resources and needs to
prioritize competing maintenance requirements.

### Business inputs

| Parameter | Example value |
|---|---:|
| Base failure consequence | INR 50,000 |
| Base maintenance cost | INR 6,000 |
| Available maintenance capacity | 148 hours |
| Maximum maintenance selections | 37 |
| High-risk threshold | 80% |
| Minimum high-risk coverage | 60% |

### Recommended plan

| Business output | Result |
|---|---:|
| Selected maintenance candidates | 37 |
| Maintenance hours allocated | 148 |
| High-risk candidates selected | 37 of 59 |
| High-risk coverage | 62.71% |
| Modeled net economic benefit | INR 21.02 lakh |

The system also identifies when the requested risk policy
cannot be satisfied with the available resources.

Maintenance candidates represent historical recordings,
not independently identified physical assets.

## Potential Business Value

The application demonstrates how organizations could use
operational data to support:

- Maintenance prioritization.
- Resource allocation.
- Financial evaluation of competing decisions.
- Operational risk assessment.
- Maintenance capacity planning.
- Transparent and reproducible decision-making.

These are potential business applications, not measured
client outcomes.

## Scientific and Engineering Verification

The project includes:

- 18 engineered acoustic features.
- Four classification approaches.
- Eight maintenance strategy benchmarks.
- Statistical comparisons and confidence intervals.
- Held-out pump-identifier evaluation.
- Seven probability stress scenarios.
- Capacity sensitivity analysis.
- Reproducible analytical pipeline.
- 77 passing automated tests.

Random Forest achieved the strongest observed classification
results. Statistical superiority over Logistic Regression
was not established.

The optimization model achieved 2.47% higher modeled benefit
than the best tested risk-compliant heuristic.

The improvement over conventional probability ranking was
8.40%, although that baseline did not satisfy the required
risk coverage.

## Run the Application

Follow the environment setup, dependency installation and
artifact preparation instructions in the
[Technical Reference](docs/technical-reference.md) and
[Reproducibility Guide](docs/reproducibility.md).

After completing the required setup, launch the application:

    python -m streamlit run notebooks/app.py

Open the local URL displayed in the terminal.

## Explore the Project

### Business Documentation

| Document | Purpose |
|---|---|
| [Business Case Study](docs/business-case-study.md) | Business problem, solution and potential value |
| [Business Model](docs/business-model.md) | Financial assumptions and decision formulation |
| [Business User Guide](docs/business-user-guide.md) | Application operation and scenario analysis |

### Technical Documentation

| Document | Purpose |
|---|---|
| [Technical Reference](docs/technical-reference.md) | Complete methodology, architecture and implementation |
| [Final Verification Report](docs/final-verification-report.md) | Extended scientific evaluation |
| [Verification Report](docs/verification-report.md) | Engineering and quality assurance |
| [Generalization Evaluation](docs/generalization-evaluation.md) | Performance on held-out pump identifiers |
| [Reproducibility Guide](docs/reproducibility.md) | Reproducing analytical results |
| [Development History](docs/development-history.md) | Project development and corrections |
| [Changelog](CHANGELOG.md) | Version history |

### Source Code and Evidence

| Directory | Contents |
|---|---|
| [src/](src/) | Core analytical and optimization modules |
| [notebooks/](notebooks/) | Application and analytical notebooks |
| [scripts/](scripts/) | Verification and experimental scripts |
| [results/](results/) | Analytical results |
| [results/audit/](results/audit/) | Aggregate experimental evidence |
| [tests/](tests/) | Automated tests |
| [config/](config/) | Analytical configuration |

## Limitations

This project is a functional research prototype, not a
production industrial maintenance system.

- Historical recording-level accuracy does not establish
  reliable performance on unfamiliar equipment.
- Pooled held-out pump-identifier accuracy was 54.15%.
- Abnormality probability is not a validated future
  failure probability.
- Financial consequences and maintenance costs are
  configurable modeling assumptions.
- Recommendations operate on recording-level candidates.
- No actual client savings or industrial deployment
  outcomes have been established.

Commercial deployment requires client-specific validation,
engineering approval, system integration and security review.

## Technology

Python, NumPy, Pandas, Librosa, scikit-learn, Random Forest,
SHAP, SciPy MILP, Streamlit, Git and automated testing.

## Dataset

The project uses the MIMII industrial machine sound dataset.

See [DATA_NOTICE.md](DATA_NOTICE.md) for attribution,
licensing information and dataset usage considerations.

## Author

**Abhishek Kumar**

IIT Kharagpur

Operations Research and Data Analytics

Engineering | Data Analytics | Machine Learning |
Mathematical Optimization | Applied AI

Developed through an AI-assisted engineering workflow
involving analytical design, implementation, debugging,
evaluation and documentation.

---

**From equipment condition data to actionable business decisions.**
