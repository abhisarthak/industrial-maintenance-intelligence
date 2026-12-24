"""Industrial pump maintenance decision-support dashboard."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st
import numpy as np
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    RESULTS_DIR,
    MAX_SELECTIONS,
    MAX_HOURS,
    HIGH_RISK_THRESHOLD,
    MIN_HIGH_RISK_COVERAGE,
    BASE_FAILURE_COST,
    BASE_MAINTENANCE_COST,
)


st.set_page_config(
    page_title="Industrial Pump Maintenance",
    page_icon="⚙️",
    layout="wide"
)

ROOT = Path(__file__).resolve().parents[1]
from src.publication import resolve_published_results

RESULTS = resolve_published_results()


def load_data():

    with open(
        RESULTS / "verified_model_metrics.json"
    ) as f:
        model_metrics = json.load(f)

    with open(
        RESULTS / "verified_optimization_metrics.json"
    ) as f:
        optimization_metrics = json.load(f)

    candidates = pd.read_csv(
        RESULTS / "verified_maintenance_candidates.csv"
    )

    portfolio = pd.read_csv(
        RESULTS / "verified_maintenance_portfolio.csv"
    )

    strategies = pd.read_csv(
        RESULTS / "verified_strategy_comparison.csv"
    )

    return (
        model_metrics,
        optimization_metrics,
        candidates,
        portfolio,
        strategies
    )


try:
    metrics, kpis, candidates, portfolio, strategies = (
        load_data()
    )
except (FileNotFoundError, ValueError) as exc:
    st.error(f"Unable to load verified results: {exc}")
    st.code("python -m src.pipeline")
    st.stop()


st.title("Industrial Pump Maintenance Decision Support")

st.markdown(
    "Acoustic condition monitoring · Random Forest · "
    "SHAP explainability · Economic modeling · MILP"
)

st.info(
    "Research prototype using historical MIMII acoustic "
    "recordings. Financial results represent modeled "
    "scenario benefits, not realized industrial savings."
)

st.caption(
    f"{len(candidates)} test recordings associated with "
    f"{candidates['Pump_ID'].nunique()} pump identifiers. "
    "Maintenance candidates represent recordings, "
    "not independent physical assets."
)


business_tab, historical_tab, technical_tab = st.tabs([
    "Business Planner",
    "Historical Results",
    "ML & Explainability",
])

with business_tab:
    # =====================================================
    # INTERACTIVE BUSINESS MAINTENANCE PLANNER
    # =====================================================

    from src.business_dashboard import render_business_planner
    from src.publication import resolve_published_results

    st.divider()

    try:
        business_results_dir = resolve_published_results()

        business_candidates = pd.read_csv(
            business_results_dir / "economic_candidates.csv"
        )

    except (OSError, ValueError, RuntimeError) as exc:
        st.error(f"Business candidate data unavailable: {exc}")

    else:
        render_business_planner(business_candidates)

with historical_tab:
    # =====================================================
    # EXECUTIVE SUMMARY
    # =====================================================

    st.header("Executive Summary")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Candidate recordings",
        len(candidates)
    )

    c2.metric(
        "Selected candidates",
        kpis["selected_candidates"]
    )

    c3.metric(
        "Maintenance hours",
        f"{kpis['maintenance_hours']:.0f}/{MAX_HOURS}"
    )

    c4.metric(
        "Capacity utilization",
        f"{kpis['capacity_utilization_pct']:.1f}%"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Expected loss proxy",
        f"₹{kpis['expected_loss_proxy']:,.0f}"
    )

    c2.metric(
        "Modeled maintenance cost",
        f"₹{kpis['maintenance_cost']:,.0f}"
    )

    c3.metric(
        "Modeled net benefit",
        f"₹{kpis['net_benefit']:,.0f}"
    )

    c4.metric(
        "Improvement vs ML ranking",
        (
            f"{kpis['improvement_vs_ml_pct']:.2f}%"
            if kpis["improvement_vs_ml_pct"] is not None
            else "N/A"
        )
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Selection precision",
        f"{kpis['selection_precision_pct']:.2f}%"
    )

    c2.metric(
        "Abnormality coverage",
        f"{kpis['abnormal_coverage_pct']:.2f}%"
    )

    c3.metric(
        "High-risk coverage",
        f"{kpis['high_risk_coverage_pct']:.2f}%"
    )

    c4.metric(
        "Modeled benefit/hour",
        f"₹{kpis['benefit_per_hour']:,.0f}"
    )



    # =====================================================
    # STRATEGY COMPARISON
    # =====================================================

    st.divider()
    st.header("Maintenance Strategy Comparison")

    st.success(
        "Risk-constrained MILP satisfies the scenario's "
        "maintenance capacity and high-risk coverage requirements."
    )

    strategy_display = strategies[
        [
            "strategy",
            "selected_candidates",
            "maintenance_hours",
            "abnormal_selected",
            "abnormal_coverage_pct",
            "net_benefit",
            "improvement_vs_ml_pct"
        ]
    ].rename(columns={
        "strategy": "Strategy",
        "selected_candidates": "Selected candidates",
        "maintenance_hours": "Hours",
        "abnormal_selected": "Abnormal selected",
        "abnormal_coverage_pct": "Abnormality coverage (%)",
        "net_benefit": "Modeled net benefit (₹)",
        "improvement_vs_ml_pct": "Improvement vs ML (%)"
    })

    st.dataframe(
        strategy_display.round(2),
        hide_index=True,
        width="stretch"
    )

    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Modeled Net Benefit")
        st.bar_chart(
            strategies.set_index("strategy")["net_benefit"]
        )

    with c2:
        st.subheader("Observed Abnormality Coverage")
        st.bar_chart(
            strategies.set_index("strategy")[
                "abnormal_coverage_pct"
            ]
        )

    st.caption(
        "Economic MILP and risk-constrained MILP achieve "
        "the same objective in this historical scenario."
    )


    # =====================================================
    # MAINTENANCE PORTFOLIO
    # =====================================================

    st.divider()
    st.header("Selected Maintenance Portfolio")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Selected abnormal recordings",
        int(portfolio["actual_abnormal"].sum())
    )

    c2.metric(
        "Mean abnormal probability",
        f"{portfolio['p_abnormal'].mean():.2%}"
    )

    c3.metric(
        "Mean acoustic severity",
        f"{portfolio['condition_severity'].mean():.2f}"
    )

    st.subheader("Selected Portfolio Risk Distribution")

    risk_edges = sorted({
        0.0,
        0.2,
        0.4,
        0.6,
        HIGH_RISK_THRESHOLD,
        1.0,
    })

    risk_labels = [
        f"[{left:.2f}, {right:.2f}"
        + ("]" if right == 1.0 else ")")
        for left, right in zip(
            risk_edges[:-1], risk_edges[1:]
        )
    ]

    risk_edges[-1] = np.nextafter(1.0, np.inf)

    distribution = pd.cut(
        portfolio["p_abnormal"],
        bins=risk_edges,
        labels=risk_labels,
        right=False,
        include_lowest=True
    ).value_counts().sort_index()

    distribution.index = distribution.index.astype(str)

    st.bar_chart(distribution)

    pump_filter = st.multiselect(
        "Filter by pump identifier",
        sorted(portfolio["Pump_ID"].unique()),
        default=sorted(portfolio["Pump_ID"].unique())
    )

    filtered = portfolio[
        portfolio["Pump_ID"].isin(pump_filter)
    ].copy()

    columns = {
        "recording_index": "Recording index",
        "Pump_ID": "Pump identifier",
        "Filename": "Audio filename",
        "Condition": "Observed condition",
        "p_abnormal": "Abnormal probability",
        "maintenance_hours": "Maintenance hours",
        "condition_severity": "Acoustic severity",
        "failure_cost": "Assumed failure cost (₹)",
        "maintenance_cost": "Maintenance cost (₹)",
        "expected_net_benefit": "Modeled net benefit (₹)",
        "benefit_per_hour": "Benefit/hour (₹)"
    }

    st.dataframe(
        filtered[list(columns)].rename(
            columns=columns
        ).round(3),
        hide_index=True,
        width="stretch"
    )

    st.download_button(
        "Download verified maintenance portfolio",
        data=portfolio.to_csv(index=False).encode("utf-8"),
        file_name="verified_maintenance_portfolio.csv",
        mime="text/csv"
    )

with technical_tab:
    # =====================================================
    # MODEL PERFORMANCE
    # =====================================================

    st.divider()
    st.header("Machine Learning Performance")

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric(
        "Accuracy",
        f"{metrics['accuracy']:.2%}"
    )

    c2.metric(
        "Precision",
        f"{metrics['precision']:.2%}"
    )

    c3.metric(
        "Recall",
        f"{metrics['recall']:.2%}"
    )

    c4.metric(
        "F1 score",
        f"{metrics['f1']:.2%}"
    )

    c5.metric(
        "ROC-AUC",
        f"{metrics['roc_auc']:.4f}"
    )

    matrix = pd.DataFrame(
        metrics["confusion_matrix"],
        index=["Actual normal", "Actual abnormal"],
        columns=["Predicted normal", "Predicted abnormal"]
    )

    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Confusion Matrix")
        st.dataframe(matrix)

    with c2:
        st.subheader("Probability Evaluation")
        st.write(
            "Brier score:",
            round(metrics["brier_score"], 4)
        )
        st.write(
            "Log loss:",
            round(metrics["log_loss"], 4)
        )
        st.write(
            "Classification threshold:",
            metrics["threshold"]
        )

    st.caption(
        "Historical recording-level test split. "
        "Generalization to unseen pumps has not been established."
    )



    # =====================================================
    # EXPLAINABLE AI
    # =====================================================

    st.divider()
    st.header("Explainable AI — SHAP")

    explanation_dir = RESULTS / "explainability"

    importance_path = (
        explanation_dir / "shap_feature_importance.csv"
    )

    if importance_path.exists():

        importance = pd.read_csv(importance_path)

        st.dataframe(
            importance.round(6),
            hide_index=True,
            width="stretch"
        )

    for filename, caption in [
        (
            "abnormal_shap_importance.png",
            "Global abnormal-class feature importance"
        ),
        (
            "abnormal_shap_beeswarm.png",
            "Direction and distribution of SHAP contributions"
        ),
        (
            "abnormal_shap_waterfall.png",
            "Local abnormal-class prediction explanation"
        ),
    ]:

        path = explanation_dir / filename

        if path.exists():
            st.image(
                str(path),
                caption=caption,
                width="stretch"
            )


    # =====================================================
    # ASSUMPTIONS AND LIMITATIONS
    # =====================================================

    st.divider()

    with st.expander("Scenario assumptions and limitations"):

        st.markdown(f"""
        - Maximum selected candidates: {MAX_SELECTIONS}.
        - Maintenance capacity: {MAX_HOURS} hours.
        - High-risk threshold: abnormal probability >= {HIGH_RISK_THRESHOLD:.2f}.
        - Minimum high-risk coverage: {MIN_HIGH_RISK_COVERAGE:.0%}.
        - Base failure consequence: ₹{BASE_FAILURE_COST:,}.
        - Base maintenance cost: ₹{BASE_MAINTENANCE_COST:,}.
        - Severity is a candidate-relative acoustic distance.
        - Abnormal probability is not a validated future
          failure probability.
        - Costs and maintenance durations are scenario
          assumptions, not measured industrial expenses.
        - The dashboard displays offline analytical results.
        - Live inference and unseen-pump validation are
          outside the verified baseline.
        """)

    st.caption(
        "Industrial Pump Condition Monitoring | "
        "Machine Learning + Explainable AI + Operations Research"
    )
