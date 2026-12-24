"""Interactive maintenance decision-support interface."""

import json

import pandas as pd
import streamlit as st
import altair as alt

from src.dashboard_formatting import format_inr

from src.business_config import (
    BusinessScenario,
    DEFAULT_SCENARIO,
)

from src.business_planner import (
    PumpCostOverride,
    run_business_plan,
)


def render_business_planner(candidates):

    st.header("Interactive Business Maintenance Planner")

    st.caption(
        "Configure financial assumptions, operational "
        "resources and risk policies without retraining "
        "the machine learning model."
    )

    st.info(
        "Research demonstration: candidates represent "
        "recordings associated with pump identifiers, "
        "not independent physical assets. Financial "
        "outputs are scenario-based modeled benefits, "
        "not realized savings."
    )

    defaults = DEFAULT_SCENARIO

    pump_ids = sorted(
        candidates["Pump_ID"].unique()
    )

    with st.form("business_planner_form"):

        st.subheader("1. Financial assumptions")

        c1, c2 = st.columns(2)

        with c1:

            failure_cost = st.number_input(
                "Base failure consequence (INR)",
                min_value=0.0,
                max_value=1_000_000_000.0,
                value=float(defaults.base_failure_cost),
                step=5000.0,
            )

        with c2:

            maintenance_cost = st.number_input(
                "Base maintenance cost (INR)",
                min_value=0.0,
                max_value=1_000_000_000.0,
                value=float(defaults.base_maintenance_cost),
                step=1000.0,
            )

        multiplier = st.number_input(
            "Maintenance severity multiplier",
            min_value=0.0,
            max_value=10.0,
            value=float(
                defaults.maintenance_severity_multiplier
            ),
            step=0.1,
        )

        st.subheader("2. Equipment-specific costs")

        st.caption(
            "Enable an override to replace the global "
            "financial assumptions for a pump identifier."
        )

        overrides = {}

        for pump_id in pump_ids:

            with st.expander(
                f"Equipment group: {pump_id}"
            ):

                enabled = st.checkbox(
                    "Use equipment-specific costs",
                    key=f"business_override_{pump_id}",
                )

                a, b = st.columns(2)

                with a:

                    local_failure = st.number_input(
                        "Failure consequence (INR)",
                        min_value=0.0,
                        max_value=1_000_000_000.0,
                        value=float(
                            defaults.base_failure_cost
                        ),
                        step=5000.0,
                        key=f"business_failure_{pump_id}",
                    )

                with b:

                    local_maintenance = st.number_input(
                        "Maintenance cost (INR)",
                        min_value=0.0,
                        max_value=1_000_000_000.0,
                        value=float(
                            defaults.base_maintenance_cost
                        ),
                        step=1000.0,
                        key=f"business_maintenance_{pump_id}",
                    )

                if enabled:

                    overrides[pump_id] = PumpCostOverride(
                        local_failure,
                        local_maintenance,
                    )

        st.subheader("3. Operational constraints")

        c1, c2 = st.columns(2)

        with c1:

            hours = st.number_input(
                "Available maintenance hours",
                min_value=0.0,
                max_value=100_000.0,
                value=float(defaults.max_hours),
                step=2.0,
            )

        with c2:

            selections = st.number_input(
                "Maximum maintenance selections",
                min_value=0,
                max_value=len(candidates),
                value=min(
                    defaults.max_selections,
                    len(candidates),
                ),
                step=1,
            )

        with st.expander(
            "Advanced maintenance duration assumptions"
        ):

            durations = tuple(
                st.number_input(
                    f"Severity category {i + 1} duration (h)",
                    min_value=0.5,
                    max_value=1000.0,
                    value=float(duration),
                    step=0.5,
                    key=f"business_duration_{i}",
                )
                for i, duration in enumerate(
                    defaults.maintenance_duration_hours
                )
            )

        st.subheader("4. Maintenance risk policy")

        c1, c2 = st.columns(2)

        with c1:

            threshold = st.slider(
                "High-risk probability threshold (%)",
                min_value=0,
                max_value=100,
                value=int(
                    defaults.high_risk_threshold * 100
                ),
            )

        with c2:

            coverage = st.slider(
                "Minimum high-risk coverage (%)",
                min_value=0,
                max_value=100,
                value=int(
                    defaults.min_high_risk_coverage * 100
                ),
            )

        submitted = st.form_submit_button(
            "Generate optimal maintenance plan",
            type="primary",
        )

    result_key = "business_planner_result"

    if submitted:

        st.session_state.pop(
            "capacity_sensitivity_result", None
        )


        st.session_state.pop(result_key, None)

        try:

            scenario = BusinessScenario(
                base_failure_cost=failure_cost,
                base_maintenance_cost=maintenance_cost,
                maintenance_severity_multiplier=multiplier,
                max_hours=hours,
                max_selections=int(selections),
                high_risk_threshold=threshold / 100,
                min_high_risk_coverage=coverage / 100,
                maintenance_duration_hours=durations,
            )

            with st.spinner(
                "Evaluating maintenance strategies..."
            ):

                result = run_business_plan(
                    candidates,
                    scenario,
                    overrides,
                )

            st.session_state[result_key] = result

        except (ValueError, TypeError, ArithmeticError) as exc:

            st.error(f"Invalid scenario: {exc}")

        except RuntimeError as exc:

            st.error(f"Optimization could not complete: {exc}")

    if result_key not in st.session_state:

        st.caption(
            "Configure the assumptions and generate a plan."
        )

        return

    result = st.session_state[result_key]

    comparison = result["comparison"].copy()

    portfolio = result["recommended_portfolio"]

    st.divider()

    st.header("Business decision results")

    st.caption(
        "Results reflect the last submitted scenario. "
        "Submit the form again to apply edited inputs."
    )

    with st.expander("Applied scenario assumptions"):

        st.json({
            "scenario": result["scenario"],
            "pump_overrides": result["pump_overrides"],
        })

    if portfolio is None:

        st.error(
            "No maintenance portfolio satisfies the "
            "requested risk policy."
        )

        st.warning(result["infeasible_reason"])

        st.write(
            "Consider increasing available maintenance "
            "hours or selection capacity, or reviewing "
            "the required risk coverage with management."
        )

        st.caption(
            "Alternative strategies below are diagnostic "
            "only and must not be treated as approved plans."
        )

    else:

        selected = len(portfolio)

        net_benefit = float(
            portfolio["expected_net_benefit"].sum()
        )

        used_hours = float(
            portfolio["maintenance_hours"].sum()
        )

        selected_risk = int(
            portfolio["high_risk"].sum()
        )

        high_risk_count = result["high_risk_count"]

        achieved_coverage = (
            100 * selected_risk / high_risk_count
            if high_risk_count else None
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Modeled net benefit",
            format_inr(net_benefit),
        )

        c2.metric(
            "Selected candidates",
            selected,
        )

        c3.metric(
            "Maintenance hours",
            f"{used_hours:g}",
        )

        c4.metric(
            "High-risk coverage",
            (
                f"{achieved_coverage:.2f}%"
                if achieved_coverage is not None
                else "N/A"
            ),
        )

        if net_benefit < 0:

            st.warning(
                "Mandatory risk requirements result in "
                "a negative modeled economic benefit."
            )

        st.success(
            "The recommended portfolio satisfies the "
            "configured operational and risk constraints."
        )

        st.write(
            f"Required high-risk selections: "
            f"{result['required_high_risk']} | "
            f"Achieved: {selected_risk}"
        )

        recommended_row = comparison.loc[
            comparison["strategy"] == "Risk-constrained MILP"
        ].iloc[0]

        economic_row = comparison.loc[
            comparison["strategy"] == "Economic MILP"
        ].iloc[0]

        policy_cost = (
            economic_row["net_benefit"]
            - recommended_row["net_benefit"]
        )

        improvement = recommended_row[
            "improvement_vs_ml_pct"
        ]

        c1, c2 = st.columns(2)

        c1.metric(
            "Improvement vs ML ranking",
            (
                f"{improvement:.2f}%"
                if pd.notna(improvement)
                else "N/A"
            ),
        )

        c2.metric(
            "Modeled cost of risk policy",
            format_inr(max(0, policy_cost)),
        )

    st.subheader("Maintenance strategy comparison")

    comparison["decision_status"] = comparison.apply(
        lambda row: (
            "Infeasible"
            if row["status"] == "Infeasible"
            else (
                "Policy satisfied"
                if row["risk_policy_satisfied"]
                else "Risk policy violated"
            )
        ),
        axis=1,
    )

    display_columns = [
        "strategy",
        "selected_candidates",
        "maintenance_hours",
        "high_risk_selected",
        "net_benefit",
        "improvement_vs_ml_pct",
        "decision_status",
    ]

    st.dataframe(
        comparison[display_columns].rename(columns={
            "strategy": "Maintenance strategy",
            "selected_candidates": "Selected candidates",
            "maintenance_hours": "Maintenance hours",
            "high_risk_selected": "High-risk selections",
            "net_benefit": "Modeled net benefit (INR)",
            "improvement_vs_ml_pct": "Improvement vs ML (%)",
            "decision_status": "Risk policy compliance",
        }).round(2),
        hide_index=True,
        use_container_width=True,
    )

    chart_data = comparison.dropna(
        subset=["net_benefit"]
    ).copy()

    chart_data["Net benefit (INR lakh)"] = (
        chart_data["net_benefit"] / 100000
    )

    strategy_chart = alt.Chart(chart_data).mark_bar().encode(
        x=alt.X(
            "Net benefit (INR lakh):Q",
            title="Modeled net benefit (INR lakh)",
        ),
        y=alt.Y(
            "strategy:N",
            sort="-x",
            title=None,
        ),
        color=alt.Color(
            "decision_status:N",
            title="Risk policy",
            scale=alt.Scale(
                domain=[
                    "Policy satisfied",
                    "Risk policy violated",
                ],
                range=["#2E8B78", "#94A3B8"],
            ),
        ),
        tooltip=[
            alt.Tooltip("strategy:N", title="Strategy"),
            alt.Tooltip(
                "Net benefit (INR lakh):Q",
                format=",.2f",
                title="Benefit (INR lakh)",
            ),
            alt.Tooltip(
                "decision_status:N",
                title="Risk policy",
            ),
        ],
    ).properties(height=260)

    st.altair_chart(
        strategy_chart,
        use_container_width=True,
    )

    st.caption(
        "A higher financial objective does not imply "
        "that a strategy satisfies the mandatory risk policy."
    )

    if portfolio is not None:

        st.subheader("Recommended allocation by pump ID")

        allocation = portfolio.groupby("Pump_ID").agg(
            selected=("recording_index", "count"),
            hours=("maintenance_hours", "sum"),
            net_benefit=("expected_net_benefit", "sum"),
            high_risk=("high_risk", "sum"),
        )

        st.dataframe(
            allocation.rename(columns={
                "selected": "Selected candidates",
                "hours": "Maintenance hours",
                "net_benefit": "Modeled net benefit (INR)",
                "high_risk": "High-risk selections",
            }).rename_axis("Pump ID").round(2),
            use_container_width=True,
        )

        st.subheader("Recommended maintenance candidates")

        columns = [
            "recording_index",
            "Pump_ID",
            "p_abnormal",
            "severity_normalized",
            "failure_cost",
            "maintenance_cost",
            "maintenance_hours",
            "expected_net_benefit",
            "high_risk",
        ]

        st.dataframe(
            portfolio[columns]
            .sort_values(
                "expected_net_benefit",
                ascending=False,
            )
            .rename(columns={
                "recording_index": "Recording ID",
                "Pump_ID": "Pump ID",
                "p_abnormal": "Abnormal probability",
                "severity_normalized": "Normalized severity",
                "failure_cost": "Modeled failure consequence (INR)",
                "maintenance_cost": "Maintenance cost (INR)",
                "maintenance_hours": "Maintenance hours",
                "expected_net_benefit": "Modeled net benefit (INR)",
                "high_risk": "High-risk flag",
            })
            .round(4),
            hide_index=True,
            use_container_width=True,
        )

        st.download_button(
            "Download recommended maintenance plan",
            data=portfolio.to_csv(index=False),
            file_name="maintenance_plan.csv",
            mime="text/csv",
        )

    st.subheader("Export business scenario")

    st.download_button(
        "Download strategy comparison",
        data=comparison.to_csv(index=False),
        file_name="strategy_comparison.csv",
        mime="text/csv",
    )

    st.download_button(
        "Download applied assumptions",
        data=json.dumps({
            "scenario": result["scenario"],
            "pump_overrides": result["pump_overrides"],
        }, indent=2, allow_nan=False),
        file_name="business_assumptions.json",
        mime="application/json",
    )

    st.caption(
        "Abnormal-condition probabilities are not "
        "validated future failure probabilities. "
        "Industrial deployment requires asset-level "
        "validation and calibrated economic assumptions."
    )

    from src.sensitivity_dashboard import (
        render_capacity_sensitivity,
    )

    render_capacity_sensitivity(candidates, result)
