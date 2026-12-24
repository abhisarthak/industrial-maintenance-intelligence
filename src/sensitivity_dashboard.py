"""Management-facing maintenance capacity sensitivity."""

import math

import pandas as pd
import streamlit as st

from src.dashboard_formatting import format_inr

from src.business_config import BusinessScenario
from src.business_planner import PumpCostOverride
from src.sensitivity import analyze_capacity


def render_capacity_sensitivity(candidates, result):

    st.divider()

    st.header("Maintenance Capacity Sensitivity")

    st.caption(
        "Evaluate the economic impact of changing "
        "maintenance capacity while holding the "
        "submitted financial and risk assumptions fixed."
    )

    scenario_data = dict(result["scenario"])

    for key in (
        "severity_thresholds",
        "maintenance_duration_hours",
    ):
        if key in scenario_data:
            scenario_data[key] = tuple(scenario_data[key])

    scenario = BusinessScenario(**scenario_data)

    overrides = {
        pump_id: PumpCostOverride(**values)
        for pump_id, values
        in result["pump_overrides"].items()
    }

    current = float(scenario.max_hours)

    with st.form("capacity_sensitivity_form"):

        c1, c2, c3 = st.columns(3)

        with c1:

            lower = st.number_input(
                "Minimum capacity (hours)",
                min_value=0.0,
                value=current * 0.5,
                step=2.0,
            )

        with c2:

            upper = st.number_input(
                "Maximum capacity (hours)",
                min_value=0.0,
                value=max(20.0, current * 1.5),
                step=2.0,
            )

        with c3:

            interval = st.number_input(
                "Capacity increment (hours)",
                min_value=0.5,
                value=10.0,
                step=0.5,
            )

        submitted = st.form_submit_button(
            "Analyze maintenance capacity",
            type="primary",
        )

    state_key = "capacity_sensitivity_result"

    if submitted:

        st.session_state.pop(state_key, None)

        if upper <= lower:

            st.error(
                "Maximum capacity must exceed minimum capacity."
            )

        elif (upper - lower) / interval > 98:

            st.error(
                "Use a larger increment. "
                "A maximum of 100 scenarios is supported."
            )

        else:

            count = math.floor(
                (upper - lower) / interval
            )

            capacities = [
                round(lower + i * interval, 8)
                for i in range(count + 1)
            ]

            capacities.append(upper)

            if lower <= current <= upper:
                capacities.append(current)

            capacities = sorted(set(capacities))

            try:

                with st.spinner(
                    "Optimizing capacity scenarios..."
                ):

                    analysis = analyze_capacity(
                        candidates,
                        scenario,
                        capacities,
                        overrides,
                    )

                st.session_state[state_key] = analysis

            except (
                ValueError,
                TypeError,
                RuntimeError,
                ArithmeticError,
            ) as exc:

                st.error(f"Sensitivity analysis failed: {exc}")

    if state_key not in st.session_state:
        return

    analysis = st.session_state[state_key]

    feasible = analysis.loc[
        analysis["status"] == "Feasible"
    ].copy()

    if feasible.empty:

        st.warning(
            "None of the tested capacity levels "
            "satisfy the submitted risk policy."
        )

    else:

        best = float(feasible["net_benefit"].max())

        best_rows = feasible.loc[
            (feasible["net_benefit"] - best).abs()
            <= 1e-5
        ]

        minimum_feasible = float(
            feasible["available_hours"].min()
        )

        best_capacity = float(
            best_rows["available_hours"].min()
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Lowest feasible tested capacity",
            f"{minimum_feasible:g} h",
        )

        c2.metric(
            "Lowest tested capacity at peak benefit",
            f"{best_capacity:g} h",
        )

        c3.metric(
            "Maximum tested modeled benefit",
            format_inr(best),
        )

        chart = feasible[
            ["available_hours", "net_benefit"]
        ].copy()

        chart["Modeled benefit (INR lakh)"] = (
            chart["net_benefit"] / 100000
        )

        st.subheader(
            "Capacity versus modeled economic benefit"
        )

        st.line_chart(
            chart,
            x="available_hours",
            y="Modeled benefit (INR lakh)",
        )

        marginal = feasible.dropna(
            subset=["benefit_per_added_hour"]
        )

        if not marginal.empty:

            st.subheader(
                "Incremental value of additional capacity"
            )

            st.bar_chart(
                marginal,
                x="available_hours",
                y="benefit_per_added_hour",
            )

        st.caption(
            "Incremental values are discrete changes "
            "between tested capacities, not LP shadow prices."
        )

    st.subheader("Capacity scenario comparison")

    display = analysis.rename(columns={
        "available_hours": "Available hours",
        "status": "Status",
        "selected": "Selected candidates",
        "used_hours": "Used hours",
        "unused_hours": "Unused hours",
        "high_risk_selected": "High-risk selections",
        "required_high_risk": "Required high-risk selections",
        "net_benefit": "Modeled net benefit (INR)",
        "reason": "Infeasibility reason",
        "incremental_benefit": "Incremental benefit (INR)",
        "benefit_per_added_hour": "Benefit per added hour (INR)",
    })

    st.dataframe(
        display.round(2),
        hide_index=True,
        width="stretch",
    )

    st.download_button(
        "Download capacity sensitivity analysis",
        data=analysis.to_csv(index=False),
        file_name="capacity_sensitivity.csv",
        mime="text/csv",
    )

    st.caption(
        "All financial outputs are modeled scenario "
        "estimates, not realized industrial savings. "
        "Capacity investment decisions require separate "
        "assessment of incremental resource costs."
    )
