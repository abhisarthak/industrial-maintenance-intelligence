"""Business sensitivity analysis using the existing planner."""

from dataclasses import replace
from numbers import Real
import math

import pandas as pd

from src.business_config import BusinessScenario
from src.business_planner import run_business_plan


def analyze_capacity(
    candidates,
    scenario,
    capacity_levels,
    pump_overrides=None,
):
    """Evaluate maintenance capacity with other inputs fixed."""

    if not isinstance(scenario, BusinessScenario):
        raise TypeError("Expected a BusinessScenario")

    levels = list(capacity_levels)

    if not levels:
        raise ValueError("Provide at least one capacity level")

    for hours in levels:
        if (
            isinstance(hours, bool)
            or not isinstance(hours, Real)
            or not math.isfinite(hours)
            or hours < 0
        ):
            raise ValueError(
                "Capacity levels must be finite "
                "nonnegative numbers"
            )

    levels = sorted(set(float(h) for h in levels))

    rows = []

    for hours in levels:

        current = replace(
            scenario,
            max_hours=hours,
        )

        result = run_business_plan(
            candidates,
            current,
            pump_overrides or {},
        )

        portfolio = result["recommended_portfolio"]

        row = {
            "available_hours": hours,
            "status": "Infeasible",
            "selected": None,
            "used_hours": None,
            "unused_hours": None,
            "high_risk_selected": None,
            "required_high_risk": result[
                "required_high_risk"
            ],
            "net_benefit": None,
            "reason": None,
        }

        if portfolio is None:

            row["reason"] = result["infeasible_reason"]

        else:

            used = float(
                portfolio["maintenance_hours"].sum()
            )

            selected = len(portfolio)

            risk = int(portfolio["high_risk"].sum())

            benefit = float(
                portfolio["expected_net_benefit"].sum()
            )

            if used > hours + 1e-8:
                raise RuntimeError("Capacity violation")

            if selected > current.max_selections:
                raise RuntimeError("Selection violation")

            if risk < result["required_high_risk"]:
                raise RuntimeError("Risk policy violation")

            row.update({
                "status": "Feasible",
                "selected": selected,
                "used_hours": used,
                "unused_hours": max(0.0, hours - used),
                "high_risk_selected": risk,
                "net_benefit": benefit,
            })

        rows.append(row)

    df = pd.DataFrame(rows)

    df["net_benefit"] = pd.to_numeric(
        df["net_benefit"]
    )

    df["incremental_benefit"] = (
        df["net_benefit"].diff()
    )

    df["benefit_per_added_hour"] = (
        df["incremental_benefit"]
        / df["available_hours"].diff()
    )

    feasible = df.loc[
        df["status"] == "Feasible"
    ]

    differences = feasible["net_benefit"].diff().dropna()

    if (differences < -1e-5).any():
        raise RuntimeError(
            "Capacity objective monotonicity violated"
        )

    return df
