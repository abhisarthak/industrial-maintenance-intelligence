"""Solve and benchmark maintenance allocation strategies."""

import json
import math

import numpy as np
import pandas as pd

from scipy.optimize import (
    milp,
    Bounds,
    LinearConstraint,
)

from src.config import ROOT, RESULTS_DIR

from src.dataset_split import require

from src.economic_validation import (
    load_verified_economic_candidates,
)


from src.config import (
    MAX_SELECTIONS,
    MAX_HOURS,
    MIN_HIGH_RISK_COVERAGE,
    OBJECTIVE_TOLERANCE,
)


from src.business_config import (
    BusinessScenario,
    DEFAULT_SCENARIO,
    required_high_risk_selections,
)


class InfeasibleScenarioError(RuntimeError):
    """The requested maintenance policy is infeasible."""


def solve_milp(
    df,
    enforce_risk=True,
    scenario=DEFAULT_SCENARIO,
):

    if not isinstance(scenario, BusinessScenario):
        raise TypeError("Expected a BusinessScenario")

    n = len(df)

    if n == 0:
        return np.zeros(0, dtype=int)

    benefits = df["expected_net_benefit"].to_numpy()
    hours = df["maintenance_hours"].to_numpy()
    risk = df["high_risk"].to_numpy()

    if not np.isfinite(
        np.column_stack([benefits, hours, risk])
    ).all():
        raise ValueError("Non-finite optimization inputs")

    if not (hours > 0).all():
        raise ValueError("Maintenance hours must be positive")

    if not np.isin(risk, [0, 1]).all():
        raise ValueError("Invalid high-risk indicators")

    minimum_risk = required_high_risk_selections(
        scenario.min_high_risk_coverage,
        int(risk.sum()),
    )

    if enforce_risk:

        if minimum_risk > scenario.max_selections:
            raise InfeasibleScenarioError(
                f"Required high-risk selections: {minimum_risk}; "
                f"available slots: {scenario.max_selections}"
            )

        minimum_hours = np.sort(
            hours[risk == 1]
        )[:minimum_risk].sum()

        if minimum_hours > scenario.max_hours + 1e-8:
            raise InfeasibleScenarioError(
                f"Minimum required hours: {minimum_hours:.2f}; "
                f"available hours: {scenario.max_hours:.2f}"
            )

    if scenario.max_selections == 0 or scenario.max_hours == 0:
        return np.zeros(n, dtype=int)

    rows = [np.ones(n), hours]
    lower = [-np.inf, -np.inf]
    upper = [
        scenario.max_selections,
        scenario.max_hours,
    ]

    if enforce_risk:
        rows.append(risk)
        lower.append(minimum_risk)
        upper.append(np.inf)

    result = milp(
        c=-benefits,
        integrality=np.ones(n),
        bounds=Bounds(
            np.zeros(n),
            np.ones(n)
        ),
        constraints=LinearConstraint(
            np.vstack(rows),
            lower,
            upper
        ),
        options={"mip_rel_gap": 0.0}
    )

    if not result.success:

        if result.status == 2:
            raise InfeasibleScenarioError(result.message)

        raise RuntimeError(result.message)

    if result.x is None or not np.isfinite(result.x).all():
        raise RuntimeError("Invalid solver solution")

    selected = np.rint(result.x).astype(int)

    require(
        np.isfinite(result.x).all(),
        "Non-finite solver decisions"
    )

    require(
        np.allclose(
            result.x,
            selected,
            atol=1e-6,
            rtol=0
        ),
        "Non-integral solver decisions"
    )

    require(
        np.isin(selected, [0, 1]).all(),
        "Non-binary solver decisions"
    )

    require(
        selected.sum() <= scenario.max_selections,
        "Selection capacity violated"
    )

    require(
        hours @ selected <= scenario.max_hours + 1e-8,
        "Maintenance capacity violated"
    )

    if enforce_risk:

        require(
            risk @ selected >= minimum_risk,
            "Minimum high-risk coverage violated"
        )

    np.testing.assert_allclose(
        benefits @ selected,
        -result.fun,
        atol=OBJECTIVE_TOLERANCE,
        rtol=0
    )

    return selected


def greedy_selection(
    df,
    ranking_column,
    scenario=DEFAULT_SCENARIO,
):

    df = df.reset_index(drop=True)

    selected = np.zeros(len(df), dtype=int)

    remaining_hours = scenario.max_hours
    remaining_slots = scenario.max_selections

    ranked = df.sort_values(
        ranking_column,
        ascending=False,
        kind="stable"
    )

    for i, row in ranked.iterrows():

        if remaining_slots == 0:
            break

        if row["expected_net_benefit"] <= 0:
            continue

        hours = row["maintenance_hours"]

        if hours <= remaining_hours + 1e-8:
            selected[i] = 1
            remaining_hours -= hours
            remaining_slots -= 1

    return selected


def summarize(
    df,
    selected,
    strategy,
    scenario=DEFAULT_SCENARIO,
):

    portfolio = df.loc[selected == 1]

    count = len(portfolio)
    hours = float(portfolio["maintenance_hours"].sum())
    abnormal = int(portfolio["actual_abnormal"].sum())
    high_risk = int(portfolio["high_risk"].sum())

    total_abnormal = int(df["actual_abnormal"].sum())
    total_risk = int(df["high_risk"].sum())

    net_benefit = float(
        portfolio["expected_net_benefit"].sum()
    )

    return {
        "strategy": strategy,
        "selected_candidates": count,
        "maintenance_hours": hours,
        "abnormal_selected": abnormal,
        "normal_selected": count - abnormal,
        "high_risk_selected": high_risk,
        "expected_loss_proxy": float(
            portfolio["expected_loss_proxy"].sum()
        ),
        "maintenance_cost": float(
            portfolio["maintenance_cost"].sum()
        ),
        "net_benefit": net_benefit,
        "selection_precision_pct":
            100 * abnormal / count if count else 0,
        "abnormal_coverage_pct":
            100 * abnormal / total_abnormal
            if total_abnormal else 0,
        "high_risk_coverage_pct":
            100 * high_risk / total_risk
            if total_risk else 0,
        "capacity_utilization_pct":
            100 * hours / scenario.max_hours
            if scenario.max_hours else 0,
        "benefit_per_hour":
            net_benefit / hours if hours else 0,
    }


def run_optimization():

    df = load_verified_economic_candidates().reset_index(
        drop=True
    )

    strategies = {
        "ML probability ranking":
            greedy_selection(df, "p_abnormal"),

        "Economic ranking":
            greedy_selection(df, "expected_net_benefit"),

        "Benefit per hour ranking":
            greedy_selection(df, "benefit_per_hour"),

        "Economic MILP":
            solve_milp(df, enforce_risk=False),

        "Risk-constrained MILP":
            solve_milp(df, enforce_risk=True),
    }

    summaries = []

    for name, selected in strategies.items():
        summaries.append(
            summarize(df, selected, name)
        )

    comparison = pd.DataFrame(summaries)

    baseline = comparison.iloc[0]["net_benefit"]

    if baseline > 0:

        comparison["improvement_vs_ml_pct"] = (
            100 * (
                comparison["net_benefit"] - baseline
            ) / baseline
        )

    else:

        comparison["improvement_vs_ml_pct"] = np.nan

    selected = strategies["Risk-constrained MILP"]

    df["selected"] = selected

    portfolio = df.loc[selected == 1].copy()

    portfolio = portfolio.sort_values(
        "expected_net_benefit",
        ascending=False
    )

    kpis = summarize(
        df,
        selected,
        "Risk-constrained MILP"
    )

    kpis["improvement_vs_ml_pct"] = (
        float(
            100 * (kpis["net_benefit"] - baseline)
            / baseline
        )
        if baseline > 0
        else None
    )

    output = RESULTS_DIR

    comparison.to_csv(
        output / "verified_strategy_comparison.csv",
        index=False
    )

    df.to_csv(
        output / "verified_maintenance_candidates.csv",
        index=False
    )

    portfolio.to_csv(
        output / "verified_maintenance_portfolio.csv",
        index=False
    )

    with open(
        output / "verified_optimization_metrics.json",
        "w"
    ) as f:
        json.dump(kpis, f, indent=4, allow_nan=False)

    print("\nMILP OPTIMIZATION: PASS")
    print(json.dumps(kpis, indent=4))

    print("\nSTRATEGY COMPARISON")
    print(
        comparison[
            ["strategy",
             "selected_candidates",
             "maintenance_hours",
             "abnormal_selected",
             "net_benefit",
             "improvement_vs_ml_pct"]
        ].round(2).to_string(index=False)
    )

    return comparison, portfolio, kpis


if __name__ == "__main__":
    run_optimization()
