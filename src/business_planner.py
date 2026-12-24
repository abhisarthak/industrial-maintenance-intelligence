"""In-memory business maintenance planning service."""

from dataclasses import dataclass, replace
from collections.abc import Mapping

import numpy as np
import pandas as pd

from src.business_config import (
    BusinessScenario,
    DEFAULT_SCENARIO,
    validate_number,
    required_high_risk_selections,
)

from src.economic_model import (
    calculate_scenario_economics,
)

from src.optimization import (
    solve_milp,
    greedy_selection,
    summarize,
    InfeasibleScenarioError,
)


@dataclass(frozen=True)
class PumpCostOverride:

    base_failure_cost: float

    base_maintenance_cost: float

    def __post_init__(self):

        validate_number(
            "Pump failure consequence",
            self.base_failure_cost,
        )

        validate_number(
            "Pump maintenance cost",
            self.base_maintenance_cost,
        )


def calculate_business_candidates(
    candidates,
    scenario=DEFAULT_SCENARIO,
    pump_overrides=None,
):
    """Apply global assumptions and optional pump costs."""

    if not isinstance(scenario, BusinessScenario):
        raise TypeError("Expected a BusinessScenario")

    if "Pump_ID" not in candidates.columns:
        raise ValueError("Missing Pump_ID column")

    if candidates["Pump_ID"].isna().any():
        raise ValueError("Missing pump identifiers")

    overrides = (
        {} if pump_overrides is None
        else pump_overrides
    )

    if not isinstance(overrides, Mapping):
        raise TypeError("Expected a mapping of pump costs")

    known_pumps = set(candidates["Pump_ID"])

    unknown = set(overrides) - known_pumps

    if unknown:
        raise ValueError(
            f"Unknown pump identifiers: {unknown}"
        )

    for override in overrides.values():

        if not isinstance(override, PumpCostOverride):
            raise TypeError(
                "Expected PumpCostOverride values"
            )

    # Validate and calculate the global scenario first.
    result = calculate_scenario_economics(
        candidates,
        scenario,
    )

    # Use positional indexing to preserve row alignment,
    # even when the input index is non-consecutive.
    original_index = result.index.copy()

    result = result.reset_index(drop=True)

    economic_columns = [
        "failure_cost",
        "maintenance_cost",
        "maintenance_hours",
        "expected_loss_proxy",
        "expected_net_benefit",
        "benefit_per_hour",
        "high_risk",
    ]

    for pump_id, override in overrides.items():

        mask = result["Pump_ID"] == pump_id

        local_scenario = replace(
            scenario,
            base_failure_cost=(
                override.base_failure_cost
            ),
            base_maintenance_cost=(
                override.base_maintenance_cost
            ),
        )

        recalculated = calculate_scenario_economics(
            result.loc[mask],
            local_scenario,
        )

        result.loc[mask, economic_columns] = (
            recalculated[economic_columns].to_numpy()
        )

    result["high_risk"] = (
        result["high_risk"].astype(int)
    )

    result.index = original_index

    return result


def run_business_plan(
    candidates,
    scenario=DEFAULT_SCENARIO,
    pump_overrides=None,
):
    """Evaluate strategies without writing result files."""

    df = calculate_business_candidates(
        candidates,
        scenario,
        pump_overrides,
    )

    strategies = {
        "ML probability ranking": greedy_selection(
            df,
            "p_abnormal",
            scenario=scenario,
        ),
        "Economic ranking": greedy_selection(
            df,
            "expected_net_benefit",
            scenario=scenario,
        ),
        "Benefit per hour ranking": greedy_selection(
            df,
            "benefit_per_hour",
            scenario=scenario,
        ),
        "Economic MILP": solve_milp(
            df,
            enforce_risk=False,
            scenario=scenario,
        ),
    }

    infeasible_reason = None

    try:

        strategies["Risk-constrained MILP"] = solve_milp(
            df,
            enforce_risk=True,
            scenario=scenario,
        )

    except InfeasibleScenarioError as exc:

        infeasible_reason = str(exc)

    high_risk_count = int(df["high_risk"].sum())

    required_risk = required_high_risk_selections(
        scenario.min_high_risk_coverage,
        high_risk_count,
    )

    summaries = []

    for name, selected in strategies.items():

        metrics = summarize(
            df,
            selected,
            name,
            scenario=scenario,
        )

        metrics["risk_policy_satisfied"] = (
            metrics["high_risk_selected"]
            >= required_risk
        )

        metrics["status"] = "Feasible"

        summaries.append(metrics)

    if infeasible_reason is not None:

        summaries.append({
            "strategy": "Risk-constrained MILP",
            "status": "Infeasible",
            "risk_policy_satisfied": False,
        })

    comparison = pd.DataFrame(summaries)

    baseline = comparison.iloc[0]["net_benefit"]

    comparison["improvement_vs_ml_pct"] = (
        100 * (
            comparison["net_benefit"] - baseline
        ) / baseline
        if baseline > 0 else np.nan
    )

    portfolios = {
        name: df.loc[
            np.asarray(selected) == 1
        ].copy()
        for name, selected in strategies.items()
    }

    recommended = portfolios.get(
        "Risk-constrained MILP"
    )

    return {
        "scenario": scenario.to_dict(),
        "pump_overrides": {
            pump_id: {
                "base_failure_cost": (
                    override.base_failure_cost
                ),
                "base_maintenance_cost": (
                    override.base_maintenance_cost
                ),
            }
            for pump_id, override in (
                pump_overrides or {}
            ).items()
        },
        "candidates": df,
        "comparison": comparison,
        "portfolios": portfolios,
        "recommended_portfolio": recommended,
        "high_risk_count": high_risk_count,
        "required_high_risk": required_risk,
        "infeasible_reason": infeasible_reason,
    }
