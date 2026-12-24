"""Risk-aware heuristic versus MILP verification."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ROOT

from src.dataset_split import sha256_file

from src.business_config import (
    DEFAULT_SCENARIO,
    required_high_risk_selections,
)

from src.economic_validation import (
    load_verified_economic_candidates,
)

from src.optimization import (
    solve_milp,
    greedy_selection,
    summarize,
    InfeasibleScenarioError,
)


def snapshot():
    return {
        str(path): sha256_file(path)
        for folder in ("results", "models", "config")
        for path in (ROOT / folder).rglob("*")
        if path.is_file()
    }


def risk_aware_greedy(
    df,
    ranking_column,
    scenario=DEFAULT_SCENARIO,
):
    df = df.reset_index(drop=True)

    n = len(df)
    selected = np.zeros(n, dtype=int)

    hours = df["maintenance_hours"].to_numpy(
        dtype=float
    )

    risk = df["high_risk"].to_numpy(dtype=int)

    benefit = df["expected_net_benefit"].to_numpy(
        dtype=float
    )

    required = required_high_risk_selections(
        scenario.min_high_risk_coverage,
        int(risk.sum()),
    )

    tolerance = 1e-8

    remaining_hours = float(scenario.max_hours)
    remaining_slots = int(scenario.max_selections)

    high_risk_indices = np.flatnonzero(risk == 1)

    if required > remaining_slots:
        raise InfeasibleScenarioError(
            "Insufficient selection slots"
        )

    minimum_hours = np.sort(
        hours[high_risk_indices]
    )[:required].sum()

    if minimum_hours > remaining_hours + tolerance:
        raise InfeasibleScenarioError(
            "Insufficient maintenance hours"
        )

    ranked = df.sort_values(
        ranking_column,
        ascending=False,
        kind="stable",
    ).index.to_numpy()

    # Phase 1: mandatory high-risk selections.
    # Preserve sufficient resources for the
    # remaining mandatory selections.

    for _ in range(required):

        needed_after = required - int(
            risk @ selected
        ) - 1

        accepted = False

        for i in ranked:

            if selected[i] or risk[i] != 1:
                continue

            if hours[i] > remaining_hours + tolerance:
                continue

            if remaining_slots - 1 < needed_after:
                continue

            available = high_risk_indices[
                selected[high_risk_indices] == 0
            ]

            available = available[available != i]

            if len(available) < needed_after:
                continue

            reserve = np.sort(
                hours[available]
            )[:needed_after].sum()

            if (
                hours[i] + reserve
                > remaining_hours + tolerance
            ):
                continue

            selected[i] = 1
            remaining_hours -= hours[i]
            remaining_slots -= 1

            accepted = True
            break

        if not accepted:
            raise RuntimeError(
                "Heuristic failed to complete risk policy"
            )

    # Phase 2: allocate remaining resources
    # to economically beneficial candidates.

    for i in ranked:

        if remaining_slots <= 0:
            break

        if selected[i] or benefit[i] <= 0:
            continue

        if hours[i] <= remaining_hours + tolerance:

            selected[i] = 1
            remaining_hours -= hours[i]
            remaining_slots -= 1

    assert selected.sum() <= scenario.max_selections

    assert (
        hours @ selected
        <= scenario.max_hours + tolerance
    )

    assert risk @ selected >= required

    return selected


def main(output):

    before = snapshot()

    scenario = DEFAULT_SCENARIO

    df = (
        load_verified_economic_candidates()
        .reset_index(drop=True)
    )

    required = required_high_risk_selections(
        scenario.min_high_risk_coverage,
        int(df["high_risk"].sum()),
    )

    methods = {
        "ML probability ranking":
            lambda: greedy_selection(
                df, "p_abnormal", scenario
            ),

        "Economic ranking":
            lambda: greedy_selection(
                df, "expected_net_benefit", scenario
            ),

        "Benefit/hour ranking":
            lambda: greedy_selection(
                df, "benefit_per_hour", scenario
            ),

        "Risk-aware probability greedy":
            lambda: risk_aware_greedy(
                df, "p_abnormal", scenario
            ),

        "Risk-aware economic greedy":
            lambda: risk_aware_greedy(
                df, "expected_net_benefit", scenario
            ),

        "Risk-aware benefit/hour greedy":
            lambda: risk_aware_greedy(
                df, "benefit_per_hour", scenario
            ),

        "Economic MILP":
            lambda: solve_milp(
                df,
                enforce_risk=False,
                scenario=scenario,
            ),

        "Risk-constrained MILP":
            lambda: solve_milp(
                df,
                enforce_risk=True,
                scenario=scenario,
            ),
    }

    summaries = []
    portfolios = []

    for name, method in methods.items():

        start = time.perf_counter()

        selected = method()

        elapsed = time.perf_counter() - start

        result = summarize(
            df, selected, name, scenario
        )

        result["risk_policy_satisfied"] = (
            result["high_risk_selected"] >= required
        )

        result["resource_constraints_satisfied"] = (
            result["selected_candidates"]
            <= scenario.max_selections
            and result["maintenance_hours"]
            <= scenario.max_hours + 1e-8
        )

        result["runtime_seconds"] = elapsed

        summaries.append(result)

        portfolio = df.loc[selected == 1].copy()
        portfolio.insert(0, "strategy", name)

        portfolios.append(portfolio)

    comparison = pd.DataFrame(summaries)

    optimum = comparison.loc[
        comparison["strategy"] == "Risk-constrained MILP",
        "net_benefit",
    ].iloc[0]

    heuristics = comparison[
        comparison["strategy"].str.startswith(
            "Risk-aware"
        )
    ].copy()

    assert len(heuristics) == 3

    assert heuristics[
        "risk_policy_satisfied"
    ].all()

    assert comparison[
        "resource_constraints_satisfied"
    ].all()

    assert (
        heuristics["net_benefit"]
        <= optimum + 1e-5
    ).all()

    best = heuristics.loc[
        heuristics["net_benefit"].idxmax()
    ]

    difference = optimum - best["net_benefit"]

    comparison["gap_to_risk_milp"] = (
        optimum - comparison["net_benefit"]
    ).where(comparison["risk_policy_satisfied"])

    print("===== OPTIMIZATION COMPARISON =====")

    print("Candidates:", len(df))
    print("Maximum hours:", scenario.max_hours)
    print("Maximum selections:", scenario.max_selections)
    print("Required high-risk selections:", required)

    columns = [
        "strategy",
        "selected_candidates",
        "maintenance_hours",
        "high_risk_selected",
        "net_benefit",
        "risk_policy_satisfied",
        "runtime_seconds",
    ]

    print(
        comparison[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\n===== FAIR BASELINE COMPARISON =====")

    print("Best risk-aware heuristic:", best["strategy"])

    print(
        "Heuristic objective:",
        round(best["net_benefit"], 2)
    )

    print("MILP objective:", round(optimum, 2))

    print(
        "Absolute improvement:",
        round(difference, 2)
    )

    if best["net_benefit"] > 0:

        print(
            "Relative improvement (%):",
            round(
                100 * difference / best["net_benefit"],
                6
            )
        )

    assert snapshot() == before

    output.mkdir(parents=True, exist_ok=False)

    comparison.to_csv(
        output / "optimization_comparison.csv",
        index=False,
    )

    pd.concat(
        portfolios,
        ignore_index=True,
    ).to_csv(
        output / "strategy_portfolios.csv",
        index=False,
    )

    print("\nProtected artifacts:", len(before))
    print("Original artifacts unchanged: PASS")
    print("All risk-aware heuristics feasible: PASS")
    print("MILP dominance over heuristics: PASS")
    print("Output directory:", output)
    print("\nOPTIMIZATION COMPARISON AUDIT: PASS")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    main(args.output.resolve())
