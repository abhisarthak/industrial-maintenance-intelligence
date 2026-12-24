"""Deterministic probability stress testing."""

import argparse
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
    InfeasibleScenarioError,
)


def snapshot():
    return {
        str(path): sha256_file(path)
        for folder in (
            "results", "models", "config"
        )
        for path in (ROOT / folder).rglob("*")
        if path.is_file()
    }


def main(output):

    before = snapshot()

    scenario = DEFAULT_SCENARIO

    original = (
        load_verified_economic_candidates()
        .reset_index(drop=True)
    )

    baseline = solve_milp(
        original,
        enforce_risk=True,
        scenario=scenario,
    )

    baseline_value = float(
        original["expected_net_benefit"]
        .to_numpy() @ baseline
    )

    assert np.isclose(
        baseline_value,
        2101517.097786164,
        atol=1e-5,
        rtol=0,
    )

    rows = []
    portfolios = []

    for delta in [
        0.0,
        -0.02, 0.02,
        -0.05, 0.05,
        -0.10, 0.10,
    ]:

        df = original.copy(deep=True)

        df["p_abnormal"] = np.clip(
            original["p_abnormal"] + delta,
            0.0,
            1.0,
        )

        if "p_normal" in df.columns:
            df["p_normal"] = (
                1.0 - df["p_abnormal"]
            )

        df["expected_loss_proxy"] = (
            df["p_abnormal"]
            * df["failure_cost"]
        )

        df["expected_net_benefit"] = (
            df["expected_loss_proxy"]
            - df["maintenance_cost"]
        )

        df["benefit_per_hour"] = (
            df["expected_net_benefit"]
            / df["maintenance_hours"]
        )

        df["high_risk"] = (
            df["p_abnormal"]
            >= scenario.high_risk_threshold
        ).astype(int)

        benefit = df[
            "expected_net_benefit"
        ].to_numpy()

        hours = df[
            "maintenance_hours"
        ].to_numpy()

        risk = df[
            "high_risk"
        ].to_numpy()

        total_risk = int(risk.sum())

        required = required_high_risk_selections(
            scenario.min_high_risk_coverage,
            total_risk,
        )

        fixed_value = float(
            benefit @ baseline
        )

        fixed_risk = int(risk @ baseline)

        fixed_feasible = bool(
            fixed_risk >= required
            and hours @ baseline
                <= scenario.max_hours + 1e-8
            and baseline.sum()
                <= scenario.max_selections
        )

        row = {
            "probability_shift": delta,
            "high_risk_candidates": total_risk,
            "required_high_risk": required,
            "original_plan_value": fixed_value,
            "original_plan_high_risk": fixed_risk,
            "original_plan_feasible": fixed_feasible,
        }

        try:

            selected = solve_milp(
                df,
                enforce_risk=True,
                scenario=scenario,
            )

        except InfeasibleScenarioError as exc:

            assert not fixed_feasible

            row.update({
                "status": "Infeasible",
                "reason": str(exc),
            })

            rows.append(row)
            continue

        value = float(benefit @ selected)

        assert selected.sum() <= (
            scenario.max_selections
        )

        assert hours @ selected <= (
            scenario.max_hours + 1e-8
        )

        assert risk @ selected >= required

        intersection = int(
            ((baseline == 1)
             & (selected == 1)).sum()
        )

        union = int(
            ((baseline == 1)
             | (selected == 1)).sum()
        )

        jaccard = (
            intersection / union
            if union else 1.0
        )

        regret = np.nan

        if fixed_feasible:

            regret = value - fixed_value

            assert regret >= -1e-5

            if abs(regret) < 1e-5:
                regret = 0.0

        row.update({
            "status": "Feasible",
            "selected_candidates":
                int(selected.sum()),
            "maintenance_hours":
                float(hours @ selected),
            "high_risk_selected":
                int(risk @ selected),
            "optimized_value": value,
            "objective_change_pct":
                100 * (
                    value - baseline_value
                ) / baseline_value,
            "common_selections": intersection,
            "removed_selections":
                int(baseline.sum()) - intersection,
            "added_selections":
                int(selected.sum()) - intersection,
            "jaccard_similarity": jaccard,
            "reoptimization_gain": regret,
        })

        rows.append(row)

        portfolio = df.loc[
            selected == 1
        ].copy()

        portfolio.insert(
            0, "probability_shift", delta
        )

        portfolios.append(portfolio)

        if delta == 0:

            assert np.isclose(
                value,
                baseline_value,
                atol=1e-5,
                rtol=0,
            )

            assert fixed_feasible
            assert regret == 0.0

    comparison = pd.DataFrame(rows)

    assert len(comparison) == 7

    assert snapshot() == before

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    comparison.to_csv(
        output / "probability_stress_test.csv",
        index=False,
    )

    pd.concat(
        portfolios,
        ignore_index=True,
    ).to_csv(
        output / "stress_test_portfolios.csv",
        index=False,
    )

    columns = [
        "probability_shift",
        "status",
        "high_risk_candidates",
        "required_high_risk",
        "selected_candidates",
        "optimized_value",
        "objective_change_pct",
        "jaccard_similarity",
        "original_plan_feasible",
        "reoptimization_gain",
    ]

    print("===== PROBABILITY STRESS TEST =====")

    print(
        comparison.reindex(columns=columns)
        .round(6)
        .to_string(index=False)
    )

    print("\n===== DETAILED RESULTS =====")

    print(
        comparison.round(6)
        .to_string(index=False)
    )

    print("\nScenarios:", len(comparison))

    print(
        "Feasible scenarios:",
        comparison["status"].eq(
            "Feasible"
        ).sum()
    )

    print("Protected artifacts:", len(before))
    print("Original artifacts unchanged: PASS")
    print("Baseline objective reproduced: PASS")
    print("Output directory:", output)

    print("\nDECISION ROBUSTNESS AUDIT: PASS")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    main(args.output.resolve())
