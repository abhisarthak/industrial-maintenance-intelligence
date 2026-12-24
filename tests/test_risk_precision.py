"""Regression tests for exact risk-policy requirements."""

import unittest
from dataclasses import replace

import numpy as np
import pandas as pd

from src.business_config import (
    DEFAULT_SCENARIO,
    required_high_risk_selections,
)

from src.optimization import (
    solve_milp,
    InfeasibleScenarioError,
)

from src.business_planner import run_business_plan
from src.sensitivity import analyze_capacity


class TestRiskPrecision(unittest.TestCase):

    def test_exact_decimal_boundaries(self):

        cases = [
            (0.14, 100, 14),
            (0.28, 100, 28),
            (0.07, 100, 7),
            (0.56, 100, 56),
            (0.60, 59, 36),
            (0.70, 53, 38),
            (0.33, 3, 1),
            (0.01, 1, 1),
            (0.0, 100, 0),
            (1.0, 100, 100),
            (0.70, 0, 0),
        ]

        for coverage, count, expected in cases:
            with self.subTest(
                coverage=coverage,
                count=count,
            ):
                self.assertEqual(
                    required_high_risk_selections(
                        coverage, count
                    ),
                    expected,
                )

    def test_invalid_coverage(self):

        for value in [
            -0.1,
            1.1,
            np.nan,
            np.inf,
            True,
        ]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    required_high_risk_selections(
                        value, 100
                    )

    def test_invalid_count(self):

        for count in [-1, 1.5, True, np.nan]:
            with self.subTest(count=count):
                with self.assertRaises(ValueError):
                    required_high_risk_selections(
                        0.14, count
                    )

    def test_exact_capacity_feasibility(self):

        df = pd.DataFrame({
            "expected_net_benefit": np.full(100, 100.0),
            "maintenance_hours": np.full(100, 2.0),
            "high_risk": np.ones(100, dtype=int),
        })

        scenario = replace(
            DEFAULT_SCENARIO,
            min_high_risk_coverage=0.14,
            max_selections=14,
            max_hours=28,
        )

        selected = solve_milp(
            df,
            enforce_risk=True,
            scenario=scenario,
        )

        self.assertEqual(int(selected.sum()), 14)

        self.assertEqual(
            float(
                df["maintenance_hours"].to_numpy()
                @ selected
            ),
            28.0,
        )

    def test_genuinely_infeasible_capacity(self):

        df = pd.DataFrame({
            "expected_net_benefit": np.full(100, 100.0),
            "maintenance_hours": np.full(100, 2.0),
            "high_risk": np.ones(100, dtype=int),
        })

        scenario = replace(
            DEFAULT_SCENARIO,
            min_high_risk_coverage=0.14,
            max_selections=13,
            max_hours=28,
        )

        with self.assertRaises(InfeasibleScenarioError):
            solve_milp(
                df,
                enforce_risk=True,
                scenario=scenario,
            )

    def test_planner_and_sensitivity_consistency(self):

        candidates = pd.DataFrame({
            "recording_index": np.arange(100),
            "Pump_ID": ["id_00"] * 100,
            "p_abnormal": np.full(100, 0.9),
            "condition_severity": np.full(100, 2.0),
            "severity_normalized": np.full(100, 0.2),
            "actual_abnormal": np.ones(100, dtype=int),
        })

        scenario = replace(
            DEFAULT_SCENARIO,
            min_high_risk_coverage=0.14,
            high_risk_threshold=0.8,
            max_selections=14,
            max_hours=28,
        )

        result = run_business_plan(
            candidates,
            scenario,
        )

        self.assertEqual(
            result["required_high_risk"], 14
        )

        self.assertIsNone(
            result["infeasible_reason"]
        )

        self.assertEqual(
            len(result["recommended_portfolio"]),
            14,
        )

        sensitivity = analyze_capacity(
            candidates,
            scenario,
            [26, 28, 30],
        )

        self.assertEqual(
            sensitivity["status"].tolist(),
            ["Infeasible", "Feasible", "Feasible"],
        )

        self.assertEqual(
            sensitivity["required_high_risk"].tolist(),
            [14, 14, 14],
        )


if __name__ == "__main__":
    unittest.main()
