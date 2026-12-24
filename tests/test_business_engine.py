"""Permanent regression tests for business decision support."""

import unittest
from dataclasses import replace
from itertools import product

import numpy as np
import pandas as pd

from src.business_config import (
    BusinessScenario,
    DEFAULT_SCENARIO,
)

from src.economic_model import (
    calculate_scenario_economics,
)

from src.business_planner import (
    PumpCostOverride,
    calculate_business_candidates,
    run_business_plan,
)

from src.optimization import (
    solve_milp,
    InfeasibleScenarioError,
)

from src.sensitivity import analyze_capacity
from src.dashboard_formatting import format_inr


def make_candidates():
    """Small deterministic dataset with known economics."""

    return pd.DataFrame({
        "recording_index": [101, 102, 103, 104],
        "Pump_ID": ["A", "A", "B", "B"],
        "Condition": [
            "abnormal", "normal",
            "abnormal", "abnormal",
        ],
        "Filename": [
            "a1.wav", "a2.wav",
            "b1.wav", "b2.wav",
        ],
        "actual_abnormal": [1, 0, 1, 1],
        "predicted_abnormal": [1, 0, 1, 1],
        "p_abnormal": [0.95, 0.20, 0.85, 0.60],
        "p_normal": [0.05, 0.80, 0.15, 0.40],
        "condition_severity": [2.0, 3.5, 5.0, 7.0],
        "severity_normalized": [0.0, 0.25, 0.5, 1.0],
    })


def make_scenario():
    return replace(
        DEFAULT_SCENARIO,
        max_hours=8,
        max_selections=2,
        high_risk_threshold=0.8,
        min_high_risk_coverage=0.5,
    )


class TestBusinessConfiguration(unittest.TestCase):

    def test_default_configuration(self):
        scenario = BusinessScenario()

        self.assertEqual(scenario.base_failure_cost, 50000)
        self.assertEqual(scenario.base_maintenance_cost, 6000)
        self.assertEqual(scenario.max_hours, 148)
        self.assertEqual(scenario.max_selections, 37)

    def test_invalid_configuration(self):
        invalid = [
            {"base_failure_cost": -1},
            {"base_maintenance_cost": -1},
            {"max_hours": -1},
            {"max_hours": float("nan")},
            {"max_hours": float("inf")},
            {"max_selections": 2.5},
            {"max_selections": True},
            {"max_selections": -1},
            {"high_risk_threshold": 1.1},
            {"min_high_risk_coverage": -0.1},
            {"maintenance_severity_multiplier": -1},
            {"maintenance_duration_hours": (0, 4, 6, 8)},
            {"severity_thresholds": (4, 3, 6)},
        ]

        for values in invalid:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    BusinessScenario(**values)

    def test_zero_capacity_allowed(self):
        scenario = replace(
            DEFAULT_SCENARIO,
            max_hours=0,
            max_selections=0,
        )

        self.assertEqual(scenario.max_hours, 0)

    def test_invalid_pump_cost(self):
        with self.assertRaises(ValueError):
            PumpCostOverride(-100, 6000)

        with self.assertRaises(ValueError):
            PumpCostOverride(50000, float("inf"))


class TestBusinessEconomics(unittest.TestCase):

    def setUp(self):
        self.candidates = make_candidates()
        self.scenario = make_scenario()

    def test_exact_economic_calculations(self):
        result = calculate_scenario_economics(
            self.candidates, self.scenario
        )

        np.testing.assert_allclose(
            result["failure_cost"],
            [50000, 62500, 75000, 100000],
        )

        np.testing.assert_allclose(
            result["maintenance_cost"],
            [6000, 6750, 7500, 9000],
        )

        np.testing.assert_allclose(
            result["expected_net_benefit"],
            [41500, 5750, 56250, 51000],
        )

        np.testing.assert_array_equal(
            result["maintenance_hours"],
            [2, 4, 6, 8],
        )

        np.testing.assert_array_equal(
            result["high_risk"],
            [1, 0, 1, 0],
        )

    def test_cost_override_and_fallback(self):
        result = calculate_business_candidates(
            self.candidates,
            self.scenario,
            {"B": PumpCostOverride(100000, 12000)},
        )

        np.testing.assert_allclose(
            result["failure_cost"],
            [50000, 62500, 150000, 200000],
        )

        np.testing.assert_allclose(
            result["maintenance_cost"],
            [6000, 6750, 15000, 18000],
        )

    def test_original_data_unchanged(self):
        snapshot = self.candidates.copy(deep=True)

        calculate_business_candidates(
            self.candidates,
            self.scenario,
            {"B": PumpCostOverride(100000, 12000)},
        )

        pd.testing.assert_frame_equal(
            self.candidates, snapshot, check_exact=True
        )

    def test_unknown_pump_rejected(self):
        with self.assertRaises(ValueError):
            calculate_business_candidates(
                self.candidates,
                self.scenario,
                {"UNKNOWN": PumpCostOverride(100, 10)},
            )

    def test_invalid_override_type(self):
        with self.assertRaises(TypeError):
            calculate_business_candidates(
                self.candidates,
                self.scenario,
                {"A": 50000},
            )

    def test_shuffled_row_alignment(self):
        shuffled = self.candidates.iloc[
            [3, 0, 2, 1]
        ].copy()

        overrides = {
            "B": PumpCostOverride(100000, 12000)
        }

        expected = calculate_business_candidates(
            self.candidates, self.scenario, overrides
        )

        actual = calculate_business_candidates(
            shuffled, self.scenario, overrides
        )

        pd.testing.assert_frame_equal(
            expected.sort_index(),
            actual.sort_index(),
        )

    def test_invalid_probabilities(self):
        for probability in [-0.1, 1.1, np.nan, np.inf]:
            with self.subTest(probability=probability):
                bad = self.candidates.copy()
                bad.loc[0, "p_abnormal"] = probability

                with self.assertRaises(ValueError):
                    calculate_scenario_economics(
                        bad, self.scenario
                    )

    def test_duplicate_recording_rejected(self):
        bad = self.candidates.copy()
        bad.loc[1, "recording_index"] = 101

        with self.assertRaises(ValueError):
            calculate_scenario_economics(
                bad, self.scenario
            )

    def test_duration_boundaries(self):
        result = calculate_scenario_economics(
            self.candidates.assign(
                condition_severity=[3, 4.5, 6, 6.01]
            ),
            self.scenario,
        )

        np.testing.assert_array_equal(
            result["maintenance_hours"],
            [2, 4, 6, 8],
        )


class TestBusinessOptimization(unittest.TestCase):

    def setUp(self):
        self.candidates = make_candidates()
        self.scenario = make_scenario()

    def test_known_optimal_portfolio(self):
        result = run_business_plan(
            self.candidates, self.scenario
        )

        portfolio = result["recommended_portfolio"]

        self.assertEqual(
            set(portfolio["recording_index"]),
            {101, 103},
        )

        self.assertAlmostEqual(
            portfolio["expected_net_benefit"].sum(),
            97750,
            places=6,
        )

        self.assertEqual(
            portfolio["maintenance_hours"].sum(), 8
        )

    def test_independent_exhaustive_optimality(self):
        df = calculate_business_candidates(
            self.candidates, self.scenario
        )

        benefits = df["expected_net_benefit"].to_numpy()
        hours = df["maintenance_hours"].to_numpy()
        risk = df["high_risk"].to_numpy()

        required = 1
        feasible_objectives = []

        for bits in product([0, 1], repeat=len(df)):
            x = np.array(bits)

            if x.sum() > self.scenario.max_selections:
                continue

            if hours @ x > self.scenario.max_hours:
                continue

            if risk @ x < required:
                continue

            feasible_objectives.append(benefits @ x)

        selected = solve_milp(
            df,
            enforce_risk=True,
            scenario=self.scenario,
        )

        self.assertAlmostEqual(
            benefits @ selected,
            max(feasible_objectives),
            places=6,
        )

    def test_all_strategy_capacity_constraints(self):
        result = run_business_plan(
            self.candidates, self.scenario
        )

        self.assertEqual(len(result["portfolios"]), 5)

        for name, portfolio in result["portfolios"].items():
            with self.subTest(strategy=name):
                self.assertLessEqual(
                    len(portfolio),
                    self.scenario.max_selections,
                )

                self.assertLessEqual(
                    portfolio["maintenance_hours"].sum(),
                    self.scenario.max_hours + 1e-8,
                )

    def test_infeasible_selection_capacity(self):
        scenario = replace(
            self.scenario,
            max_selections=1,
            min_high_risk_coverage=1,
        )

        result = run_business_plan(
            self.candidates, scenario
        )

        self.assertIsNone(
            result["recommended_portfolio"]
        )

        self.assertIsNotNone(
            result["infeasible_reason"]
        )

        self.assertEqual(len(result["portfolios"]), 4)

    def test_infeasible_hour_capacity(self):
        scenario = replace(
            self.scenario,
            max_hours=1,
        )

        df = calculate_business_candidates(
            self.candidates, scenario
        )

        with self.assertRaises(InfeasibleScenarioError):
            solve_milp(df, scenario=scenario)

    def test_zero_capacity(self):
        scenario = replace(
            self.scenario,
            max_hours=0,
            max_selections=0,
            min_high_risk_coverage=0,
        )

        result = run_business_plan(
            self.candidates, scenario
        )

        self.assertTrue(
            result["recommended_portfolio"].empty
        )

        self.assertTrue(
            result["comparison"][
                "improvement_vs_ml_pct"
            ].isna().all()
        )

    def test_negative_optional_benefits(self):
        scenario = replace(
            self.scenario,
            base_failure_cost=0,
            min_high_risk_coverage=0,
        )

        result = run_business_plan(
            self.candidates, scenario
        )

        self.assertTrue(
            result["recommended_portfolio"].empty
        )

    def test_fractional_maintenance_hours(self):
        scenario = replace(
            self.scenario,
            max_hours=4.5,
            maintenance_duration_hours=(1.5, 3, 4, 5),
        )

        result = run_business_plan(
            self.candidates, scenario
        )

        self.assertLessEqual(
            result["recommended_portfolio"][
                "maintenance_hours"
            ].sum(),
            4.5 + 1e-8,
        )

    def test_no_high_risk_candidates(self):
        candidates = self.candidates.copy()
        candidates["p_abnormal"] = 0.5

        result = run_business_plan(
            candidates, self.scenario
        )

        self.assertEqual(result["required_high_risk"], 0)
        self.assertIsNotNone(
            result["recommended_portfolio"]
        )


class TestCapacitySensitivity(unittest.TestCase):

    def test_capacity_feasibility_boundary(self):
        result = analyze_capacity(
            make_candidates(),
            make_scenario(),
            [0, 1, 2, 4, 6, 8, 10],
        )

        self.assertEqual(
            result.iloc[0]["status"], "Infeasible"
        )

        feasible = result.loc[
            result["status"] == "Feasible"
        ]

        self.assertEqual(
            feasible["available_hours"].min(), 2
        )

        self.assertTrue(
            (
                feasible["used_hours"]
                <= feasible["available_hours"] + 1e-8
            ).all()
        )

    def test_objective_monotonicity(self):
        result = analyze_capacity(
            make_candidates(),
            make_scenario(),
            [2, 4, 6, 8, 10, 12],
        )

        self.assertTrue(
            (
                result["net_benefit"].diff().dropna()
                >= -1e-5
            ).all()
        )

    def test_sorted_unique_capacity_levels(self):
        result = analyze_capacity(
            make_candidates(),
            make_scenario(),
            [8, 2, 4, 8, 2],
        )

        self.assertEqual(
            result["available_hours"].tolist(),
            [2.0, 4.0, 8.0],
        )

    def test_all_infeasible(self):
        result = analyze_capacity(
            make_candidates(),
            make_scenario(),
            [0, 1],
        )

        self.assertTrue(
            (result["status"] == "Infeasible").all()
        )

        self.assertTrue(
            result["net_benefit"].isna().all()
        )

    def test_invalid_capacity_levels(self):
        for invalid in [
            [], [-1], [True], [np.nan], [np.inf]
        ]:
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    analyze_capacity(
                        make_candidates(),
                        make_scenario(),
                        invalid,
                    )

    def test_capacity_plateau(self):
        result = analyze_capacity(
            make_candidates(),
            make_scenario(),
            [8, 10, 12, 14, 16, 20],
        )

        np.testing.assert_allclose(
            result["net_benefit"],
            [
                97750,
                97750,
                97750,
                107250,
                107250,
                107250,
            ],
        )

        np.testing.assert_allclose(
            result["incremental_benefit"].iloc[1:],
            [0, 0, 9500, 0, 0],
        )

        self.assertAlmostEqual(
            result.iloc[-1]["incremental_benefit"],
            0,
        )

        self.assertEqual(
            result.iloc[-1]["used_hours"],
            14,
        )


class TestDashboardFormatting(unittest.TestCase):

    def test_currency_formatting(self):
        cases = [
            (15266103.977, "₹1.53 Cr"),
            (2101517.098, "₹21.02 L"),
            (2256527.34, "₹22.57 L"),
            (50000, "₹50.00 K"),
            (6000, "₹6.00 K"),
            (0, "₹0.00"),
            (-150000, "-₹1.50 L"),
            (np.nan, "N/A"),
            (np.inf, "N/A"),
        ]

        for value, expected in cases:
            with self.subTest(value=value):
                self.assertEqual(
                    format_inr(value), expected
                )


if __name__ == "__main__":
    unittest.main()
