"""Interactive business dashboard regression tests."""

import io
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from streamlit.testing.v1 import AppTest


class TestBusinessDashboard(unittest.TestCase):

    def setUp(self):

        app_path = (
            Path(__file__).resolve().parents[1]
            / "notebooks"
            / "app.py"
        )

        self.assertTrue(
            app_path.is_file(),
            f"Dashboard not found: {app_path}",
        )

        self.app = AppTest.from_file(
            str(app_path),
            default_timeout=60,
        ).run()

        self.assert_no_exception()

    def assert_no_exception(self):

        self.assertEqual(
            len(self.app.exception),
            0,
            str(self.app.exception),
        )

    def number(self, label, value):

        matches = [
            widget
            for widget in self.app.number_input
            if widget.label == label
        ]

        self.assertEqual(len(matches), 1)

        matches[0].set_value(value)

    def slider(self, label, value):

        matches = [
            widget
            for widget in self.app.slider
            if widget.label == label
        ]

        self.assertEqual(len(matches), 1)

        matches[0].set_value(value)

    def click(self, label):

        matches = [
            widget
            for widget in self.app.button
            if widget.label == label
        ]

        self.assertEqual(len(matches), 1)

        matches[0].click().run()

        self.assert_no_exception()

    def submit(self):

        self.click(
            "Generate optimal maintenance plan"
        )

        return self.app.session_state[
            "business_planner_result"
        ]

    def configure_custom(self):

        self.number(
            "Base failure consequence (INR)",
            150000.0,
        )

        self.number(
            "Base maintenance cost (INR)",
            12000.0,
        )

        self.number(
            "Available maintenance hours",
            200.0,
        )

        self.number(
            "Maximum maintenance selections",
            45,
        )

        self.slider(
            "High-risk probability threshold (%)",
            85,
        )

        self.slider(
            "Minimum high-risk coverage (%)",
            70,
        )

    def test_initial_application(self):

        self.assertEqual(
            [tab.label for tab in self.app.tabs],
            [
                "Business Planner",
                "Historical Results",
                "ML & Explainability",
            ],
        )

        self.assertEqual(
            len(self.app.number_input), 17
        )

        self.assertEqual(
            len(self.app.slider), 2
        )

        self.assertEqual(
            len(self.app.checkbox), 4
        )

    def test_default_business_scenario(self):

        result = self.submit()

        portfolio = result["recommended_portfolio"]

        self.assertIsNotNone(portfolio)

        self.assertEqual(len(portfolio), 37)

        self.assertAlmostEqual(
            portfolio["maintenance_hours"].sum(),
            148,
        )

        self.assertAlmostEqual(
            portfolio["expected_net_benefit"].sum(),
            2101517.097786164,
            places=5,
        )

        self.assertEqual(
            result["required_high_risk"], 36
        )

        self.assertEqual(
            portfolio["high_risk"].sum(), 37
        )

    def test_custom_financial_scenario(self):

        self.configure_custom()

        result = self.submit()

        portfolio = result["recommended_portfolio"]

        self.assertIsNotNone(portfolio)

        self.assertEqual(len(portfolio), 45)

        self.assertAlmostEqual(
            portfolio["maintenance_hours"].sum(),
            200,
        )

        self.assertAlmostEqual(
            portfolio["expected_net_benefit"].sum(),
            8065065.147734342,
            places=5,
        )

        self.assertEqual(
            result["required_high_risk"], 38
        )

        self.assertGreaterEqual(
            portfolio["high_risk"].sum(), 38
        )

    def test_equipment_specific_costs(self):

        self.app.checkbox(
            key="business_override_id_06"
        ).set_value(True)

        self.app.number_input(
            key="business_failure_id_06"
        ).set_value(500000.0)

        self.app.number_input(
            key="business_maintenance_id_06"
        ).set_value(25000.0)

        result = self.submit()

        self.assertIn(
            "id_06",
            result["pump_overrides"],
        )

        portfolio = result["recommended_portfolio"]

        self.assertIsNotNone(portfolio)

        local = portfolio.loc[
            portfolio["Pump_ID"] == "id_06"
        ]

        self.assertFalse(local.empty)

        np.testing.assert_allclose(
            local["failure_cost"],
            500000 * (
                1 + local["severity_normalized"]
            ),
        )

        np.testing.assert_allclose(
            local["maintenance_cost"],
            25000 * (
                1 + 0.5 * local["severity_normalized"]
            ),
        )

    def test_infeasible_risk_policy(self):

        self.number(
            "Maximum maintenance selections", 10
        )

        result = self.submit()

        self.assertIsNone(
            result["recommended_portfolio"]
        )

        self.assertIsNotNone(
            result["infeasible_reason"]
        )

        self.assertTrue(
            any(
                "No maintenance portfolio satisfies"
                in error.value
                for error in self.app.error
            )
        )

    def test_zero_capacity(self):

        self.number(
            "Available maintenance hours", 0.0
        )

        self.number(
            "Maximum maintenance selections", 0
        )

        self.slider(
            "Minimum high-risk coverage (%)", 0
        )

        result = self.submit()

        portfolio = result["recommended_portfolio"]

        self.assertIsNotNone(portfolio)

        self.assertTrue(portfolio.empty)

        self.assertEqual(
            portfolio["expected_net_benefit"].sum(),
            0,
        )

    def test_repeated_scenario_submission(self):

        initial = self.submit()

        self.assertEqual(
            len(initial["recommended_portfolio"]),
            37,
        )

        self.configure_custom()

        updated = self.submit()

        self.assertEqual(
            len(updated["recommended_portfolio"]),
            45,
        )

        self.assertEqual(
            updated["scenario"]["base_failure_cost"],
            150000,
        )

        self.assertEqual(
            updated["scenario"]["max_hours"],
            200,
        )

    def test_capacity_sensitivity_and_reset(self):

        self.submit()

        self.number(
            "Minimum capacity (hours)", 100.0
        )

        self.number(
            "Maximum capacity (hours)", 180.0
        )

        self.number(
            "Capacity increment (hours)", 20.0
        )

        self.click(
            "Analyze maintenance capacity"
        )

        analysis = self.app.session_state[
            "capacity_sensitivity_result"
        ]

        self.assertEqual(
            analysis["available_hours"].tolist(),
            [100, 120, 140, 148, 160, 180],
        )

        feasible = analysis.loc[
            analysis["status"] == "Feasible"
        ]

        self.assertFalse(feasible.empty)

        self.assertTrue(
            (
                feasible["used_hours"]
                <= feasible["available_hours"] + 1e-8
            ).all()
        )

        self.assertTrue(
            (
                feasible["net_benefit"]
                .diff()
                .dropna() >= -1e-5
            ).all()
        )

        self.configure_custom()

        self.submit()

        self.assertNotIn(
            "capacity_sensitivity_result",
            self.app.session_state,
        )

    def test_export_payload_round_trip(self):

        result = self.submit()

        portfolio = result["recommended_portfolio"]

        restored = pd.read_csv(
            io.StringIO(
                portfolio.to_csv(index=False)
            )
        )

        self.assertEqual(
            restored["recording_index"].tolist(),
            portfolio["recording_index"].tolist(),
        )

        np.testing.assert_allclose(
            restored["expected_net_benefit"],
            portfolio["expected_net_benefit"],
        )

        comparison = result["comparison"]

        restored_comparison = pd.read_csv(
            io.StringIO(
                comparison.to_csv(index=False)
            )
        )

        self.assertEqual(
            restored_comparison["strategy"].tolist(),
            comparison["strategy"].tolist(),
        )

        np.testing.assert_allclose(
            restored_comparison["net_benefit"],
            comparison["net_benefit"],
        )

        assumptions = json.loads(
            json.dumps({
                "scenario": result["scenario"],
                "pump_overrides": result["pump_overrides"],
            }, allow_nan=False)
        )

        self.assertEqual(
            assumptions["scenario"]["max_hours"],
            148,
        )

        self.assertEqual(
            assumptions["scenario"]["base_failure_cost"],
            50000,
        )

        self.assertEqual(
            assumptions["pump_overrides"],
            {},
        )

    def test_historical_results_preserved(self):

        historical = {
            metric.label: metric.value
            for metric in self.app.metric
        }

        self.configure_custom()

        self.submit()

        for label in [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 score",
            "ROC-AUC",
            "Candidate recordings",
        ]:

            matches = [
                metric.value
                for metric in self.app.metric
                if metric.label == label
            ]

            self.assertIn(
                historical[label],
                matches,
            )

        benefits = [
            metric.value
            for metric in self.app.metric
            if metric.label == "Modeled net benefit"
        ]

        self.assertIn(
            historical["Modeled net benefit"],
            benefits,
        )


if __name__ == "__main__":
    unittest.main()
