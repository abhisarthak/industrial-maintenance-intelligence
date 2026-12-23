"""Smoke and integration tests for the Streamlit dashboard."""

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]


class TestDashboard(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.app = AppTest.from_file(
            str(ROOT / "notebooks/app.py"),
            default_timeout=30
        ).run()

    def test_dashboard_execution(self):

        self.assertEqual(
            len(self.app.exception),
            0
        )

    def test_dashboard_title(self):

        self.assertEqual(
            self.app.title[0].value,
            "Industrial Pump Maintenance Decision Support"
        )

    def test_dashboard_kpis(self):

        metrics = {
            item.label: item.value
            for item in self.app.metric
        }

        expected = {
            "Candidate recordings": "174",
            "Selected candidates": "37",
            "Maintenance hours": "148/148",
            "Selection precision": "97.30%",
            "Improvement vs ML ranking": "8.40%",
            "Abnormality coverage": "39.56%",
            "High-risk coverage": "62.71%",
            "Accuracy": "88.51%",
            "Recall": "91.21%"
        }

        for name, value in expected.items():

            self.assertEqual(
                metrics[name],
                value,
                msg=f"Incorrect dashboard KPI: {name}"
            )

    def test_dashboard_sections(self):

        headers = [
            item.value
            for item in self.app.header
        ]

        for section in [
            "Executive Summary",
            "Machine Learning Performance",
            "Maintenance Strategy Comparison",
            "Selected Maintenance Portfolio",
            "Explainable AI — SHAP"
        ]:

            self.assertIn(section, headers)


if __name__ == "__main__":
    unittest.main()
