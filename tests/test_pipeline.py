"""Regression tests for the maintenance decision system."""

import json
import unittest

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import confusion_matrix

from src.data_validation import (
    ROOT,
    FEATURE_COLUMNS,
    validate_dataset,
)


class TestMaintenancePipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.df = validate_dataset(check_audio=False)

        cls.predictions = pd.read_csv(
            ROOT / "results/verified_test_predictions.csv"
        )

        cls.candidates = pd.read_csv(
            ROOT / "results/verified_maintenance_candidates.csv"
        )

        cls.portfolio = pd.read_csv(
            ROOT / "results/verified_maintenance_portfolio.csv"
        )

        cls.strategies = pd.read_csv(
            ROOT / "results/verified_strategy_comparison.csv"
        )

        with open(
            ROOT / "results/verified_model_metrics.json"
        ) as f:
            cls.metrics = json.load(f)

        with open(
            ROOT / "results/verified_optimization_metrics.json"
        ) as f:
            cls.kpis = json.load(f)

    def test_dataset_integrity(self):

        self.assertEqual(len(self.df), 868)
        self.assertEqual(len(FEATURE_COLUMNS), 18)

    def test_abnormal_label_mapping(self):

        expected = (
            self.predictions["Condition"] == "abnormal"
        ).astype(int)

        np.testing.assert_array_equal(
            expected,
            self.predictions["actual_abnormal"]
        )

    def test_probability_bounds(self):

        self.assertTrue(
            self.predictions["p_abnormal"].between(0, 1).all()
        )

        np.testing.assert_allclose(
            self.predictions["p_abnormal"]
            + self.predictions["p_normal"],
            1.0
        )

    def test_model_probability_semantics(self):

        artifact = joblib.load(
            ROOT / "models/random_forest_baseline.joblib"
        )

        model = artifact["model"]

        abnormal_class = artifact["label_mapping"]["abnormal"]

        class_index = list(model.classes_).index(
            abnormal_class
        )

        X = self.df.loc[
            self.predictions["recording_index"],
            FEATURE_COLUMNS
        ]

        probabilities = model.predict_proba(X)[:, class_index]

        np.testing.assert_allclose(
            probabilities,
            self.predictions["p_abnormal"],
            atol=1e-10
        )

    def test_historical_model_performance(self):

        self.assertAlmostEqual(
            self.metrics["accuracy"],
            0.8850574712643678,
            places=6
        )

        self.assertAlmostEqual(
            self.metrics["recall"],
            0.9120879120879121,
            places=6
        )

        self.assertAlmostEqual(
            self.metrics["roc_auc"],
            0.9596848934198332,
            places=6
        )

    def test_confusion_matrix(self):

        matrix = confusion_matrix(
            self.predictions["actual_abnormal"],
            self.predictions["predicted_abnormal"],
            labels=[0, 1]
        )

        np.testing.assert_array_equal(
            matrix,
            [[71, 12], [8, 83]]
        )

    def test_economic_consistency(self):

        expected = (
            self.candidates["p_abnormal"]
            * self.candidates["failure_cost"]
            - self.candidates["maintenance_cost"]
        )

        np.testing.assert_allclose(
            expected,
            self.candidates["expected_net_benefit"]
        )

    def test_portfolio_constraints(self):

        self.assertLessEqual(len(self.portfolio), 37)

        self.assertLessEqual(
            self.portfolio["maintenance_hours"].sum(),
            148
        )

        minimum_risk = int(np.ceil(
            0.60 * self.candidates["high_risk"].sum()
        ))

        self.assertGreaterEqual(
            self.portfolio["high_risk"].sum(),
            minimum_risk
        )

        self.assertFalse(
            self.portfolio["recording_index"].duplicated().any()
        )

    def test_portfolio_membership(self):

        expected = set(
            self.candidates.loc[
                self.candidates["selected"] == 1,
                "recording_index"
            ]
        )

        actual = set(self.portfolio["recording_index"])

        self.assertEqual(expected, actual)

    def test_optimization_benchmark(self):

        self.assertEqual(len(self.portfolio), 37)

        self.assertEqual(
            self.portfolio["actual_abnormal"].sum(),
            36
        )

        self.assertAlmostEqual(
            self.portfolio["expected_net_benefit"].sum(),
            2101517.097786164,
            places=2
        )

    def test_kpi_consistency(self):

        self.assertAlmostEqual(
            self.kpis["net_benefit"],
            self.portfolio["expected_net_benefit"].sum(),
            places=2
        )

        self.assertEqual(
            self.kpis["selected_candidates"],
            len(self.portfolio)
        )

        self.assertEqual(
            self.kpis["abnormal_selected"],
            self.portfolio["actual_abnormal"].sum()
        )

    def test_milp_dominates_greedy_strategies(self):

        strategies = self.strategies.set_index("strategy")

        optimum = strategies.loc[
            "Economic MILP", "net_benefit"
        ]

        for name in [
            "ML probability ranking",
            "Economic ranking",
            "Benefit per hour ranking",
        ]:

            self.assertGreaterEqual(
                optimum + 1e-6,
                strategies.loc[name, "net_benefit"]
            )

    def test_strategy_improvement(self):

        self.assertAlmostEqual(
            self.kpis["improvement_vs_ml_pct"],
            8.402814435627052,
            places=5
        )


if __name__ == "__main__":
    unittest.main()
