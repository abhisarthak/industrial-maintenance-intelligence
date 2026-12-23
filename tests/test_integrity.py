"""Regression tests for analytical integrity safeguards."""

import json
import shutil
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from src.config import (
    DATASET_PATH,
    MODELS_DIR,
    LABEL_MAPPING,
    NORMAL_CLASS,
    ABNORMAL_CLASS,
    FEATURE_COLUMNS,
    HIGH_RISK_THRESHOLD,
)

from src.dataset_split import load_verified_split

from src.prediction_validation import (
    load_verified_predictions,
)

from src.economic_validation import (
    load_verified_economic_candidates,
    validate_economic_candidates,
)

from src.publication import (
    atomic_json_write,
    resolve_published_results,
    verify_run,
    RUNS_DIR,
    CURRENT_POINTER,
)


class TestAnalyticalIntegrity(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.predictions = load_verified_predictions()

        cls.candidates = (
            load_verified_economic_candidates()
        )

        cls.X_train, cls.X_test, cls.y_train, cls.y_test = (
            load_verified_split()
        )

    def test_canonical_label_mapping(self):

        self.assertEqual(
            LABEL_MAPPING,
            {"normal": 0, "abnormal": 1}
        )

        self.assertEqual(NORMAL_CLASS, 0)
        self.assertEqual(ABNORMAL_CLASS, 1)

    def test_permanent_split_dimensions(self):

        self.assertEqual(
            self.X_train.shape,
            (694, 18)
        )

        self.assertEqual(
            self.X_test.shape,
            (174, 18)
        )

    def test_train_test_separation(self):

        self.assertFalse(
            set(self.X_train.index)
            & set(self.X_test.index)
        )

        self.assertEqual(
            len(set(self.X_train.index)
                | set(self.X_test.index)),
            868
        )

    def test_feature_order(self):

        self.assertEqual(
            list(self.X_train.columns),
            FEATURE_COLUMNS
        )

        self.assertEqual(
            list(self.X_test.columns),
            FEATURE_COLUMNS
        )

    def test_saved_model_canonical_semantics(self):

        artifact = joblib.load(
            MODELS_DIR / "random_forest_baseline.joblib"
        )

        self.assertEqual(
            artifact["label_mapping"],
            LABEL_MAPPING
        )

        self.assertEqual(
            artifact["abnormal_class"],
            ABNORMAL_CLASS
        )

        self.assertEqual(
            list(artifact["model"].classes_),
            [NORMAL_CLASS, ABNORMAL_CLASS]
        )

    def test_probability_normalization(self):

        np.testing.assert_allclose(
            self.predictions[
                ["p_abnormal", "p_normal"]
            ].sum(axis=1),
            1.0,
            atol=1e-10,
            rtol=0
        )

    def test_high_risk_threshold(self):

        np.testing.assert_array_equal(
            self.candidates["high_risk"],
            (
                self.candidates["p_abnormal"]
                >= HIGH_RISK_THRESHOLD
            ).astype(int)
        )

    def reject_corruption(self, column, value):

        corrupted = self.candidates.copy(deep=True)

        corrupted.loc[0, column] = value

        with self.assertRaises(
            (ValueError, AssertionError)
        ):

            validate_economic_candidates(corrupted)

    def test_reject_corrupted_failure_cost(self):

        self.reject_corruption(
            "failure_cost",
            self.candidates.loc[0, "failure_cost"] + 1000
        )

    def test_reject_corrupted_duration(self):

        self.reject_corruption(
            "maintenance_hours",
            99
        )

    def test_reject_corrupted_net_benefit(self):

        self.reject_corruption(
            "expected_net_benefit",
            self.candidates.loc[
                0, "expected_net_benefit"
            ] + 500
        )

    def test_reject_corrupted_risk_flag(self):

        self.reject_corruption(
            "high_risk",
            1 - self.candidates.loc[0, "high_risk"]
        )

    def test_reject_invalid_probability(self):

        self.reject_corruption(
            "p_abnormal",
            1.5
        )

    def test_reject_duplicate_identifier(self):

        self.reject_corruption(
            "recording_index",
            self.candidates.loc[1, "recording_index"]
        )


class TestPublicationIntegrity(unittest.TestCase):

    def test_atomic_json_round_trip(self):

        with tempfile.TemporaryDirectory() as temp:

            path = Path(temp) / "pointer.json"

            expected = {
                "run_id": "a" * 32
            }

            atomic_json_write(path, expected)

            self.assertEqual(
                json.loads(path.read_text()),
                expected
            )

            self.assertEqual(
                len(list(Path(temp).iterdir())),
                1
            )

    def test_reject_corrupted_published_artifact(self):

        if not CURRENT_POINTER.exists():

            self.skipTest(
                "No local published run available"
            )

        results = resolve_published_results()
        published = results.parent

        with tempfile.TemporaryDirectory() as temp:

            copied = Path(temp) / published.name

            shutil.copytree(published, copied)

            verify_run(copied)

            target = (
                copied
                / "results/economic_candidates.csv"
            )

            with target.open("a") as f:

                f.write("\nCORRUPTED")

            with self.assertRaisesRegex(
                ValueError,
                "Artifact fingerprint mismatch"
            ):

                verify_run(copied)


if __name__ == "__main__":

    unittest.main()
