"""Validate economic candidates before optimization."""

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler

from src.config import (
    RESULTS_DIR,
    TESTING_RECORDINGS,
    BASE_FAILURE_COST,
    BASE_MAINTENANCE_COST,
    MAINTENANCE_SEVERITY_MULTIPLIER,
    SEVERITY_THRESHOLDS,
    MAINTENANCE_DURATION_HOURS,
    HIGH_RISK_THRESHOLD,
)

from src.dataset_split import (
    load_verified_split,
    require,
)

from src.prediction_validation import (
    load_verified_predictions,
    PREDICTION_COLUMNS,
)


ECONOMIC_COLUMNS = [
    "condition_severity",
    "severity_normalized",
    "failure_cost",
    "maintenance_cost",
    "maintenance_hours",
    "expected_loss_proxy",
    "expected_net_benefit",
    "benefit_per_hour",
    "high_risk",
]

ECONOMIC_TOLERANCE = 1e-7


def validate_economic_candidates(candidates):

    predictions = load_verified_predictions()

    _, X_test, _, _ = load_verified_split()

    require(
        list(candidates.columns)
        == PREDICTION_COLUMNS + ECONOMIC_COLUMNS,
        "Unexpected economic candidate schema"
    )

    require(
        len(candidates) == TESTING_RECORDINGS,
        "Unexpected economic candidate count"
    )

    require(
        not candidates.isna().any().any(),
        "Missing economic candidate values"
    )

    require(
        candidates["recording_index"].is_unique,
        "Duplicate economic candidate identifiers"
    )

    pd.testing.assert_frame_equal(
        candidates[PREDICTION_COLUMNS].reset_index(drop=True),
        predictions.reset_index(drop=True),
        check_exact=True
    )

    numeric = candidates[
        ECONOMIC_COLUMNS
    ].to_numpy(dtype=float)

    require(
        np.isfinite(numeric).all(),
        "Non-finite economic values"
    )

    # Reconstruct severity from verified features.
    scaled = StandardScaler().fit_transform(X_test)

    severity = np.linalg.norm(scaled, axis=1)

    severity_range = severity.max() - severity.min()

    require(
        severity_range > 0,
        "Invalid severity range"
    )

    normalized = (
        severity - severity.min()
    ) / severity_range

    failure_cost = BASE_FAILURE_COST * (
        1 + normalized
    )

    maintenance_cost = BASE_MAINTENANCE_COST * (
        1 + MAINTENANCE_SEVERITY_MULTIPLIER
        * normalized
    )

    hours = np.select(
        [
            severity <= threshold
            for threshold in SEVERITY_THRESHOLDS
        ],
        list(MAINTENANCE_DURATION_HOURS[:-1]),
        default=MAINTENANCE_DURATION_HOURS[-1]
    )

    p = predictions["p_abnormal"].to_numpy()

    expected_loss = p * failure_cost

    benefit = expected_loss - maintenance_cost

    expected = {
        "condition_severity": severity,
        "severity_normalized": normalized,
        "failure_cost": failure_cost,
        "maintenance_cost": maintenance_cost,
        "expected_loss_proxy": expected_loss,
        "expected_net_benefit": benefit,
        "benefit_per_hour": benefit / hours,
    }

    for column, values in expected.items():

        np.testing.assert_allclose(
            candidates[column].to_numpy(),
            values,
            atol=ECONOMIC_TOLERANCE,
            rtol=0,
            err_msg=f"Economic inconsistency: {column}"
        )

    np.testing.assert_array_equal(
        candidates["maintenance_hours"].to_numpy(),
        hours
    )

    np.testing.assert_array_equal(
        candidates["high_risk"].to_numpy(),
        (p >= HIGH_RISK_THRESHOLD).astype(int)
    )

    return candidates


def load_verified_economic_candidates():

    candidates = pd.read_csv(
        RESULTS_DIR / "economic_candidates.csv"
    )

    return validate_economic_candidates(candidates)


if __name__ == "__main__":

    candidates = load_verified_economic_candidates()

    print("\nECONOMIC ARTIFACT VALIDATION: PASS")
    print("Candidates:", len(candidates))
    print("Prediction consistency: PASS")
    print("Severity consistency: PASS")
    print("Cost consistency: PASS")
    print("Maintenance duration: PASS")
    print("Expected loss consistency: PASS")
    print("Net benefit consistency: PASS")
    print("Benefit per hour consistency: PASS")
    print("High-risk classification: PASS")
