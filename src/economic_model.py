"""Construct the historical maintenance economic scenario."""

import numpy as np
import pandas as pd

from src.prediction_validation import (
    load_verified_predictions,
)

from sklearn.preprocessing import StandardScaler

from src.data_validation import (
    ROOT,
    FEATURE_COLUMNS,
    validate_dataset,
)


from src.config import (
    RESULTS_DIR,
    BASE_FAILURE_COST,
    BASE_MAINTENANCE_COST,
    MAINTENANCE_SEVERITY_MULTIPLIER,
    SEVERITY_THRESHOLDS,
    MAINTENANCE_DURATION_HOURS,
    HIGH_RISK_THRESHOLD,
)


def build_economic_candidates():

    df = validate_dataset(check_audio=False)

    candidates = load_verified_predictions()

    if candidates["recording_index"].duplicated().any():
        raise ValueError("Duplicate candidate identifiers")

    if not candidates["p_abnormal"].between(0, 1).all():
        raise ValueError("Invalid abnormal probabilities")

    X = df.loc[
        candidates["recording_index"],
        FEATURE_COLUMNS
    ]

    expected_metadata = df.loc[
        candidates["recording_index"],
        ["Pump_ID", "Condition", "Filename"]
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        candidates[
            ["Pump_ID", "Condition", "Filename"]
        ].reset_index(drop=True),
        expected_metadata
    )

    # Historical candidate-relative severity model.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    severity = np.linalg.norm(
        X_scaled,
        axis=1
    )

    severity_min = severity.min()
    severity_max = severity.max()

    severity_range = severity_max - severity_min

    if severity_range <= 0:
        raise ValueError("Invalid severity range")

    severity_normalized = (
        (severity - severity_min)
        / severity_range
    )

    candidates["condition_severity"] = severity

    candidates["severity_normalized"] = (
        severity_normalized
    )

    candidates["failure_cost"] = (
        BASE_FAILURE_COST
        * (1 + severity_normalized)
    )

    candidates["maintenance_cost"] = (
        BASE_MAINTENANCE_COST
        * (1 + MAINTENANCE_SEVERITY_MULTIPLIER * severity_normalized)
    )

    candidates["maintenance_hours"] = pd.cut(
        severity,
        bins=[-np.inf, *SEVERITY_THRESHOLDS, np.inf],
        labels=list(MAINTENANCE_DURATION_HOURS)
    ).astype(int)

    candidates["expected_loss_proxy"] = (
        candidates["p_abnormal"]
        * candidates["failure_cost"]
    )

    candidates["expected_net_benefit"] = (
        candidates["expected_loss_proxy"]
        - candidates["maintenance_cost"]
    )

    candidates["benefit_per_hour"] = (
        candidates["expected_net_benefit"]
        / candidates["maintenance_hours"]
    )

    candidates["high_risk"] = (
        candidates["p_abnormal"] >= HIGH_RISK_THRESHOLD
    ).astype(int)

    candidates.to_csv(
        RESULTS_DIR / "economic_candidates.csv",
        index=False
    )

    print("\nECONOMIC MODEL: PASS")
    print("Candidate count:", len(candidates))
    print("High-risk candidates:",
          candidates["high_risk"].sum())

    print("\nSEVERITY SUMMARY")
    print(
        candidates[
            ["condition_severity",
             "severity_normalized"]
        ].describe()
    )

    print("\nMAINTENANCE HOURS DISTRIBUTION")
    print(
        candidates["maintenance_hours"]
        .value_counts()
        .sort_index()
    )

    print("\nECONOMIC SUMMARY")
    print(
        candidates[
            ["failure_cost",
             "maintenance_cost",
             "expected_loss_proxy",
             "expected_net_benefit"]
        ].describe().round(2)
    )

    return candidates


if __name__ == "__main__":
    build_economic_candidates()
