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


from src.business_config import (
    BusinessScenario,
    DEFAULT_SCENARIO,
)


def calculate_scenario_economics(
    candidates,
    scenario=DEFAULT_SCENARIO,
):
    """Recalculate economics without modifying input data or files."""

    if not isinstance(scenario, BusinessScenario):
        raise TypeError("Expected a BusinessScenario")

    required = [
        "recording_index",
        "p_abnormal",
        "condition_severity",
        "severity_normalized",
    ]

    missing = [
        column for column in required
        if column not in candidates.columns
    ]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if candidates.empty:
        raise ValueError("No maintenance candidates")

    result = candidates.copy(deep=True)

    if (
        result["recording_index"].isna().any()
        or not result["recording_index"].is_unique
    ):
        raise ValueError("Invalid candidate identifiers")

    p = result["p_abnormal"].to_numpy(dtype=float)

    severity = result[
        "condition_severity"
    ].to_numpy(dtype=float)

    normalized = result[
        "severity_normalized"
    ].to_numpy(dtype=float)

    if not np.isfinite(
        np.column_stack([p, severity, normalized])
    ).all():
        raise ValueError("Non-finite analytical inputs")

    if not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Invalid abnormality probabilities")

    if not (severity >= 0).all():
        raise ValueError("Negative acoustic severity")

    if not (
        (normalized >= 0) & (normalized <= 1)
    ).all():
        raise ValueError("Invalid normalized severity")

    with np.errstate(
        over="raise",
        invalid="raise",
        divide="raise",
    ):
        result["failure_cost"] = (
            scenario.base_failure_cost
            * (1 + normalized)
        )

        result["maintenance_cost"] = (
            scenario.base_maintenance_cost
            * (
                1
                + scenario.maintenance_severity_multiplier
                * normalized
            )
        )

        result["maintenance_hours"] = np.select(
            [
                severity <= threshold
                for threshold in scenario.severity_thresholds
            ],
            list(scenario.maintenance_duration_hours[:-1]),
            default=scenario.maintenance_duration_hours[-1],
        )

        result["expected_loss_proxy"] = (
            p * result["failure_cost"]
        )

        result["expected_net_benefit"] = (
            result["expected_loss_proxy"]
            - result["maintenance_cost"]
        )

        result["benefit_per_hour"] = (
            result["expected_net_benefit"]
            / result["maintenance_hours"]
        )

        result["high_risk"] = (
            p >= scenario.high_risk_threshold
        ).astype(int)

    calculated_columns = [
        "failure_cost",
        "maintenance_cost",
        "maintenance_hours",
        "expected_loss_proxy",
        "expected_net_benefit",
        "benefit_per_hour",
        "high_risk",
    ]

    if not np.isfinite(
        result[calculated_columns].to_numpy(dtype=float)
    ).all():
        raise ValueError("Non-finite economic results")

    return result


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

    candidates = calculate_scenario_economics(candidates)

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
