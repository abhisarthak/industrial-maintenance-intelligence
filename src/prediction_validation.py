"""Validate canonical prediction artifacts."""

import numpy as np
import pandas as pd

from src.config import (
    DATASET_PATH,
    RESULTS_DIR,
    METADATA_COLUMNS,
    LABEL_MAPPING,
    NORMAL_CLASS,
    ABNORMAL_CLASS,
    CLASSIFICATION_THRESHOLD,
    PROBABILITY_TOLERANCE,
    TESTING_RECORDINGS,
)

from src.dataset_split import (
    load_verified_split,
    require,
)


PREDICTION_COLUMNS = [
    "recording_index",
    *METADATA_COLUMNS,
    "actual_abnormal",
    "predicted_abnormal",
    "p_abnormal",
    "p_normal",
]


def load_verified_predictions():

    _, X_test, _, y_test = load_verified_split()

    predictions = pd.read_csv(
        RESULTS_DIR / "verified_test_predictions.csv"
    )

    require(
        list(predictions.columns) == PREDICTION_COLUMNS,
        "Unexpected prediction schema"
    )

    require(
        len(predictions) == TESTING_RECORDINGS,
        "Unexpected prediction count"
    )

    require(
        not predictions.isna().any().any(),
        "Missing prediction values"
    )

    require(
        predictions["recording_index"].is_unique,
        "Duplicate prediction identifiers"
    )

    require(
        pd.api.types.is_integer_dtype(
            predictions["recording_index"]
        ),
        "Invalid recording index type"
    )

    np.testing.assert_array_equal(
        predictions["recording_index"].to_numpy(),
        X_test.index.to_numpy()
    )

    df = pd.read_csv(DATASET_PATH)

    expected_metadata = df.loc[
        X_test.index,
        METADATA_COLUMNS
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        predictions[METADATA_COLUMNS].reset_index(drop=True),
        expected_metadata
    )

    for column in [
        "actual_abnormal",
        "predicted_abnormal",
    ]:

        require(
            pd.api.types.is_integer_dtype(
                predictions[column]
            ),
            f"Invalid label type: {column}"
        )

        require(
            predictions[column].isin(
                [NORMAL_CLASS, ABNORMAL_CLASS]
            ).all(),
            f"Invalid binary labels: {column}"
        )

    probabilities = predictions[
        ["p_abnormal", "p_normal"]
    ].to_numpy(dtype=float)

    require(
        np.isfinite(probabilities).all(),
        "Non-finite probabilities"
    )

    require(
        ((probabilities >= 0)
         & (probabilities <= 1)).all(),
        "Probability outside valid bounds"
    )

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=PROBABILITY_TOLERANCE,
        rtol=0
    )

    expected_actual = predictions[
        "Condition"
    ].map(LABEL_MAPPING).to_numpy()

    np.testing.assert_array_equal(
        expected_actual,
        predictions["actual_abnormal"].to_numpy()
    )

    np.testing.assert_array_equal(
        y_test.to_numpy(),
        predictions["actual_abnormal"].to_numpy()
    )

    expected_predicted = np.where(
        predictions["p_abnormal"].to_numpy()
        >= CLASSIFICATION_THRESHOLD,
        ABNORMAL_CLASS,
        NORMAL_CLASS
    )

    np.testing.assert_array_equal(
        expected_predicted,
        predictions["predicted_abnormal"].to_numpy()
    )

    return predictions


if __name__ == "__main__":

    predictions = load_verified_predictions()

    print("PREDICTION ARTIFACT VALIDATION: PASS")
    print("Verified predictions:", len(predictions))
    print("Schema: PASS")
    print("Recording identifiers: PASS")
    print("Partition order: PASS")
    print("Metadata: PASS")
    print("Canonical labels: PASS")
    print("Probability bounds: PASS")
    print("Probability normalization: PASS")
    print("Classification threshold: PASS")
