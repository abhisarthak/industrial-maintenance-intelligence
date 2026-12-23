"""Train and evaluate the canonical Random Forest model."""

import json

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    brier_score_loss,
    log_loss,
)

from src.config import (
    DATASET_PATH,
    DATASET_METADATA_PATH,
    SPLIT_MANIFEST_PATH,
    FEATURE_COLUMNS,
    METADATA_COLUMNS,
    LABEL_MAPPING,
    NORMAL_CLASS,
    ABNORMAL_CLASS,
    RANDOM_STATE,
    RF_PARAMETERS,
    CLASSIFICATION_THRESHOLD,
    PROBABILITY_TOLERANCE,
    MODELS_DIR,
    RESULTS_DIR,
)

from src.dataset_split import (
    load_verified_split,
    sha256_file,
    require,
)


def train_model():

    X_train, X_test, y_train, y_test = (
        load_verified_split()
    )

    model = RandomForestClassifier(
        **RF_PARAMETERS
    )

    model.fit(X_train, y_train)

    require(
        list(model.classes_)
        == [NORMAL_CLASS, ABNORMAL_CLASS],
        "Unexpected model class ordering"
    )

    probabilities = model.predict_proba(X_test)

    abnormal_index = list(model.classes_).index(
        ABNORMAL_CLASS
    )

    normal_index = list(model.classes_).index(
        NORMAL_CLASS
    )

    p_abnormal = probabilities[:, abnormal_index]
    p_normal = probabilities[:, normal_index]

    require(
        np.isfinite(probabilities).all(),
        "Non-finite model probabilities"
    )

    require(
        ((probabilities >= 0)
         & (probabilities <= 1)).all(),
        "Probabilities outside valid bounds"
    )

    require(
        np.allclose(
            p_abnormal + p_normal,
            1.0,
            atol=PROBABILITY_TOLERANCE,
            rtol=0
        ),
        "Probability normalization mismatch"
    )

    # Canonical semantics throughout:
    # Normal = 0, Abnormal = 1

    y_actual = y_test.to_numpy(dtype=int)

    y_pred = np.where(
        p_abnormal >= CLASSIFICATION_THRESHOLD,
        ABNORMAL_CLASS,
        NORMAL_CLASS
    ).astype(int)

    metrics = {
        "accuracy": float(
            accuracy_score(y_actual, y_pred)
        ),
        "precision": float(
            precision_score(
                y_actual,
                y_pred,
                pos_label=ABNORMAL_CLASS,
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_actual,
                y_pred,
                pos_label=ABNORMAL_CLASS,
                zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y_actual,
                y_pred,
                pos_label=ABNORMAL_CLASS,
                zero_division=0
            )
        ),
        "roc_auc": float(
            roc_auc_score(y_actual, p_abnormal)
        ),
        "brier_score": float(
            brier_score_loss(y_actual, p_abnormal)
        ),
        "log_loss": float(
            log_loss(
                y_actual,
                p_abnormal,
                labels=[NORMAL_CLASS, ABNORMAL_CLASS]
            )
        ),
        "confusion_matrix": confusion_matrix(
            y_actual,
            y_pred,
            labels=[NORMAL_CLASS, ABNORMAL_CLASS]
        ).tolist(),
        "training_samples": len(X_train),
        "testing_samples": len(X_test),
        "feature_count": len(FEATURE_COLUMNS),
        "threshold": CLASSIFICATION_THRESHOLD,
    }

    df = pd.read_csv(DATASET_PATH)

    predictions = df.loc[
        X_test.index,
        METADATA_COLUMNS
    ].copy()

    predictions.insert(
        0,
        "recording_index",
        X_test.index
    )

    predictions["actual_abnormal"] = y_actual
    predictions["predicted_abnormal"] = y_pred
    predictions["p_abnormal"] = p_abnormal

    # Preserve the historical exported CSV convention.
    predictions["p_normal"] = 1.0 - p_abnormal

    require(
        np.array_equal(
            predictions["Condition"]
            .map(LABEL_MAPPING)
            .to_numpy(),
            y_actual
        ),
        "Actual condition-label mismatch"
    )

    require(
        predictions["recording_index"].is_unique,
        "Duplicate test recording identifiers"
    )

    with DATASET_METADATA_PATH.open() as f:
        dataset_metadata = json.load(f)

    artifact = {
        "model": model,
        "feature_columns": list(FEATURE_COLUMNS),
        "label_mapping": dict(LABEL_MAPPING),
        "normal_class": NORMAL_CLASS,
        "abnormal_class": ABNORMAL_CLASS,
        "random_state": RANDOM_STATE,
        "classification_threshold":
            CLASSIFICATION_THRESHOLD,
        "model_parameters": dict(RF_PARAMETERS),
        "dataset_sha256":
            dataset_metadata["dataset_sha256"],
        "manifest_sha256":
            sha256_file(SPLIT_MANIFEST_PATH),
    }

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        artifact,
        MODELS_DIR / "random_forest_baseline.joblib"
    )

    predictions.to_csv(
        RESULTS_DIR / "verified_test_predictions.csv",
        index=False
    )

    with (
        RESULTS_DIR / "verified_model_metrics.json"
    ).open("w") as f:

        json.dump(
            metrics,
            f,
            indent=4,
            allow_nan=False
        )

    print("\nCANONICAL MODEL TRAINING: PASS")
    print("Label mapping:", LABEL_MAPPING)
    print("Model classes:", model.classes_)
    print("Abnormal class:", ABNORMAL_CLASS)
    print("Normal class:", NORMAL_CLASS)

    print(json.dumps(metrics, indent=4))

    print("\nSaved canonical model and predictions.")

    return model, predictions, metrics


if __name__ == "__main__":
    train_model()
