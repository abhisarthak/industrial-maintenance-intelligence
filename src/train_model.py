"""Reproduce and persist the historical Random Forest."""

import json

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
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

from src.data_validation import (
    ROOT,
    FEATURE_COLUMNS,
    validate_dataset,
)


RANDOM_STATE = 42

HISTORICAL_LABEL_MAPPING = {
    "abnormal": 0,
    "normal": 1,
}


def train_model():

    df = validate_dataset()

    X = df[FEATURE_COLUMNS]

    y = df["Condition"].map(
        HISTORICAL_LABEL_MAPPING
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        max_features="sqrt",
        min_samples_leaf=1,
        min_samples_split=2,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    abnormal_class = HISTORICAL_LABEL_MAPPING["abnormal"]

    class_index = list(model.classes_).index(
        abnormal_class
    )

    p_abnormal = model.predict_proba(
        X_test
    )[:, class_index]

    y_actual = (
        y_test.to_numpy() == abnormal_class
    ).astype(int)

    y_pred = (p_abnormal >= 0.5).astype(int)

    metrics = {
        "accuracy": float(
            accuracy_score(y_actual, y_pred)
        ),
        "precision": float(
            precision_score(y_actual, y_pred)
        ),
        "recall": float(
            recall_score(y_actual, y_pred)
        ),
        "f1": float(
            f1_score(y_actual, y_pred)
        ),
        "roc_auc": float(
            roc_auc_score(y_actual, p_abnormal)
        ),
        "brier_score": float(
            brier_score_loss(y_actual, p_abnormal)
        ),
        "log_loss": float(
            log_loss(y_actual, p_abnormal)
        ),
        "confusion_matrix": confusion_matrix(
            y_actual,
            y_pred,
            labels=[0, 1]
        ).tolist(),
        "training_samples": len(X_train),
        "testing_samples": len(X_test),
        "feature_count": len(FEATURE_COLUMNS),
        "threshold": 0.5,
    }

    predictions = df.loc[
        X_test.index,
        ["Pump_ID", "Condition", "Filename"]
    ].copy()

    predictions.insert(
        0, "recording_index", X_test.index
    )

    predictions["actual_abnormal"] = y_actual
    predictions["predicted_abnormal"] = y_pred
    predictions["p_abnormal"] = p_abnormal
    predictions["p_normal"] = 1 - p_abnormal

    model_dir = ROOT / "models"
    results_dir = ROOT / "results"

    model_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)

    artifact = {
        "model": model,
        "feature_columns": FEATURE_COLUMNS,
        "label_mapping": HISTORICAL_LABEL_MAPPING,
        "abnormal_class": abnormal_class,
        "random_state": RANDOM_STATE,
    }

    joblib.dump(
        artifact,
        model_dir / "random_forest_baseline.joblib"
    )

    predictions.to_csv(
        results_dir / "verified_test_predictions.csv",
        index=False
    )

    with open(
        results_dir / "verified_model_metrics.json",
        "w"
    ) as f:
        json.dump(metrics, f, indent=4)

    print("\nMODEL TRAINING: PASS")
    print(json.dumps(metrics, indent=4))

    print("\nSaved model and verified predictions.")

    return model, predictions, metrics


if __name__ == "__main__":
    train_model()
