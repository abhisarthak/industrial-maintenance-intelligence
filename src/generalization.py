"""Evaluate generalization to unseen pump identifiers."""

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    balanced_accuracy_score,
    brier_score_loss,
)

from src.config import (
    FEATURE_COLUMNS,
    LABEL_MAPPING,
    ABNORMAL_CLASS,
    RF_PARAMETERS,
    CLASSIFICATION_THRESHOLD,
)

from src.data_validation import validate_dataset


def evaluate_generalization():

    df = validate_dataset(check_audio=False)

    X = df[FEATURE_COLUMNS]
    y = df["Condition"].map(LABEL_MAPPING)
    groups = df["Pump_ID"]

    logo = LeaveOneGroupOut()

    records = []

    pooled_probabilities = np.full(len(df), np.nan)
    pooled_predictions = np.full(len(df), -1)
    test_counts = np.zeros(len(df), dtype=int)

    for train_idx, test_idx in logo.split(
        X, y, groups
    ):

        train_groups = set(groups.iloc[train_idx])
        test_groups = set(groups.iloc[test_idx])

        if train_groups & test_groups:
            raise ValueError("Pump group leakage")

        model = RandomForestClassifier(
            **RF_PARAMETERS
        )

        model.fit(
            X.iloc[train_idx],
            y.iloc[train_idx]
        )

        class_index = list(model.classes_).index(
            ABNORMAL_CLASS
        )

        p = model.predict_proba(
            X.iloc[test_idx]
        )[:, class_index]

        pred = (
            p >= CLASSIFICATION_THRESHOLD
        ).astype(int)

        actual = y.iloc[test_idx]

        pooled_probabilities[test_idx] = p
        pooled_predictions[test_idx] = pred
        test_counts[test_idx] += 1

        tn, fp, fn, tp = confusion_matrix(
            actual,
            pred,
            labels=[0, 1]
        ).ravel()

        records.append({
            "held_out_pump": next(iter(test_groups)),
            "training_samples": len(train_idx),
            "testing_samples": len(test_idx),
            "actual_normal": int((actual == 0).sum()),
            "actual_abnormal": int((actual == 1).sum()),
            "accuracy": accuracy_score(actual, pred),
            "balanced_accuracy":
                balanced_accuracy_score(actual, pred),
            "precision": precision_score(
                actual, pred, zero_division=0
            ),
            "recall": recall_score(
                actual, pred, zero_division=0
            ),
            "f1": f1_score(
                actual, pred, zero_division=0
            ),
            "roc_auc": roc_auc_score(actual, p),
            "brier_score": brier_score_loss(actual, p),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        })

    np.testing.assert_array_equal(
        test_counts,
        np.ones(len(df), dtype=int)
    )

    assert np.isfinite(pooled_probabilities).all()
    assert np.isin(pooled_predictions, [0, 1]).all()

    results = pd.DataFrame(records)

    print("\nLEAVE-ONE-PUMP-OUT EVALUATION")
    print("=" * 70)
    print(results.round(6).to_string(index=False))

    print("\nMACRO-AVERAGED FOLD METRICS")

    columns = [
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "brier_score",
    ]

    print(results[columns].mean().to_string())

    print("\nPOOLED OUT-OF-FOLD METRICS")

    print("Accuracy:",
          accuracy_score(y, pooled_predictions))

    print("Balanced accuracy:",
          balanced_accuracy_score(y, pooled_predictions))

    print("Precision:",
          precision_score(
              y, pooled_predictions, zero_division=0
          ))

    print("Recall:",
          recall_score(
              y, pooled_predictions, zero_division=0
          ))

    print("F1:",
          f1_score(
              y, pooled_predictions, zero_division=0
          ))

    print("Pooled ROC-AUC:",
          roc_auc_score(y, pooled_probabilities))

    print("\nPOOLED CONFUSION MATRIX")

    print(confusion_matrix(
        y,
        pooled_predictions,
        labels=[0, 1]
    ))

    print("\nGENERALIZATION EVALUATION: COMPLETE")
    print("Pump-group overlap: ZERO")
    print("Recordings evaluated:", len(df))
    print("Existing artifacts not overwritten.")

    return results


if __name__ == "__main__":

    evaluate_generalization()
