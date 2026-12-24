"""Harmonized classification comparison.

Uses the verified historical split.
Does not overwrite maintained analytical artifacts.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
)

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    confusion_matrix,
)

from src.config import (
    ROOT,
    RANDOM_STATE,
    RF_PARAMETERS,
    CLASSIFICATION_THRESHOLD,
    ABNORMAL_CLASS,
    NORMAL_CLASS,
)

from src.dataset_split import (
    load_verified_split,
    sha256_file,
    require,
)


def snapshot_artifacts():

    fingerprints = {}

    for folder in ("results", "models", "config"):

        directory = ROOT / folder

        if not directory.exists():
            continue

        for path in sorted(directory.rglob("*")):

            if path.is_file():

                fingerprints[str(path)] = (
                    sha256_file(path)
                )

    return fingerprints


def calculate_metrics(y, p):

    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)

    require(
        np.isfinite(p).all(),
        "Non-finite probabilities"
    )

    require(
        ((p >= 0) & (p <= 1)).all(),
        "Invalid probabilities"
    )

    pred = np.where(
        p >= CLASSIFICATION_THRESHOLD,
        ABNORMAL_CLASS,
        NORMAL_CLASS,
    )

    tn, fp, fn, tp = confusion_matrix(
        y,
        pred,
        labels=[NORMAL_CLASS, ABNORMAL_CLASS],
    ).ravel()

    return {
        "accuracy": accuracy_score(y, pred),

        "balanced_accuracy":
            balanced_accuracy_score(y, pred),

        "precision":
            precision_score(y, pred, zero_division=0),

        "recall":
            recall_score(y, pred, zero_division=0),

        "f1":
            f1_score(y, pred, zero_division=0),

        "specificity":
            tn / (tn + fp),

        "roc_auc":
            roc_auc_score(y, p),

        "average_precision":
            average_precision_score(y, p),

        "brier_score":
            brier_score_loss(y, p),

        "log_loss":
            log_loss(y, p, labels=[0, 1]),

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def abnormal_probability(model, X):

    class_index = list(model.classes_).index(
        ABNORMAL_CLASS
    )

    return model.predict_proba(X)[:, class_index]


def main(output_dir):

    before = snapshot_artifacts()

    X_train, X_test, y_train, y_test = (
        load_verified_split()
    )

    require(
        ABNORMAL_CLASS == 1 and NORMAL_CLASS == 0,
        "Unexpected class semantics"
    )

    require(
        len(X_train) == 694 and len(X_test) == 174,
        "Unexpected split dimensions"
    )

    require(
        not set(X_train.index) & set(X_test.index),
        "Train-test overlap"
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    logistic = Pipeline([
        ("scaler", StandardScaler()),
        (
            "classifier",
            LogisticRegression(
                max_iter=5000,
                random_state=RANDOM_STATE,
            ),
        ),
    ])

    logistic_search = GridSearchCV(
        logistic,
        param_grid={
            "classifier__C": [
                0.01, 0.1, 1, 10, 100
            ],
        },
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        refit=True,
        error_score="raise",
    )

    tree_search = GridSearchCV(
        DecisionTreeClassifier(
            random_state=RANDOM_STATE,
        ),
        param_grid={
            "max_depth": [
                3, 5, 10, 20, None
            ],
            "min_samples_leaf": [
                1, 2, 5, 10
            ],
            "min_samples_split": [
                2, 5, 10
            ],
        },
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        refit=True,
        error_score="raise",
    )

    models = {
        "Majority baseline":
            DummyClassifier(
                strategy="most_frequent"
            ),

        "Logistic Regression":
            logistic_search,

        "Decision Tree":
            tree_search,

        "Random Forest":
            RandomForestClassifier(
                **RF_PARAMETERS
            ),
    }

    summaries = []
    predictions = []
    parameters = {}

    print("\nHARMONIZED MODEL COMPARISON")
    print("=" * 75)

    print("Training shape:", X_train.shape)
    print("Testing shape:", X_test.shape)
    print("Positive class:", ABNORMAL_CLASS)
    print("Threshold:", CLASSIFICATION_THRESHOLD)

    for name, model in models.items():

        print("\nEvaluating:", name)

        start = time.perf_counter()

        model.fit(X_train, y_train)

        fit_seconds = (
            time.perf_counter() - start
        )

        p_train = abnormal_probability(
            model, X_train
        )

        start = time.perf_counter()

        p_test = abnormal_probability(
            model, X_test
        )

        inference_seconds = (
            time.perf_counter() - start
        )

        train_metrics = calculate_metrics(
            y_train, p_train
        )

        test_metrics = calculate_metrics(
            y_test, p_test
        )

        summaries.append({
            "model": name,

            "train_accuracy":
                train_metrics["accuracy"],

            "train_f1":
                train_metrics["f1"],

            **test_metrics,

            "accuracy_gap":
                train_metrics["accuracy"]
                - test_metrics["accuracy"],

            "fit_seconds": fit_seconds,

            "inference_seconds":
                inference_seconds,

            "cv_best_f1":
                getattr(
                    model,
                    "best_score_",
                    None,
                ),
        })

        pred = (
            p_test >= CLASSIFICATION_THRESHOLD
        ).astype(int)

        predictions.append(
            pd.DataFrame({
                "model": name,
                "recording_index": X_test.index,
                "actual_abnormal":
                    y_test.to_numpy(dtype=int),
                "predicted_abnormal": pred,
                "p_abnormal": p_test,
            })
        )

        parameters[name] = {
            "parameters": (
                model.best_params_
                if hasattr(model, "best_params_")
                else model.get_params()
            ),

            "selection_protocol": (
                "Training-only 5-fold F1 search"
                if hasattr(model, "best_params_")
                else "Fixed configuration"
            ),
        }

        print(
            "Accuracy:",
            round(test_metrics["accuracy"], 6)
        )

        print(
            "F1:",
            round(test_metrics["f1"], 6)
        )

        print(
            "ROC-AUC:",
            round(test_metrics["roc_auc"], 6)
        )

    comparison = pd.DataFrame(summaries)

    paired = pd.concat(
        predictions,
        ignore_index=True,
    )

    require(
        len(paired) == 4 * len(X_test),
        "Unexpected prediction count"
    )

    require(
        not paired.duplicated(
            ["model", "recording_index"]
        ).any(),
        "Duplicate model predictions"
    )

    after = snapshot_artifacts()

    require(
        before == after,
        "Protected analytical artifacts changed"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    comparison.to_csv(
        output_dir / "model_comparison.csv",
        index=False,
    )

    paired.to_csv(
        output_dir / "paired_predictions.csv",
        index=False,
    )

    with (
        output_dir / "model_parameters.json"
    ).open("w") as f:

        json.dump(
            parameters,
            f,
            indent=4,
            default=str,
        )

    columns = [
        "model",
        "train_accuracy",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "brier_score",
        "accuracy_gap",
    ]

    print("\nFINAL COMPARISON")
    print(
        comparison[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\nCONFUSION MATRICES")

    print(
        comparison[
            ["model", "tn", "fp", "fn", "tp"]
        ].to_string(index=False)
    )

    print("\nProtected artifacts:", len(before))
    print("Original artifacts unchanged: PASS")
    print("Prediction count:", len(paired))
    print("Output directory:", output_dir)
    print("\nMODEL COMPARISON AUDIT: PASS")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    main(args.output.resolve())
