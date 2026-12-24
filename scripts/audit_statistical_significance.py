"""Reproduce paired recording-level statistical comparisons."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import binomtest
from sklearn.metrics import f1_score, roc_auc_score


def main(input_path, output_path):

    df = pd.read_csv(input_path)

    assert len(df) == 696
    assert df["recording_index"].nunique() == 174

    assert not df.duplicated(
        ["model", "recording_index"]
    ).any()

    assert df.groupby("model").size().eq(174).all()

    assert df.groupby(
        "recording_index"
    )["actual_abnormal"].nunique().eq(1).all()

    assert df["p_abnormal"].between(0, 1).all()

    np.testing.assert_array_equal(
        df["predicted_abnormal"].to_numpy(),
        (df["p_abnormal"].to_numpy() >= 0.5).astype(int),
    )

    rf = (
        df[df["model"] == "Random Forest"]
        .sort_values("recording_index")
        .reset_index(drop=True)
    )

    y = rf["actual_abnormal"].to_numpy()
    rf_pred = rf["predicted_abnormal"].to_numpy()
    rf_prob = rf["p_abnormal"].to_numpy()

    rng = np.random.default_rng(42)

    normal = np.flatnonzero(y == 0)
    abnormal = np.flatnonzero(y == 1)

    samples = [
        np.concatenate([
            rng.choice(normal, len(normal), replace=True),
            rng.choice(abnormal, len(abnormal), replace=True),
        ])
        for _ in range(2000)
    ]

    rows = []

    for name in [
        "Logistic Regression",
        "Decision Tree",
    ]:

        alt = (
            df[df["model"] == name]
            .sort_values("recording_index")
            .reset_index(drop=True)
        )

        np.testing.assert_array_equal(
            rf["recording_index"],
            alt["recording_index"],
        )

        np.testing.assert_array_equal(
            y, alt["actual_abnormal"]
        )

        alt_pred = alt["predicted_abnormal"].to_numpy()
        alt_prob = alt["p_abnormal"].to_numpy()

        rf_correct = rf_pred == y
        alt_correct = alt_pred == y

        b = int((rf_correct & ~alt_correct).sum())
        c = int((~rf_correct & alt_correct).sum())

        p_value = (
            binomtest(b, b + c, 0.5).pvalue
            if b + c else 1.0
        )

        differences = []

        for idx in samples:

            differences.append([
                rf_correct[idx].mean()
                - alt_correct[idx].mean(),

                f1_score(y[idx], rf_pred[idx])
                - f1_score(y[idx], alt_pred[idx]),

                roc_auc_score(y[idx], rf_prob[idx])
                - roc_auc_score(y[idx], alt_prob[idx]),
            ])

        intervals = np.percentile(
            differences, [2.5, 97.5], axis=0
        )

        observed = [
            rf_correct.mean() - alt_correct.mean(),
            f1_score(y, rf_pred) - f1_score(y, alt_pred),
            roc_auc_score(y, rf_prob)
            - roc_auc_score(y, alt_prob),
        ]

        for i, metric in enumerate([
            "Accuracy", "F1", "ROC-AUC"
        ]):

            rows.append({
                "reference_model": "Random Forest",
                "alternative_model": name,
                "metric": metric,
                "observed_difference": observed[i],
                "ci_lower": intervals[0, i],
                "ci_upper": intervals[1, i],
                "rf_correct_alt_wrong": b,
                "rf_wrong_alt_correct": c,
                "mcnemar_accuracy_p_value": p_value,
                "mcnemar_accuracy_adjusted_p_value":
                    min(1.0, 2 * p_value),
                "bootstrap_replicates": 2000,
                "random_seed": 42,
            })

    results = pd.DataFrame(rows)

    assert len(results) == 6

    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    results.to_csv(output_path, index=False)

    print("Prediction alignment: PASS")
    print("Test observations:", len(y))
    print("Bootstrap replicates: 2000")

    print(results.round(6).to_string(index=False))

    print("\nSTATISTICAL AUDIT: COMPLETE")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input", type=Path, required=True
    )

    parser.add_argument(
        "--output", type=Path, required=True
    )

    args = parser.parse_args()

    main(args.input, args.output)
