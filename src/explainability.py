"""Explain the abnormal-condition probability."""

import joblib
import numpy as np
import pandas as pd
import shap

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.data_validation import (
    ROOT,
    FEATURE_COLUMNS,
    validate_dataset,
)


def generate_explanations():

    df = validate_dataset(check_audio=False)

    artifact = joblib.load(
        ROOT / "models/random_forest_baseline.joblib"
    )

    model = artifact["model"]

    abnormal_class = artifact["abnormal_class"]

    class_index = list(model.classes_).index(
        abnormal_class
    )

    predictions = pd.read_csv(
        ROOT / "results/verified_test_predictions.csv"
    )

    X_test = df.loc[
        predictions["recording_index"],
        FEATURE_COLUMNS
    ]

    explainer = shap.TreeExplainer(model)

    explanations = explainer(X_test)

    abnormal_shap = explanations[:, :, class_index]

    p_abnormal = model.predict_proba(
        X_test
    )[:, class_index]

    reconstructed = (
        abnormal_shap.base_values
        + abnormal_shap.values.sum(axis=1)
    )

    max_error = float(
        np.max(np.abs(reconstructed - p_abnormal))
    )

    np.testing.assert_allclose(
        reconstructed,
        p_abnormal,
        atol=1e-6
    )

    np.testing.assert_allclose(
        p_abnormal,
        predictions["p_abnormal"],
        atol=1e-10
    )

    importance = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "mean_absolute_shap": np.abs(
            abnormal_shap.values
        ).mean(axis=0)
    }).sort_values(
        "mean_absolute_shap",
        ascending=False
    )

    output = ROOT / "results/explainability"
    output.mkdir(parents=True, exist_ok=True)

    importance.to_csv(
        output / "shap_feature_importance.csv",
        index=False
    )

    shap.plots.beeswarm(
        abnormal_shap,
        max_display=18,
        show=False
    )

    plt.savefig(
        output / "abnormal_shap_beeswarm.png",
        dpi=200,
        bbox_inches="tight"
    )
    plt.close("all")

    shap.plots.bar(
        abnormal_shap,
        max_display=18,
        show=False
    )

    plt.savefig(
        output / "abnormal_shap_importance.png",
        dpi=200,
        bbox_inches="tight"
    )
    plt.close("all")

    example = int(np.argmax(p_abnormal))

    shap.plots.waterfall(
        abnormal_shap[example],
        max_display=18,
        show=False
    )

    plt.savefig(
        output / "abnormal_shap_waterfall.png",
        dpi=200,
        bbox_inches="tight"
    )
    plt.close("all")

    print("\nSHAP VALIDATION: PASS")
    print("Explained class:", abnormal_class)
    print("Class index:", class_index)
    print("SHAP shape:", abnormal_shap.values.shape)
    print("Maximum additivity error:", max_error)

    print("\nTOP 10 FEATURES")
    print(importance.head(10).to_string(index=False))

    print("\nLOCAL EXPLANATION")
    print("Recording index:",
          predictions.iloc[example]["recording_index"])
    print("Abnormal probability:", p_abnormal[example])
    print("Reconstructed probability:",
          reconstructed[example])

    return importance


if __name__ == "__main__":
    generate_explanations()
