"""Explain the abnormal-condition probability."""

import joblib
import numpy as np
import pandas as pd

from src.prediction_validation import (
    load_verified_predictions,
)
import shap

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.config import (
    RESULTS_DIR,
    MODELS_DIR,
    ROOT,
    FEATURE_COLUMNS,
    LABEL_MAPPING,
    NORMAL_CLASS,
    ABNORMAL_CLASS,
    SHAP_TOLERANCE,
    PROBABILITY_TOLERANCE,
)

from src.dataset_split import (
    load_verified_split,
    require,
)


def generate_explanations():

    _, X_test, _, y_test = load_verified_split()

    artifact = joblib.load(
        MODELS_DIR / "random_forest_baseline.joblib"
    )

    model = artifact["model"]

    require(
        artifact["label_mapping"] == LABEL_MAPPING,
        "Non-canonical model label mapping"
    )

    require(
        artifact["abnormal_class"] == ABNORMAL_CLASS,
        "Incorrect abnormal class"
    )

    require(
        artifact["feature_columns"] == FEATURE_COLUMNS,
        "Model feature ordering mismatch"
    )

    require(
        list(model.classes_) == [NORMAL_CLASS, ABNORMAL_CLASS],
        "Unexpected model classes"
    )

    abnormal_class = ABNORMAL_CLASS

    class_index = list(model.classes_).index(
        abnormal_class
    )

    predictions = load_verified_predictions()

    np.testing.assert_array_equal(
        X_test.index.to_numpy(),
        predictions["recording_index"].to_numpy()
    )

    np.testing.assert_array_equal(
        y_test.to_numpy(),
        predictions["actual_abnormal"].to_numpy()
    )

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
        atol=SHAP_TOLERANCE,
        rtol=0
    )

    np.testing.assert_allclose(
        p_abnormal,
        predictions["p_abnormal"],
        atol=PROBABILITY_TOLERANCE,
        rtol=0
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

    output = RESULTS_DIR / "explainability"
    output.mkdir(parents=True, exist_ok=True)

    importance.to_csv(
        output / "shap_feature_importance.csv",
        index=False
    )

    shap.plots.beeswarm(
        abnormal_shap,
        max_display=len(FEATURE_COLUMNS),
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
        max_display=len(FEATURE_COLUMNS),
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
        max_display=len(FEATURE_COLUMNS),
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
