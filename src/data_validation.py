"""Validate the industrial pump acoustic dataset."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

FEATURE_FILE = ROOT / "data/processed/pump_features.csv"
RAW_DIR = ROOT / "data/raw"

FEATURE_COLUMNS = [
    "ZCR",
    "RMS",
    "Spectral_Centroid",
    "Spectral_Bandwidth",
    "Spectral_Rolloff",
] + [f"MFCC_{i}" for i in range(1, 14)]

METADATA_COLUMNS = [
    "Pump_ID",
    "Condition",
    "Filename",
]


def validate_dataset(check_audio=True):

    df = pd.read_csv(FEATURE_FILE)

    expected_columns = FEATURE_COLUMNS + METADATA_COLUMNS

    if set(df.columns) != set(expected_columns):
        raise ValueError("Unexpected dataset schema")

    if len(df) != 868:
        raise ValueError("Unexpected observation count")

    if df.isna().any().any():
        raise ValueError("Missing values detected")

    if not np.isfinite(df[FEATURE_COLUMNS].to_numpy()).all():
        raise ValueError("Non-finite feature values detected")

    if df[FEATURE_COLUMNS].duplicated().any():
        raise ValueError("Duplicate feature vectors detected")

    if df[METADATA_COLUMNS].duplicated().any():
        raise ValueError("Duplicate recording identifiers")

    if set(df["Condition"]) != {"normal", "abnormal"}:
        raise ValueError("Unexpected condition labels")

    if set(df["Pump_ID"]) != {
        "id_00", "id_02", "id_04", "id_06"
    }:
        raise ValueError("Unexpected pump identifiers")

    if any(df[c].nunique() <= 1 for c in FEATURE_COLUMNS):
        raise ValueError("Constant feature detected")

    if check_audio:

        actual_files = {
            p.relative_to(RAW_DIR).as_posix()
            for p in RAW_DIR.rglob("*.wav")
        }

        expected_files = {
            f"{r.Pump_ID}/{r.Condition}/{r.Filename}"
            for r in df.itertuples(index=False)
        }

        if actual_files != expected_files:
            raise ValueError("Audio-feature mismatch")

    return df


if __name__ == "__main__":

    df = validate_dataset()

    print("DATA VALIDATION: PASS")
    print("Dataset shape:", df.shape)
    print("Acoustic features:", len(FEATURE_COLUMNS))

    print("\nPump-wise class distribution:")
    print(pd.crosstab(
        df["Pump_ID"],
        df["Condition"],
        margins=True
    ))
