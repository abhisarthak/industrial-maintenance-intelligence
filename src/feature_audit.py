"""Compare raw audio features with the historical dataset."""

import argparse
import time

import librosa
import numpy as np
import pandas as pd

from src.config import (
    DATASET_PATH,
    RAW_AUDIO_DIR,
    FEATURE_COLUMNS,
)

from src.feature_extraction import extract_features
from src.dataset_split import load_verified_split


ABS_TOLERANCE = 1e-5
REL_TOLERANCE = 1e-6


def audit_features(full=False):

    load_verified_split()

    df = pd.read_csv(DATASET_PATH)

    if full:

        sample = df.copy()

    else:

        sample = pd.concat([
            group.sample(
                n=min(5, len(group)),
                random_state=42
            )
            for _, group in df.groupby(
                ["Pump_ID", "Condition"]
            )
        ])

    print("\nACOUSTIC FEATURE REPRODUCIBILITY AUDIT")
    print("=" * 65)
    print("Librosa version:", librosa.__version__)
    print("Audit mode:", "Full" if full else "Sample")
    print("Recordings:", len(sample))
    print("Features per recording:", len(FEATURE_COLUMNS))
    print("Absolute tolerance:", ABS_TOLERANCE)
    print("Relative tolerance:", REL_TOLERANCE)

    start = time.perf_counter()

    expected_rows = []
    extracted_rows = []
    identifiers = []

    for position, (index, row) in enumerate(
        sample.iterrows(), start=1
    ):

        path = (
            RAW_AUDIO_DIR
            / row["Pump_ID"]
            / row["Condition"]
            / row["Filename"]
        )

        extracted = extract_features(path)

        expected_rows.append(
            row[FEATURE_COLUMNS].to_numpy(dtype=float)
        )

        extracted_rows.append([
            float(extracted[name])
            for name in FEATURE_COLUMNS
        ])

        identifiers.append(index)

        if position % 10 == 0 or position == len(sample):

            print(
                f"Processed {position}/{len(sample)}",
                flush=True
            )

    expected = np.asarray(expected_rows)
    actual = np.asarray(extracted_rows)

    difference = np.abs(actual - expected)

    matches = np.isclose(
        actual,
        expected,
        atol=ABS_TOLERANCE,
        rtol=REL_TOLERANCE
    )

    summary = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "maximum_absolute_error":
            difference.max(axis=0),
        "mean_absolute_error":
            difference.mean(axis=0),
        "matching_values":
            matches.sum(axis=0),
        "total_values": len(sample),
    })

    print("\nFEATURE-WISE COMPARISON")
    print(summary.to_string(index=False))

    print("\nAUDIT SUMMARY")
    print("Total feature values:", expected.size)
    print("Matching values:", int(matches.sum()))
    print("Mismatched values:", int((~matches).sum()))
    print("Exact numerical matches:",
          int((actual == expected).sum()))

    print("Matching recordings:",
          int(matches.all(axis=1).sum()))

    print("Maximum absolute difference:",
          difference.max())

    print("Elapsed seconds:",
          round(time.perf_counter() - start, 2))

    if not matches.all():

        print("\nFIRST MISMATCHES")

        for i, j in np.argwhere(~matches)[:20]:

            print({
                "recording_index": identifiers[i],
                "feature": FEATURE_COLUMNS[j],
                "historical": expected[i, j],
                "reproduced": actual[i, j],
                "absolute_error": difference[i, j]
            })

        raise ValueError(
            "Historical feature reproducibility "
            "not established within tolerance"
        )

    print("\nACOUSTIC FEATURE REPRODUCIBILITY: PASS")
    print("Original dataset not overwritten.")

    return summary


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--full",
        action="store_true"
    )

    args = parser.parse_args()

    audit_features(full=args.full)
