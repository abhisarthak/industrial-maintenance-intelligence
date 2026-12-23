"""Load and verify the permanent historical dataset split."""

import hashlib
import json

import numpy as np
import pandas as pd

from src.config import (
    DATASET_PATH,
    DATASET_METADATA_PATH,
    SPLIT_MANIFEST_PATH,
    FEATURE_COLUMNS,
    METADATA_COLUMNS,
    LABEL_MAPPING,
    TOTAL_RECORDINGS,
    TRAINING_RECORDINGS,
    TESTING_RECORDINGS,
)

from src.data_validation import validate_dataset


def sha256_file(path):
    """Return the SHA-256 fingerprint of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    """Enforce validation even when Python assertions are disabled."""
    if not condition:
        raise ValueError(message)


def load_verified_split():

    with DATASET_METADATA_PATH.open() as f:
        metadata = json.load(f)

    require(
        sha256_file(DATASET_PATH)
        == metadata["dataset_sha256"],
        "Dataset fingerprint mismatch"
    )

    require(
        sha256_file(SPLIT_MANIFEST_PATH)
        == metadata["manifest_sha256"],
        "Split manifest fingerprint mismatch"
    )

    require(
        metadata["canonical_label_mapping"] == LABEL_MAPPING,
        "Canonical label mapping mismatch"
    )

    require(
        metadata["total_recordings"] == TOTAL_RECORDINGS
        and metadata["training_recordings"] == TRAINING_RECORDINGS
        and metadata["testing_recordings"] == TESTING_RECORDINGS
        and metadata["feature_count"] == len(FEATURE_COLUMNS),
        "Dataset metadata specification mismatch"
    )

    df = validate_dataset(check_audio=False)

    manifest = pd.read_csv(SPLIT_MANIFEST_PATH)

    expected_columns = [
        "recording_index",
        *METADATA_COLUMNS,
        "partition",
        "partition_order",
    ]

    require(
        list(manifest.columns) == expected_columns,
        "Unexpected manifest schema"
    )

    require(
        not manifest.isna().any().any(),
        "Missing manifest values"
    )

    require(
        len(manifest) == TOTAL_RECORDINGS,
        "Incorrect manifest size"
    )

    require(
        manifest["recording_index"].is_unique,
        "Duplicate recording indices"
    )

    require(
        pd.api.types.is_integer_dtype(
            manifest["recording_index"]
        ),
        "Recording indices must be integers"
    )

    require(
        pd.api.types.is_integer_dtype(
            manifest["partition_order"]
        ),
        "Partition order must contain integers"
    )

    require(
        set(manifest["recording_index"])
        == set(range(TOTAL_RECORDINGS)),
        "Incomplete or invalid recording indices"
    )

    require(
        set(manifest["partition"]) == {"train", "test"},
        "Invalid partition names"
    )

    partitions = {}

    for name, expected_size in [
        ("train", TRAINING_RECORDINGS),
        ("test", TESTING_RECORDINGS),
    ]:

        part = manifest.loc[
            manifest["partition"] == name
        ].sort_values("partition_order")

        require(
            len(part) == expected_size,
            f"Incorrect {name} partition size"
        )

        require(
            np.array_equal(
                part["partition_order"].to_numpy(),
                np.arange(expected_size)
            ),
            f"Invalid {name} partition order"
        )

        idx = part["recording_index"].to_numpy()

        expected_metadata = df.iloc[idx][
            METADATA_COLUMNS
        ].reset_index(drop=True)

        pd.testing.assert_frame_equal(
            expected_metadata,
            part[METADATA_COLUMNS].reset_index(drop=True)
        )

        partitions[name] = idx

    train_idx = partitions["train"]
    test_idx = partitions["test"]

    require(
        not set(train_idx) & set(test_idx),
        "Training-test overlap detected"
    )

    y = df["Condition"].map(LABEL_MAPPING)

    require(
        y.notna().all(),
        "Unmapped condition labels"
    )

    y = y.astype(int)

    X_train = df.iloc[train_idx][FEATURE_COLUMNS]
    X_test = df.iloc[test_idx][FEATURE_COLUMNS]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    require(
        X_train.index.equals(y_train.index),
        "Training feature-label alignment mismatch"
    )

    require(
        X_test.index.equals(y_test.index),
        "Testing feature-label alignment mismatch"
    )

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":

    X_train, X_test, y_train, y_test = load_verified_split()

    print("\nVERIFIED DATASET SPLIT: PASS")

    print("Training shape:", X_train.shape)
    print("Testing shape:", X_test.shape)

    print("\nCanonical label mapping:")
    print(LABEL_MAPPING)

    print("\nTraining class distribution:")
    print(y_train.value_counts().sort_index())

    print("\nTesting class distribution:")
    print(y_test.value_counts().sort_index())

    print("\nFirst five training indices:")
    print(X_train.index[:5].tolist())

    print("\nFirst five testing indices:")
    print(X_test.index[:5].tolist())

    print("\nDataset and manifest fingerprints: PASS")
    print("Recording metadata consistency: PASS")
    print("Feature-label alignment: PASS")
    print("Train-test separation: PASS")
