"""Reconstruct the verified historical dataset partition."""

import hashlib
import json

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

from src.config import (
    DATASET_PATH,
    DATASET_METADATA_PATH,
    SPLIT_MANIFEST_PATH,
    METADATA_COLUMNS,
    RANDOM_STATE,
    TEST_FRACTION,
)

from src.dataset_split import (
    sha256_file,
    load_verified_split,
)

from src.data_validation import validate_dataset


def prepare_split():

    metadata = json.loads(
        DATASET_METADATA_PATH.read_text()
    )

    if sha256_file(DATASET_PATH) != metadata["dataset_sha256"]:
        raise ValueError("Original dataset fingerprint mismatch")

    df = validate_dataset(check_audio=False)

    historical_labels = df["Condition"].map(
        metadata["historical_split_label_mapping"]
    )

    train_idx, test_idx = train_test_split(
        np.arange(len(df)),
        test_size=TEST_FRACTION,
        random_state=RANDOM_STATE,
        stratify=historical_labels
    )

    partitions = []

    for name, indices in [
        ("train", train_idx),
        ("test", test_idx)
    ]:

        part = df.iloc[indices][METADATA_COLUMNS].copy()

        part.insert(
            0,
            "recording_index",
            indices
        )

        part["partition"] = name
        part["partition_order"] = np.arange(len(indices))

        partitions.append(part)

    manifest = pd.concat(
        partitions,
        ignore_index=True
    )

    expected_hash = metadata["manifest_sha256"]

    layouts = {
        "partition_order": manifest,
        "recording_order": manifest.sort_values(
            "recording_index"
        ),
        "alphabetical_partition_order": manifest.sort_values(
            ["partition", "partition_order"]
        ),
    }

    for name, candidate in layouts.items():

        payload = candidate.to_csv(
            index=False,
            lineterminator="\n"
        ).encode("utf-8")

        generated_hash = hashlib.sha256(
            payload
        ).hexdigest()

        print(name, generated_hash)

        if generated_hash != expected_hash:
            continue

        if SPLIT_MANIFEST_PATH.exists():

            if SPLIT_MANIFEST_PATH.read_bytes() != payload:
                raise ValueError(
                    "Existing manifest differs from verified reconstruction"
                )

            print("Existing manifest preserved.")

        else:

            SPLIT_MANIFEST_PATH.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            SPLIT_MANIFEST_PATH.write_bytes(payload)

        load_verified_split()

        print("\nMANIFEST RECONSTRUCTION: PASS")
        print("Historical fingerprint:", expected_hash)
        print("Generated fingerprint:", generated_hash)
        print("Training recordings:", len(train_idx))
        print("Testing recordings:", len(test_idx))

        return

    raise ValueError(
        "Exact historical manifest reconstruction failed. "
        "No manifest overwritten."
    )


if __name__ == "__main__":

    prepare_split()
