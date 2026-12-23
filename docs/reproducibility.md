# Reproducibility Guide

## Environment

The project was verified locally using Python 3.14.3
on macOS.

Install the dependencies listed in requirements.txt.
The requirements-lock.txt file records the tested
local dependency environment.

## Dataset preparation

The project uses a subset of the MIMII acoustic
dataset.

Obtain the appropriate original data independently.

Required local paths:

    data/raw/
    data/processed/pump_features.csv

The processed dataset must match the original
fingerprint recorded in config/dataset_metadata.json.

A different subset, row order or CSV serialization
may not satisfy the historical fingerprint.

## Permanent split

Reconstruct the local split manifest:

    python -m src.prepare_split

Verify the dataset and partition:

    python -m src.dataset_split

The original historical encoding is used only to
reconstruct the permanent split.

All maintained classification operations use:

    normal = 0
    abnormal = 1

## Raw acoustic feature verification

Sample audit:

    python -m src.feature_audit

Complete audit:

    python -m src.feature_audit --full

The full audit compares all 15,624 feature values
against the historical processed dataset.

The audit does not regenerate or overwrite the
original CSV.

## Analytical execution

Recommended command:

    python -m src.publication

This command executes the processed-feature pipeline
in an isolated staging directory, validates its
outputs and publishes the completed run.

Generated runs are stored under runs/.

The current.json pointer identifies the active run.

The low-level command:

    python -m src.pipeline

writes directly to configured output directories
and does not provide staged publication safeguards.

## Dashboard

    python -m streamlit run notebooks/app.py

The dashboard uses the active verified run when
available, otherwise committed reference results.

It does not perform live acoustic inference.

## Automated testing

    python -m unittest discover -s tests -v

The complete suite requires the verified local
dataset, split manifest, reference analytical
artifacts and a compatible local model.

The publication corruption test requires an
existing published run; otherwise it is skipped.

For a clean local setup, regenerate the reference
artifacts using the low-level pipeline before
executing the full regression suite.

## Generalization evaluation

    python -m src.generalization

See generalization-evaluation.md for the verified
unseen-pump results and limitations.

## Data redistribution

Raw recordings, processed datasets, local split
manifests, trained models and generated runs
are excluded from version control.

Redistribution permissions for existing
dataset-derived reference artifacts have not
been independently established.

Users must comply with the original dataset terms.

No software license is assigned by this release.
