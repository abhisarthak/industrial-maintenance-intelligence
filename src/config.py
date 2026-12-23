"""Canonical configuration for the maintenance pipeline."""

from pathlib import Path
import os

# Project paths
ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = ROOT / "data/processed/pump_features.csv"
RAW_AUDIO_DIR = ROOT / "data/raw"

CONFIG_DIR = ROOT / "config"
RESULTS_DIR = Path(
    os.environ.get(
        "PUMP_RESULTS_DIR",
        str(ROOT / "results")
    )
).resolve()
MODELS_DIR = Path(
    os.environ.get(
        "PUMP_MODELS_DIR",
        str(ROOT / "models")
    )
).resolve()

SPLIT_MANIFEST_PATH = CONFIG_DIR / "dataset_split_manifest.csv"
DATASET_METADATA_PATH = CONFIG_DIR / "dataset_metadata.json"

# Canonical condition semantics
NORMAL_CLASS = 0
ABNORMAL_CLASS = 1

LABEL_MAPPING = {
    "normal": NORMAL_CLASS,
    "abnormal": ABNORMAL_CLASS,
}

CLASS_NAMES = {
    NORMAL_CLASS: "normal",
    ABNORMAL_CLASS: "abnormal",
}

# Dataset specification
TOTAL_RECORDINGS = 868
TRAINING_RECORDINGS = 694
TESTING_RECORDINGS = 174

PUMP_IDS = (
    "id_00",
    "id_02",
    "id_04",
    "id_06",
)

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

# Model configuration
RANDOM_STATE = 42
TEST_FRACTION = 0.20
CLASSIFICATION_THRESHOLD = 0.50

RF_PARAMETERS = {
    "n_estimators": 200,
    "max_depth": None,
    "max_features": "sqrt",
    "min_samples_leaf": 1,
    "min_samples_split": 2,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

# Economic scenario assumptions
BASE_FAILURE_COST = 50_000
BASE_MAINTENANCE_COST = 6_000
MAINTENANCE_SEVERITY_MULTIPLIER = 0.50

SEVERITY_THRESHOLDS = (3.0, 4.5, 6.0)
MAINTENANCE_DURATION_HOURS = (2, 4, 6, 8)

# Maintenance optimization constraints
HIGH_RISK_THRESHOLD = 0.80
MAX_SELECTIONS = 37
MAX_HOURS = 148
MIN_HIGH_RISK_COVERAGE = 0.60

# Numerical tolerances
PROBABILITY_TOLERANCE = 1e-10
SHAP_TOLERANCE = 1e-6
OBJECTIVE_TOLERANCE = 1e-5
