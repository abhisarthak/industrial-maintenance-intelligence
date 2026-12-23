"""Stage, validate and publish complete analytical runs."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import uuid

from datetime import datetime, timezone
from pathlib import Path

from src.config import (
    ROOT,
    DATASET_PATH,
    SPLIT_MANIFEST_PATH,
)

RUNS_DIR = ROOT / "runs"
CURRENT_POINTER = RUNS_DIR / "current.json"

REQUIRED_ARTIFACTS = (
    "results/verified_test_predictions.csv",
    "results/verified_model_metrics.json",
    "results/economic_candidates.csv",
    "results/verified_maintenance_candidates.csv",
    "results/verified_maintenance_portfolio.csv",
    "results/verified_strategy_comparison.csv",
    "results/verified_optimization_metrics.json",
    "results/explainability/shap_feature_importance.csv",
    "results/explainability/abnormal_shap_beeswarm.png",
    "results/explainability/abnormal_shap_importance.png",
    "results/explainability/abnormal_shap_waterfall.png",
    "models/random_forest_baseline.joblib",
)


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def atomic_json_write(path, data):

    temporary = path.with_name(
        f".{path.name}.{uuid.uuid4().hex}.tmp"
    )

    try:

        with temporary.open("x") as f:

            json.dump(
                data,
                f,
                indent=4,
                allow_nan=False
            )

            f.flush()
            os.fsync(f.fileno())

        os.replace(temporary, path)

    finally:

        temporary.unlink(missing_ok=True)


def verify_run(directory):

    manifest_path = directory / "manifest.json"

    manifest = json.loads(
        manifest_path.read_text()
    )

    if manifest["status"] != "complete":
        raise ValueError("Incomplete run")

    if manifest["run_id"] != directory.name:
        raise ValueError("Run identifier mismatch")

    artifacts = manifest["artifacts"]

    if set(artifacts) != set(REQUIRED_ARTIFACTS):
        raise ValueError("Unexpected artifact inventory")

    for filename, expected_hash in artifacts.items():

        path = directory / filename

        if not path.is_file():
            raise ValueError(
                f"Missing artifact: {filename}"
            )

        if sha256(path) != expected_hash:
            raise ValueError(
                f"Artifact fingerprint mismatch: {filename}"
            )

    return manifest


def resolve_published_results():

    if not CURRENT_POINTER.exists():

        return ROOT / "results"

    pointer = json.loads(
        CURRENT_POINTER.read_text()
    )

    run_id = pointer["run_id"]

    if (
        not isinstance(run_id, str)
        or len(run_id) != 32
        or any(c not in "0123456789abcdef" for c in run_id)
    ):
        raise ValueError("Invalid published run identifier")

    directory = RUNS_DIR / run_id

    manifest = verify_run(directory)

    if manifest["run_id"] != run_id:
        raise ValueError("Publication pointer mismatch")

    return directory / "results"


def publish_pipeline(*, inject_failure=False):

    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    run_id = uuid.uuid4().hex

    staging = RUNS_DIR / f".staging-{run_id}"
    destination = RUNS_DIR / run_id

    staging.mkdir()

    results = staging / "results"
    models = staging / "models"

    results.mkdir()
    models.mkdir()

    env = os.environ.copy()

    env["PUMP_RESULTS_DIR"] = str(results)
    env["PUMP_MODELS_DIR"] = str(models)

    dataset_hash = sha256(DATASET_PATH)
    split_hash = sha256(SPLIT_MANIFEST_PATH)

    try:

        for module in (
            "src.pipeline",
            "src.prediction_validation",
            "src.economic_validation",
        ):

            subprocess.run(
                [sys.executable, "-m", module],
                cwd=ROOT,
                env=env,
                check=True
            )

        artifacts = {}

        for filename in REQUIRED_ARTIFACTS:

            path = staging / filename

            if not path.is_file() or path.stat().st_size == 0:

                raise ValueError(
                    f"Missing or empty artifact: {filename}"
                )

            artifacts[filename] = sha256(path)

        if sha256(DATASET_PATH) != dataset_hash:
            raise RuntimeError("Dataset changed during execution")

        if sha256(SPLIT_MANIFEST_PATH) != split_hash:
            raise RuntimeError("Split changed during execution")

        manifest = {
            "run_id": run_id,
            "status": "complete",
            "completed_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "dataset_sha256": dataset_hash,
            "split_manifest_sha256": split_hash,
            "artifacts": artifacts,
        }

        atomic_json_write(
            staging / "manifest.json",
            manifest
        )

        if inject_failure:

            raise RuntimeError(
                "Injected failure before publication"
            )

        os.replace(staging, destination)

        verify_run(destination)

        atomic_json_write(
            CURRENT_POINTER,
            {"run_id": run_id}
        )

        print("\nATOMIC PUBLICATION: PASS")
        print("Published run:", run_id)
        print("Verified artifacts:", len(artifacts))

        return destination

    finally:

        if staging.exists():

            shutil.rmtree(staging)


if __name__ == "__main__":

    publish_pipeline()
