"""Run the reproducible maintenance decision pipeline."""

from time import perf_counter

from src.data_validation import validate_dataset
from src.train_model import train_model
from src.explainability import generate_explanations
from src.economic_model import build_economic_candidates
from src.optimization import run_optimization


def run_pipeline():

    start = perf_counter()

    stages = [
        ("Data validation", validate_dataset),
        ("Model training", train_model),
        ("SHAP explainability", generate_explanations),
        ("Economic modeling", build_economic_candidates),
        ("Maintenance optimization", run_optimization),
    ]

    for i, (name, function) in enumerate(stages, 1):

        print("\n" + "=" * 65)
        print(f"STAGE {i}/{len(stages)}: {name}")
        print("=" * 65)

        stage_start = perf_counter()

        function()

        elapsed = perf_counter() - stage_start

        print(f"\n{name}: PASS")
        print(f"Execution time: {elapsed:.2f} seconds")

    total = perf_counter() - start

    print("\n" + "=" * 65)
    print("COMPLETE ANALYTICAL PIPELINE: PASS")
    print(f"Total execution time: {total:.2f} seconds")
    print("=" * 65)


if __name__ == "__main__":
    run_pipeline()
