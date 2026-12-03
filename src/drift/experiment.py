"""Controlled synthetic experiment for the CXR drift-detection pipeline."""

from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np

from src.drift.metrics import c2st, mmd_permutation_test


def make_samples(
    n: int, dimensions: int, shift: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    reference = rng.normal(0.0, 1.0, size=(n, dimensions))
    shifted = rng.normal(shift, 1.0, size=(n, dimensions))
    return reference, shifted


def run_experiment(output_dir: Path) -> list[dict]:
    output_dir.mkdir(parents=True, exist_ok=True)

    settings = [
        ("output_space", 4, 0.35),
        ("embedding_space", 16, 0.25),
        ("attribution_feature_space", 32, 0.20),
    ]

    results = []
    for index, (name, dimensions, shift) in enumerate(settings):
        reference, shifted = make_samples(
            n=400, dimensions=dimensions, shift=shift, seed=100 + index
        )

        mmd, p_value = mmd_permutation_test(
            reference, shifted, permutations=99, seed=200 + index
        )
        accuracy, auc = c2st(
            reference, shifted, seed=300 + index
        )

        result = {
            "representation": name,
            "dimensions": dimensions,
            "reference_samples": len(reference),
            "shifted_samples": len(shifted),
            "mmd_squared": round(mmd, 6),
            "mmd_permutation_p_value": round(p_value, 4),
            "c2st_accuracy": round(accuracy, 4),
            "c2st_roc_auc": round(auc, 4),
            "mmd_detected_at_0.05": p_value < 0.05,
            "c2st_above_chance": accuracy > 0.5,
        }
        results.append(result)

        print(f"\n{name}")
        for key, value in result.items():
            print(f"  {key}: {value}")

    report_path = output_dir / "synthetic_drift_results.csv"
    with report_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to: {report_path.resolve()}")
    return results


if __name__ == "__main__":
    configured_root = os.environ.get("CXR_EXPERIMENT_RESULTS_ROOT")
    output = (
        Path(configured_root) / "synthetic_drift_demo"
        if configured_root
        else Path("artifacts") / "synthetic_drift_demo"
    )
    run_experiment(output)
