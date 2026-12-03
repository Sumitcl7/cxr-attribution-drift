"""Validate drift detection with no-shift and shifted controls."""

import csv
from pathlib import Path

import numpy as np

from src.drift.metrics import c2st, mmd_permutation_test


def main():
    settings = [
        ("output_space", 4, 0.35),
        ("embedding_space", 16, 0.25),
        ("attribution_feature_space", 32, 0.20),
    ]

    rows = []

    for name, dimensions, shift in settings:
        for trial in range(5):
            seed = 500 + trial * 10 + dimensions
            rng = np.random.default_rng(seed)

            reference = rng.normal(0, 1, (200, dimensions))

            for condition, applied_shift in [
                ("no_drift_control", 0.0),
                ("controlled_drift", shift),
            ]:
                test = rng.normal(
                    applied_shift, 1, (200, dimensions)
                )

                mmd, p_value = mmd_permutation_test(
                    reference, test, permutations=99,
                    seed=seed + 1
                )
                accuracy, auc = c2st(
                    reference, test, seed=seed + 2
                )

                row = {
                    "representation": name,
                    "trial": trial + 1,
                    "condition": condition,
                    "applied_shift": applied_shift,
                    "mmd_squared": round(mmd, 6),
                    "mmd_p_value": round(p_value, 4),
                    "mmd_detected": p_value < 0.05,
                    "c2st_accuracy": round(accuracy, 4),
                    "c2st_auc": round(auc, 4),
                }
                rows.append(row)

                print(
                    f"{name} | {condition} | "
                    f"MMD p={p_value:.4f} | "
                    f"C2ST accuracy={accuracy:.3f} | "
                    f"AUC={auc:.3f}"
                )

    output = Path("artifacts/synthetic_drift_demo")
    output.mkdir(parents=True, exist_ok=True)

    report = output / "drift_validation_results.csv"
    with report.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\n=== VALIDATION SUMMARY ===")

    for name, _, _ in settings:
        for condition in ("no_drift_control", "controlled_drift"):
            subset = [
                row for row in rows
                if row["representation"] == name
                and row["condition"] == condition
            ]
            mmd_rate = np.mean(
                [row["mmd_detected"] for row in subset]
            )
            c2st_rate = np.mean(
                [row["c2st_accuracy"] > 0.5 for row in subset]
            )
            print(
                f"{name} | {condition} | "
                f"MMD detection rate={mmd_rate:.0%} | "
                f"C2ST above-chance rate={c2st_rate:.0%}"
            )

    print(f"\nSaved: {report.resolve()}")


if __name__ == "__main__":
    main()
