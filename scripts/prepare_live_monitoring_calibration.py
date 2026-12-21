
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = Path(r"E:\AI-Research\experiment-results")

OUTPUT_DIR = ROOT / "artifacts" / "live_monitoring_calibration"

WINDOW_SIZE = 32
STRIDE = 8
PERMUTATIONS = 1000
QUANTILE = 0.95
SEED = 42

MODELS = {
    "Swin": {
        "train": EXPERIMENTS / "representations/swin/train/representations.npz",
        "validation": EXPERIMENTS / "representations/swin/validation/representations.npz",
        "train_metadata": EXPERIMENTS / "representations/swin/train/metadata.csv",
        "validation_metadata": EXPERIMENTS / "representations/swin/validation/metadata.csv",
    },
    "XCiT": {
        "train": EXPERIMENTS / "representations/xcit/train/representations.npz",
        "validation": EXPERIMENTS / "representations/xcit/validation/representations.npz",
        "train_metadata": EXPERIMENTS / "representations/xcit/train/metadata.csv",
        "validation_metadata": EXPERIMENTS / "representations/xcit/validation/metadata.csv",
    },
    "VMamba": {
        "train": EXPERIMENTS / "vmamba_external_handoff/artifacts/vmamba_nih_v3/representations/train/vmamba_v3_train_representations.npz",
        "validation": EXPERIMENTS / "vmamba_external_handoff/artifacts/vmamba_nih_v3/representations/validation/vmamba_v3_validation_representations.npz",
        "train_metadata": None,
        "validation_metadata": None,
    },
}


def load_split(model_name, paths, split):
    path = paths[split]

    with np.load(path, allow_pickle=(model_name == "VMamba")) as data:
        logits = np.asarray(data["logits"], dtype=np.float32).reshape(-1, 1)
        embeddings = np.asarray(data["embeddings"], dtype=np.float32)

        if model_name == "VMamba":
            views = np.asarray(data["views"]).astype(str)
        else:
            metadata = pd.read_csv(paths[f"{split}_metadata"])
            views = metadata["view"].astype(str).to_numpy()

    if len(views) != len(logits) or len(views) != len(embeddings):
        raise ValueError(f"{model_name} {split}: feature/metadata row mismatch")

    if not np.isfinite(logits).all() or not np.isfinite(embeddings).all():
        raise ValueError(f"{model_name} {split}: non-finite features")

    return {
        "output": logits,
        "embedding": embeddings,
        "views": np.asarray(
            [str(v).strip().upper() for v in views],
            dtype="U8",
        ),
    }

def squared_distances(x, y):
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)

    x_norm = np.sum(x * x, axis=1, keepdims=True)
    y_norm = np.sum(y * y, axis=1, keepdims=True).T

    distances = x_norm + y_norm - 2.0 * (x @ y.T)

    return np.maximum(distances, 0.0)


def make_rbf_kernel(x, y, gamma):
    distances = squared_distances(x, y)
    return np.exp(-gamma * distances).astype(np.float32)


def estimate_gamma(reference):
    distances = squared_distances(reference, reference)

    upper = distances[np.triu_indices(len(reference), k=1)]
    positive = upper[upper > 0]

    if len(positive) == 0:
        raise ValueError("Cannot estimate gamma: zero reference distances")

    median_distance = float(np.median(positive))

    if not np.isfinite(median_distance) or median_distance <= 0:
        raise ValueError("Invalid median reference distance")

    return 1.0 / median_distance


def window_starts(n):
    starts = list(range(0, n - WINDOW_SIZE + 1, STRIDE))
    final_start = n - WINDOW_SIZE

    if final_start not in starts:
        starts.append(final_start)

    return starts


def calibrate(reference, validation, model_name, feature_name):
    gamma = estimate_gamma(reference)

    print(f"  Gamma: {gamma:.10g}")

    # Precompute kernels once. Permutations only change indices.
    k_rr = make_rbf_kernel(reference, reference, gamma)
    k_rv = make_rbf_kernel(reference, validation, gamma)
    k_vv = make_rbf_kernel(validation, validation, gamma)

    reference_term = float(k_rr.mean())

    n_validation = len(validation)

    if n_validation < WINDOW_SIZE:
        raise ValueError("Not enough validation samples for a window")

    rng = np.random.default_rng(SEED)

    maxima = np.empty(PERMUTATIONS, dtype=np.float64)
    starts = window_starts(n_validation)

    for permutation in range(PERMUTATIONS):
        order = rng.permutation(n_validation)

        maximum_score = -np.inf

        for start in starts:
            indices = order[start:start + WINDOW_SIZE]

            reference_validation = float(k_rv[:, indices].mean())
            window_kernel = float(k_vv[np.ix_(indices, indices)].mean())

            score = (
                reference_term
                + window_kernel
                - 2.0 * reference_validation
            )

            maximum_score = max(maximum_score, score)

        maxima[permutation] = maximum_score

    threshold = float(
        np.quantile(maxima, QUANTILE, method="higher")
    )

    if not np.isfinite(threshold):
        raise ValueError("Calibration produced a non-finite threshold")

    return gamma, threshold, maxima


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Preparing operational monitoring calibration")
    print(f"Output: {OUTPUT_DIR}")

    for model_name, paths in MODELS.items():

        print(f"\n===== {model_name} =====")

        train = load_split(model_name, paths, "train")
        validation = load_split(model_name, paths, "validation")

        train_pa = train["views"] == "PA"
        validation_pa = validation["views"] == "PA"

        print(f"Training PA: {int(train_pa.sum())}")
        print(f"Validation PA: {int(validation_pa.sum())}")

        if int(train_pa.sum()) != 1355:
            raise ValueError(f"{model_name}: unexpected training PA count")

        if int(validation_pa.sum()) != 290:
            raise ValueError(f"{model_name}: unexpected validation PA count")

        for feature_name in ("output", "embedding"):

            print(f"\nPreparing {feature_name}")

            reference = train[feature_name][train_pa]
            calibration = validation[feature_name][validation_pa]

            print("Reference shape:", reference.shape)
            print("Calibration shape:", calibration.shape)

            gamma, threshold, maxima = calibrate(
                reference,
                calibration,
                model_name,
                feature_name,
            )

            config_name = f"{model_name.lower()}_{feature_name}"
            config_dir = OUTPUT_DIR / config_name

            if config_dir.exists():
                raise FileExistsError(
                    f"{config_dir} already exists. "
                    "Refusing to overwrite calibration artifacts."
                )

            config_dir.mkdir(parents=True)

            np.savez_compressed(
                config_dir / "baseline.npz",
                reference_features=reference.astype(np.float32),
                calibration_maxima=maxima.astype(np.float64),
            )

            metadata = {
                "model": model_name,
                "feature_space": feature_name,
                "statistic": "biased_squared_rbf_mmd",
                "reference_split": "train",
                "reference_view": "PA",
                "reference_samples": int(len(reference)),
                "calibration_split": "validation",
                "calibration_view": "PA",
                "calibration_samples": int(len(calibration)),
                "gamma": gamma,
                "threshold": threshold,
                "quantile": QUANTILE,
                "permutations": PERMUTATIONS,
                "random_seed": SEED,
                "window_size": WINDOW_SIZE,
                "stride": STRIDE,
                "calibration_windows_per_sequence": len(
                    window_starts(len(calibration))
                ),
                "calibration_method": (
                    "95th percentile of the maximum sliding-window "
                    "MMD squared statistic across permuted validation "
                    "sequences"
                ),
                "operational_session_size": len(calibration),
                "test_data_used": False,
                "research_results_modified": False,
                "limitations": [
                    "Conditional calibration on the observed validation PA cohort",
                    "Not an independent-population false-alarm guarantee",
                    "Threshold is calibrated for a 290-observation session",
                    "Not a guarantee for indefinite unbounded monitoring",
                ],
            }

            with open(config_dir / "calibration.json", "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2)

            print(f"Threshold: {threshold:.10g}")
            print(f"Saved: {config_dir}")

    print("\nAll six operational calibration configurations prepared.")


if __name__ == "__main__":
    main()
