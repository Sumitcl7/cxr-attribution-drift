from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.distance import pdist
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


BASE = Path(r"E:\AI-Research\experiment-results")
MAP_ROOT = BASE / "gradcam_validation"
OUTPUT_ROOT = BASE / "drift_experiments"


def load_attribution_features(model: str, size: int = 16):
    model_dir = MAP_ROOT / model
    raw_dir = model_dir / "raw_maps"
    metadata_path = model_dir / "gradcam_metadata.csv"

    if not raw_dir.is_dir() or not metadata_path.is_file():
        raise FileNotFoundError(f"Missing raw_maps or metadata for {model}")

    import csv

    with metadata_path.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    if len(rows) != 580:
        raise ValueError(f"{model}: expected 580 metadata rows, got {len(rows)}")

    names = [row["image_name"] for row in rows]
    if len(set(names)) != len(names):
        raise ValueError(f"{model}: duplicate image_name values in metadata")

    expected_files = {Path(row["raw_map"]).name for row in rows}
    actual_files = {p.name for p in raw_dir.glob("*.npy")}

    missing = expected_files - actual_files
    extra = actual_files - expected_files
    if missing or extra:
        raise ValueError(
            f"{model}: map/metadata mismatch; missing={len(missing)}, "
            f"unmatched_files={len(extra)}"
        )

    features = []
    views = []
    patients = []
    labels = []

    for row in rows:
        map_path = raw_dir / Path(row["raw_map"]).name
        cam = np.load(map_path).astype(np.float32)

        if cam.ndim != 2 or not np.isfinite(cam).all():
            raise ValueError(f"Invalid attribution map: {map_path}")

        # Consistent bilinear downsampling; keep the original [0,1] map scale.
        resized = Image.fromarray(cam, mode="F").resize(
            (size, size), resample=Image.Resampling.BILINEAR
        )
        vector = np.asarray(resized, dtype=np.float32).reshape(-1)

        features.append(vector)
        views.append(row["view"].strip().upper())
        patients.append(str(row["patient_id"]).strip())
        labels.append(int(row["true_label"]))

    X = np.stack(features)
    views = np.asarray(views)
    patients = np.asarray(patients)
    labels = np.asarray(labels)

    if set(np.unique(views)) != {"AP", "PA"}:
        raise ValueError(f"{model}: expected both AP and PA views")

    ap_patients = set(patients[views == "AP"])
    pa_patients = set(patients[views == "PA"])
    overlap = ap_patients.intersection(pa_patients)

    if overlap:
        raise ValueError(
            f"{model}: patient overlap between AP and PA groups: {len(overlap)}"
        )

    if not np.isfinite(X).all():
        raise ValueError(f"{model}: non-finite values in feature matrix")

    return X, views, labels, {
        "metadata_rows": len(rows),
        "map_count": len(actual_files),
        "feature_shape": list(X.shape),
        "downsampled_resolution": f"{size}x{size}",
        "ap_count": int(np.sum(views == "AP")),
        "pa_count": int(np.sum(views == "PA")),
        "patient_overlap": len(overlap),
        "unique_patients": int(len(set(patients))),
    }


def mmd_permutation_test(X_ap, X_pa, permutations=999, seed=42):
    pooled = np.vstack([X_ap, X_pa]).astype(np.float64)
    n_ap = len(X_ap)
    n_pa = len(X_pa)

    # pdist computes pairwise distances without constructing an n*n*d array.
    distances = pdist(pooled, metric="sqeuclidean")
    positive = distances[distances > 0]

    if len(positive) == 0:
        raise ValueError("All attribution feature vectors are identical")

    median_distance = float(np.median(positive))
    gamma = 1.0 / median_distance

    # Construct the RBF kernel using the pairwise distance matrix.
    from scipy.spatial.distance import squareform

    distance_matrix = squareform(distances)
    K = np.exp(-gamma * distance_matrix)

    total = n_ap + n_pa
    signs = np.concatenate([
        np.full(n_ap, 1.0 / n_ap),
        np.full(n_pa, -1.0 / n_pa),
    ])

    observed = float(signs @ K @ signs)

    rng = np.random.default_rng(seed)
    exceedances = 0

    for _ in range(permutations):
        permuted_signs = signs[rng.permutation(total)]
        statistic = float(permuted_signs @ K @ permuted_signs)
        if statistic >= observed:
            exceedances += 1

    p_value = (exceedances + 1) / (permutations + 1)

    return {
        "mmd_squared": observed,
        "p_value": float(p_value),
        "permutations": permutations,
        "gamma": float(gamma),
        "median_squared_distance": median_distance,
        "kernel": "RBF",
        "estimator": "biased",
    }


def repeated_c2st(X_ap, X_pa, repeats=10, seed=42):
    X = np.vstack([X_ap, X_pa])
    y = np.concatenate([
        np.zeros(len(X_ap), dtype=int),
        np.ones(len(X_pa), dtype=int),
    ])

    splitter = StratifiedShuffleSplit(
        n_splits=repeats, test_size=0.30, random_state=seed
    )

    accuracies = []
    aucs = []

    for train_idx, test_idx in splitter.split(X, y):
        classifier = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                random_state=seed,
            ),
        )
        classifier.fit(X[train_idx], y[train_idx])

        predictions = classifier.predict(X[test_idx])
        probabilities = classifier.predict_proba(X[test_idx])[:, 1]

        accuracies.append(accuracy_score(y[test_idx], predictions))
        aucs.append(roc_auc_score(y[test_idx], probabilities))

    return {
        "repeats": repeats,
        "mean_accuracy": float(np.mean(accuracies)),
        "std_accuracy": float(np.std(accuracies)),
        "mean_roc_auc": float(np.mean(aucs)),
        "std_roc_auc": float(np.std(aucs)),
    }


def run(model: str):
    print(f"\nLoading {model} validation attribution maps...")
    X, views, labels, audit = load_attribution_features(model)

    X_ap = X[views == "AP"]
    X_pa = X[views == "PA"]

    print(f"Feature matrix: {X.shape}")
    print(f"AP: {len(X_ap)} | PA: {len(X_pa)}")
    print("Computing attribution-space MMD...")
    mmd = mmd_permutation_test(X_ap, X_pa)

    print("Running repeated C2ST...")
    c2st = repeated_c2st(X_ap, X_pa)

    result = {
        "experiment": "validation_attribution_space_ap_pa",
        "model": model,
        "audit": audit,
        "label_prevalence": {
            "ap_positive_rate": float(np.mean(labels[views == "AP"])),
            "pa_positive_rate": float(np.mean(labels[views == "PA"])),
        },
        "mmd": mmd,
        "c2st": c2st,
        "interpretation_notes": [
            "Cross-sectional AP-versus-PA view-associated shift, not temporal drift.",
            "View groups may differ in disease prevalence and other patient characteristics.",
            "Attribution maps were downsampled to 16x16 before testing.",
            "MMD squared values are feature-space and kernel-bandwidth dependent.",
            "Permutation p-values are unadjusted exploratory results.",
            "C2ST uses repeated stratified image-level splits.",
        ],
    }

    output_dir = OUTPUT_ROOT / model
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{model}_validation_attribution_ap_pa.json"

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("\nRESULT")
    print(json.dumps({
        "model": model,
        "mmd_squared": mmd["mmd_squared"],
        "mmd_p_value": mmd["p_value"],
        "c2st_accuracy": c2st["mean_accuracy"],
        "c2st_roc_auc": c2st["mean_roc_auc"],
        "output": str(output_path),
    }, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["swin", "xcit"], required=True)
    args = parser.parse_args()
    run(args.model)
