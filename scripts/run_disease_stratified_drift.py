from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.drift.real_data_metrics import (
    mmd_permutation_test,
    repeated_c2st,
)

BASE = Path(r"E:\AI-Research\experiment-results")


def load_experiment_data(model, split):
    rep_dir = BASE / "representations" / model / split
    cam_root = BASE / (
        "gradcam_validation" if split == "validation"
        else "gradcam_test_full"
    ) / model

    data = np.load(rep_dir / "representations.npz")
    meta = pd.read_csv(rep_dir / "metadata.csv")
    cam_meta = pd.read_csv(cam_root / "gradcam_metadata.csv")

    required = {"image_name", "patient_id", "view", "true_label"}
    if not required.issubset(meta.columns):
        raise ValueError(f"Representation metadata missing: {required - set(meta.columns)}")
    if not required.issubset(cam_meta.columns):
        raise ValueError(f"CAM metadata missing: {required - set(cam_meta.columns)}")

    if meta["image_name"].duplicated().any():
        raise ValueError("Duplicate image names in representation metadata")
    if cam_meta["image_name"].duplicated().any():
        raise ValueError("Duplicate image names in CAM metadata")

    if set(meta["image_name"]) != set(cam_meta["image_name"]):
        raise ValueError("Representation and Grad-CAM image sets differ")

    # Align Grad-CAM metadata to representation metadata order.
    cam_meta = cam_meta.set_index("image_name").loc[
        meta["image_name"]
    ].reset_index()

    views = meta["view"].astype(str).str.upper().to_numpy()
    patients = meta["patient_id"].astype(str).to_numpy()
    labels = np.asarray(data["labels"]).reshape(-1).astype(int)
    meta_labels = pd.to_numeric(meta["true_label"]).to_numpy().astype(int)

    if len(labels) != len(meta):
        raise ValueError("Representation label count differs from metadata")
    if not np.array_equal(labels, meta_labels):
        raise ValueError("NPZ labels do not match representation metadata labels")

    for column, expected in [
        ("view", views),
        ("patient_id", patients),
        ("true_label", labels),
    ]:
        actual = cam_meta[column].astype(str).to_numpy()
        if not np.array_equal(actual, expected.astype(str)):
            raise ValueError(f"Grad-CAM metadata mismatch in {column}")

    embeddings = np.asarray(data["embeddings"], dtype=np.float32)
    probabilities = np.asarray(data["probabilities"], dtype=np.float32).reshape(-1, 1)

    if len(embeddings) != len(meta) or len(probabilities) != len(meta):
        raise ValueError("Feature and metadata row counts differ")

    # Same 16x16 attribution representation used in the earlier experiments.
    cam_features = []
    for row in cam_meta.itertuples(index=False):
        map_path = cam_root / Path(row.raw_map)
        if not map_path.exists():
            raise FileNotFoundError(map_path)

        cam = np.load(map_path).astype(np.float32)
        if cam.ndim != 2 or not np.isfinite(cam).all():
            raise ValueError(f"Invalid attribution map: {map_path}")

        resized = Image.fromarray(cam, mode="F").resize(
            (16, 16), resample=Image.Resampling.BILINEAR
        )
        cam_features.append(
            np.asarray(resized, dtype=np.float32).reshape(-1)
        )

    attribution = np.stack(cam_features)

    return {
        "metadata": meta,
        "views": views,
        "patients": patients,
        "labels": labels,
        "embedding": embeddings,
        "output_probability": probabilities,
        "attribution": attribution,
    }


def analyse_group(features, views, patients, stratum_name):
    ap_mask = views == "AP"
    pa_mask = views == "PA"

    ap_patients = set(patients[ap_mask])
    pa_patients = set(patients[pa_mask])
    overlap = ap_patients & pa_patients

    if overlap:
        raise ValueError(
            f"{stratum_name}: AP/PA patient overlap = {len(overlap)}"
        )

    X_ap = features[ap_mask]
    X_pa = features[pa_mask]

    if min(len(X_ap), len(X_pa)) < 20:
        raise ValueError(
            f"{stratum_name}: insufficient samples AP={len(X_ap)}, PA={len(X_pa)}"
        )

    if not np.isfinite(X_ap).all() or not np.isfinite(X_pa).all():
        raise ValueError(f"{stratum_name}: non-finite features")

    mmd = mmd_permutation_test(
        X_ap, X_pa, permutations=999, seed=42
    )
    c2st = repeated_c2st(
        X_ap, X_pa, repeats=10, seed=42
    )

    return {
        "ap_samples": int(len(X_ap)),
        "pa_samples": int(len(X_pa)),
        "feature_dimensions": int(features.shape[1]),
        "patient_overlap": len(overlap),
        "mmd": mmd,
        "c2st": c2st,
    }


def run(model, split):
    print(f"\nLoading {model} {split} data...")
    loaded = load_experiment_data(model, split)

    views = loaded["views"]
    labels = loaded["labels"]
    patients = loaded["patients"]

    expected = 580 if split == "validation" else 584
    if len(views) != expected:
        raise ValueError(f"Expected {expected} samples, found {len(views)}")

    print(f"Total: {len(views)}")
    print(f"AP: {int(np.sum(views == 'AP'))}")
    print(f"PA: {int(np.sum(views == 'PA'))}")

    spaces = {
        "embedding": loaded["embedding"],
        "output_probability": loaded["output_probability"],
        "attribution": loaded["attribution"],
    }

    strata = {
        "finding_positive": labels == 1,
        "no_finding": labels == 0,
    }

    result = {
        "architecture": model,
        "split": split,
        "comparison": "AP_vs_PA_within_binary_disease_strata",
        "cohort_size": int(len(views)),
        "strata": {},
        "notes": [
            "Disease-stratified sensitivity analysis using the project's binary labels.",
            "Finding-positive means at least one reported NIH finding label.",
            "No Finding means the exact No Finding label.",
            "AP and PA comparisons are cross-sectional view-associated comparisons.",
            "Stratification does not adjust for age, sex, disease subtype or other confounders.",
            "MMD p-values are unadjusted exploratory values.",
            "C2ST uses repeated stratified image-level splits.",
        ],
    }

    for stratum_name, mask in strata.items():
        print(f"\n=== {stratum_name.upper()} ===")
        stratum_views = views[mask]
        stratum_patients = patients[mask]

        result["strata"][stratum_name] = {
            "sample_counts": {
                "total": int(np.sum(mask)),
                "ap": int(np.sum(stratum_views == "AP")),
                "pa": int(np.sum(stratum_views == "PA")),
            },
            "spaces": {},
        }

        for space_name, features in spaces.items():
            print(f"\n{space_name}:")
            outcome = analyse_group(
                features[mask],
                stratum_views,
                stratum_patients,
                f"{stratum_name}/{space_name}",
            )
            result["strata"][stratum_name]["spaces"][space_name] = outcome

            print(
                f"AP={outcome['ap_samples']} PA={outcome['pa_samples']} | "
                f"MMD2={outcome['mmd']['mmd_squared']:.6f} "
                f"p={outcome['mmd']['p_value']:.4f} | "
                f"C2ST AUC={outcome['c2st']['mean_roc_auc']:.4f} "
                f"+/- {outcome['c2st']['std_roc_auc']:.4f}"
            )

    output_dir = BASE / "drift_experiments" / model
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{model}_{split}_disease_stratified.json"

    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["swin", "xcit"], required=True)
    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        required=True,
    )
    args = parser.parse_args()
    run(args.model, args.split)

