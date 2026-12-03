from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.drift.real_data_metrics import (
    mmd_permutation_test,
    repeated_c2st,
)

BASE = Path(r"E:\AI-Research\experiment-results")


def run(model):
    rep_dir = BASE / "representations" / model / "test"
    output_dir = BASE / "drift_experiments" / model

    data_path = rep_dir / "representations.npz"
    metadata_path = rep_dir / "metadata.csv"

    if not data_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(f"Missing test representations for {model}")

    data = np.load(data_path)
    metadata = pd.read_csv(metadata_path)

    if len(metadata) != 584:
        raise ValueError(f"Expected 584 metadata rows, got {len(metadata)}")

    if len(data["embeddings"]) != len(metadata):
        raise ValueError("Metadata and embedding counts differ")

    if "view" not in metadata or "patient_id" not in metadata:
        raise ValueError("Required metadata columns are missing")

    views = metadata["view"].astype(str).str.upper()
    ap_mask = views.eq("AP").to_numpy()
    pa_mask = views.eq("PA").to_numpy()

    if ap_mask.sum() != 292 or pa_mask.sum() != 292:
        raise ValueError("Expected 292 AP and 292 PA samples")

    ap_patients = set(metadata.loc[ap_mask, "patient_id"])
    pa_patients = set(metadata.loc[pa_mask, "patient_id"])

    overlap = ap_patients & pa_patients
    if overlap:
        raise ValueError(f"Patient overlap detected: {len(overlap)}")

    print(f"\nModel: {model}")
    print(f"Test samples: {len(metadata)}")
    print(f"AP: {ap_mask.sum()} | PA: {pa_mask.sum()}")
    print("Patient overlap: 0")

    spaces = {
        "embedding": data["embeddings"],
        "output_probability": data["probabilities"].reshape(-1, 1),
    }

    output_dir.mkdir(parents=True, exist_ok=True)

    for space_name, features in spaces.items():
        if len(features) != len(metadata):
            raise ValueError(f"{space_name}: feature and metadata counts differ")

        if not np.isfinite(features).all():
            raise ValueError(f"{space_name}: non-finite feature values")

        ap = features[ap_mask]
        pa = features[pa_mask]

        print(f"\n--- {space_name} ---")
        print("Feature shape:", features.shape)

        print("Computing MMD...")
        mmd = mmd_permutation_test(
            ap, pa, permutations=999, seed=42
        )

        print("Computing C2ST...")
        c2st = repeated_c2st(
            ap, pa, repeats=10, seed=42
        )

        result = {
            "architecture": model,
            "split": "test",
            "comparison": "AP_vs_PA",
            "feature_space": space_name,
            "ap_samples": int(len(ap)),
            "pa_samples": int(len(pa)),
            "feature_dimensions": int(features.shape[1]),
            "patient_overlap": 0,
            "mmd": mmd,
            "c2st": c2st,
            "interpretation": (
                "Held-out test-set view-associated distribution comparison. "
                "Not evidence of a pure acquisition-only shift."
            ),
        }

        filename = f"{model}_test_{space_name}_ap_pa.json"
        output_path = output_dir / filename
        output_path.write_text(json.dumps(result, indent=2))

        print("MMD:", json.dumps(mmd, indent=2))
        print("C2ST:", json.dumps(c2st, indent=2))
        print("Saved:", output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["swin", "xcit"], required=True)
    args = parser.parse_args()
    run(args.model)
