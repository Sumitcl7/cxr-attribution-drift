from pathlib import Path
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

DATA_ROOT = Path(r"E:\AI-Research\experiment-results")
OUTPUT_DIR = DATA_ROOT / "drift_experiments" / "xcit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REP_DIR = DATA_ROOT / "representations" / "xcit" / "validation"

data = np.load(REP_DIR / "representations.npz")
metadata = pd.read_csv(REP_DIR / "metadata.csv")

print("Available arrays:", data.files)
print("Metadata columns:", metadata.columns.tolist())

embeddings = data["embeddings"]

if len(metadata) != len(embeddings):
    raise ValueError("Metadata and embedding counts differ.")

if "view" not in metadata.columns:
    raise ValueError("Missing view column.")

if "patient_id" not in metadata.columns:
    raise ValueError("Missing patient_id column.")

ap_mask = metadata["view"].astype(str).str.upper().eq("AP").to_numpy()
pa_mask = metadata["view"].astype(str).str.upper().eq("PA").to_numpy()

ap_metadata = metadata.loc[ap_mask].reset_index(drop=True)
pa_metadata = metadata.loc[pa_mask].reset_index(drop=True)

ap = embeddings[ap_mask]
pa = embeddings[pa_mask]

if set(ap_metadata["patient_id"]) & set(pa_metadata["patient_id"]):
    raise ValueError("Patient overlap between AP and PA groups.")

print(f"AP samples: {len(ap)}")
print(f"PA samples: {len(pa)}")
print(f"Embedding dimensions: {embeddings.shape[1]}")
print("Patient overlap: 0")

mmd = mmd_permutation_test(
    ap, pa, permutations=999, seed=42
)

c2st = repeated_c2st(
    ap, pa, repeats=10, seed=42
)

results = {
    "architecture": "xcit",
    "split": "validation",
    "comparison": "AP_vs_PA",
    "feature_space": "embedding",
    "ap_samples": len(ap),
    "pa_samples": len(pa),
    "embedding_dimensions": int(embeddings.shape[1]),
    "patient_overlap": 0,
    "mmd": mmd,
    "c2st": c2st,
    "interpretation": (
        "Exploratory view-associated distribution comparison. "
        "Not evidence of a pure acquisition-only shift."
    ),
}

output_file = OUTPUT_DIR / "xcit_validation_embedding_ap_pa.json"
output_file.write_text(json.dumps(results, indent=2))

print("\nMMD:", json.dumps(mmd, indent=2))
print("\nC2ST:", json.dumps(c2st, indent=2))
print("\nSaved:", output_file)

