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

BASE = Path(r"E:\AI-Research\experiment-results")
OUTPUT = BASE / "drift_experiments" / "xcit"
REP = BASE / "representations" / "xcit" / "validation"

data = np.load(REP / "representations.npz")
meta = pd.read_csv(REP / "metadata.csv")

ap_mask = meta["view"].str.upper().eq("AP").to_numpy()
pa_mask = meta["view"].str.upper().eq("PA").to_numpy()

ap_patients = set(meta.loc[ap_mask, "patient_id"])
pa_patients = set(meta.loc[pa_mask, "patient_id"])

if ap_patients & pa_patients:
    raise ValueError("Patient overlap detected.")

features = data["probabilities"].reshape(-1, 1)

ap = features[ap_mask]
pa = features[pa_mask]

mmd = mmd_permutation_test(ap, pa, permutations=999, seed=42)
c2st = repeated_c2st(ap, pa, repeats=10, seed=42)

results = {
    "architecture": "xcit",
    "split": "validation",
    "comparison": "AP_vs_PA",
    "feature_space": "output_probability",
    "ap_samples": len(ap),
    "pa_samples": len(pa),
    "patient_overlap": 0,
    "mmd": mmd,
    "c2st": c2st,
    "interpretation": "Exploratory view-associated output distribution comparison."
}

OUTPUT.mkdir(parents=True, exist_ok=True)
path = OUTPUT / "xcit_validation_output_ap_pa.json"
path.write_text(json.dumps(results, indent=2))

print("MMD:", json.dumps(mmd, indent=2))
print("C2ST:", json.dumps(c2st, indent=2))
print("Saved:", path)

