import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score

ROOT = Path(__file__).resolve().parents[1]
SPLIT_FILE = Path(
    r"E:\AI-Research\cxr-attribution-drift\artifacts\nih_patient_splits\nih_primary_patient_splits_seed42.csv"
)
OUT_DIR = Path(
    r"E:\AI-Research\experiment-results\confounding_analysis"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(SPLIT_FILE)

required = [
    "Image Index", "Patient Age", "Patient Sex",
    "View Position", "Finding Labels", "split"
]
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

df["Patient Age"] = pd.to_numeric(df["Patient Age"], errors="coerce")
df["Patient Sex"] = df["Patient Sex"].astype(str).str.upper().str.strip()
df["View Position"] = df["View Position"].astype(str).str.upper().str.strip()
df["disease_group"] = np.where(
    df["Finding Labels"].astype(str).str.strip() == "No Finding",
    "no_finding",
    "finding_positive"
)

results = []

def run_baseline(data, split_name, group_name):
    data = data[
        data["View Position"].isin(["AP", "PA"])
        & data["Patient Age"].notna()
        & data["Patient Sex"].isin(["M", "F"])
    ].copy()

    if data["View Position"].nunique() != 2:
        print(f"Skipping {split_name}/{group_name}: missing AP or PA")
        return

    X = data[["Patient Age", "Patient Sex"]].copy()
    X["Patient Sex"] = X["Patient Sex"].map({"F": 0, "M": 1})
    X = X.astype(float)

    y = (data["View Position"] == "AP").astype(int).to_numpy()

    if min(np.bincount(y)) < 10:
        print(f"Skipping {split_name}/{group_name}: insufficient samples")
        return

    splitter = StratifiedShuffleSplit(
        n_splits=10, test_size=0.30, random_state=42
    )

    aucs, accuracies = [], []

    for train_idx, test_idx in splitter.split(X, y):
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=2000, class_weight="balanced", random_state=42
            ))
        ])
        model.fit(X.iloc[train_idx], y[train_idx])
        probabilities = model.predict_proba(X.iloc[test_idx])[:, 1]
        predictions = (probabilities >= 0.5).astype(int)

        aucs.append(roc_auc_score(y[test_idx], probabilities))
        accuracies.append(accuracy_score(y[test_idx], predictions))

    row = {
        "split": split_name,
        "disease_group": group_name,
        "n_total": len(data),
        "n_AP": int((y == 1).sum()),
        "n_PA": int((y == 0).sum()),
        "c2st_auc_mean": float(np.mean(aucs)),
        "c2st_auc_std": float(np.std(aucs)),
        "c2st_accuracy_mean": float(np.mean(accuracies)),
        "c2st_accuracy_std": float(np.std(accuracies)),
        "repeats": 10
    }
    results.append(row)

    print(
        f"{split_name:10} | {group_name:16} | "
        f"n={len(data):3} | AUC={np.mean(aucs):.4f} "
        f"+/- {np.std(aucs):.4f}"
    )

for split_name in ["validation", "test"]:
    split_df = df[df["split"].astype(str).str.lower() == split_name]

    run_baseline(split_df, split_name, "all")
    for group in ["finding_positive", "no_finding"]:
        run_baseline(
            split_df[split_df["disease_group"] == group],
            split_name,
            group
        )

csv_path = OUT_DIR / "age_sex_only_c2st.csv"
json_path = OUT_DIR / "age_sex_only_c2st.json"

pd.DataFrame(results).to_csv(csv_path, index=False)
json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

print("\nSaved:", csv_path)
print("Saved:", json_path)
