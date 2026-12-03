import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix

ROOT = Path("experiment-results/padchest_external_evaluation")
MODELS = ["swin", "xcit", "vmamba"]
N_BOOT = 2000
SEED = 42
THRESHOLD = 0.5

frames = {
    m: pd.read_csv(ROOT / f"{m}_predictions.csv")
    for m in MODELS
}

base = frames["swin"]
for m in MODELS[1:]:
    assert base.ImageID.equals(frames[m].ImageID)
    assert base.target.equals(frames[m].target)
    assert base.PatientID.equals(frames[m].PatientID)

y = base.target.to_numpy()
patients = base.PatientID.astype(str).to_numpy()
projection = base.Projection.to_numpy()
scores = {m: frames[m].probability.to_numpy() for m in MODELS}

unique_patients = np.unique(patients)
groups = {p: np.where(patients == p)[0] for p in unique_patients}

def calculate(y, p):
    pred = (p >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    return {
        "AUROC": roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan,
        "AUPRC": average_precision_score(y, p) if len(np.unique(y)) == 2 else np.nan,
        "Sensitivity": tp / (tp + fn) if tp + fn else np.nan,
        "Specificity": tn / (tn + fp) if tn + fp else np.nan
    }

rng = np.random.default_rng(SEED)
results = []

for cohort in ["Overall", "PA"]:
    eligible = unique_patients
    if cohort == "PA":
        eligible = np.unique(patients[projection == "PA"])

    point_indices = np.where(
        np.ones(len(y), dtype=bool) if cohort == "Overall"
        else projection == "PA"
    )[0]

    for model in MODELS:
        point = calculate(y[point_indices], scores[model][point_indices])
        boot = {metric: [] for metric in point}

        for _ in range(N_BOOT):
            sampled = rng.choice(eligible, size=len(eligible), replace=True)
            idx = np.concatenate([
                groups[p] if cohort == "Overall"
                else groups[p][projection[groups[p]] == "PA"]
                for p in sampled
            ])
            if len(np.unique(y[idx])) < 2:
                continue

            values = calculate(y[idx], scores[model][idx])
            for metric, value in values.items():
                if np.isfinite(value):
                    boot[metric].append(value)

        for metric, value in point.items():
            values = np.asarray(boot[metric])
            results.append({
                "Cohort": cohort,
                "Model": model.upper(),
                "Metric": metric,
                "Estimate": value,
                "CI_2.5": np.percentile(values, 2.5) if len(values) else np.nan,
                "CI_97.5": np.percentile(values, 97.5) if len(values) else np.nan,
                "Valid_bootstraps": len(values)
            })

    print(f"Completed: {cohort}")

out = pd.DataFrame(results)
out.to_csv(ROOT / "patient_bootstrap_95ci.csv", index=False)

print("\nPATIENT-CLUSTERED BOOTSTRAP RESULTS")
print(out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print("\nSaved:", ROOT / "patient_bootstrap_95ci.csv")
print("Bootstrap repetitions:", N_BOOT)
print("Seed:", SEED)
print("Threshold:", THRESHOLD)
