import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path("experiment-results/padchest_external_evaluation")
models = ["swin", "xcit", "vmamba"]
dfs = {m: pd.read_csv(ROOT / f"{m}_predictions.csv") for m in models}

base = dfs["swin"]
for m in models[1:]:
    assert base.ImageID.equals(dfs[m].ImageID)
    assert base.target.equals(dfs[m].target)
    assert base.PatientID.equals(dfs[m].PatientID)

y = base.target.to_numpy()
patients = base.PatientID.astype(str).to_numpy()
unique = np.unique(patients)
groups = {p: np.where(patients == p)[0] for p in unique}
scores = {m: dfs[m].probability.to_numpy() for m in models}

rng = np.random.default_rng(42)
comparisons = [("VMamba", "Swin", "vmamba", "swin"),
               ("VMamba", "XCiT", "vmamba", "xcit")]
metrics = {"AUROC": roc_auc_score, "AUPRC": average_precision_score}
rows = []

point = {}
for metric, fn in metrics.items():
    point[metric] = {
        m: fn(y, scores[m]) for m in models
    }

boot = {(a,b,metric): [] for a,b,_,_ in comparisons for metric in metrics}

for rep in range(2000):
    sampled = rng.choice(unique, size=len(unique), replace=True)
    idx = np.concatenate([groups[p] for p in sampled])
    if len(np.unique(y[idx])) < 2:
        continue
    for metric, fn in metrics.items():
        vals = {m: fn(y[idx], scores[m][idx]) for m in models}
        for a,b,ma,mb in comparisons:
            boot[(a,b,metric)].append(vals[ma] - vals[mb])

for a,b,ma,mb in comparisons:
    for metric in metrics:
        delta = point[metric][ma] - point[metric][mb]
        values = np.asarray(boot[(a,b,metric)])
        lo, hi = np.percentile(values, [2.5, 97.5])
        rows.append({
            "Comparison": f"{a} - {b}",
            "Metric": metric,
            "Difference": delta,
            "CI_lower": lo,
            "CI_upper": hi,
            "Bootstrap_reps": len(values),
            "CI_excludes_zero": bool(lo > 0 or hi < 0)
        })

out = pd.DataFrame(rows)
out.to_csv(ROOT / "paired_bootstrap_comparisons.csv", index=False)
print(out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print("\nSaved:", ROOT / "paired_bootstrap_comparisons.csv")
