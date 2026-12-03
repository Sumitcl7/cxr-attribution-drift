import json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve, precision_recall_curve, roc_auc_score,
    average_precision_score, confusion_matrix
)

ROOT = Path("experiment-results/padchest_external_evaluation")
OUT = ROOT / "final_validation"
OUT.mkdir(exist_ok=True)

models = ["swin", "xcit", "vmamba"]
dfs = {m: pd.read_csv(ROOT / f"{m}_predictions.csv") for m in models}
base = dfs["swin"]

for m in models[1:]:
    assert base.ImageID.equals(dfs[m].ImageID)
    assert base.target.equals(dfs[m].target)
    assert base.PatientID.equals(dfs[m].PatientID)

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

# ROC and PR curves: overall and PA
for cohort in ["Overall", "PA"]:
    plt.figure()
    for m in models:
        d = dfs[m]
        if cohort == "PA":
            d = d[d.Projection == "PA"]
        fpr, tpr, _ = roc_curve(d.target, d.probability)
        auc = roc_auc_score(d.target, d.probability)
        plt.plot(fpr, tpr, label=f"{m.upper()} AUC={auc:.3f}")
    plt.plot([0,1], [0,1], "--", label="Chance")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"PadChest {cohort} ROC")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / f"{cohort.lower()}_roc.png", dpi=200)
    plt.close()

    plt.figure()
    for m in models:
        d = dfs[m]
        if cohort == "PA":
            d = d[d.Projection == "PA"]
        precision, recall, _ = precision_recall_curve(
            d.target, d.probability
        )
        ap = average_precision_score(d.target, d.probability)
        plt.plot(recall, precision, label=f"{m.upper()} AP={ap:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"PadChest {cohort} Precision-Recall")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / f"{cohort.lower()}_pr.png", dpi=200)
    plt.close()

# Threshold analysis
rows = []
for cohort in ["Overall", "PA", "AP"]:
    for m in models:
        d = dfs[m]
        if cohort != "Overall":
            d = d[d.Projection == cohort]
        y = d.target.to_numpy()
        p = d.probability.to_numpy()

        for threshold in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
            pred = (p >= threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(
                y, pred, labels=[0,1]
            ).ravel()
            rows.append({
                "Cohort": cohort, "Model": m.upper(),
                "Threshold": threshold, "N": len(y),
                "TP": int(tp), "FP": int(fp),
                "TN": int(tn), "FN": int(fn),
                "Sensitivity": tp/(tp+fn) if tp+fn else np.nan,
                "Specificity": tn/(tn+fp) if tn+fp else np.nan,
                "Precision": tp/(tp+fp) if tp+fp else np.nan,
                "F1": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else np.nan
            })

pd.DataFrame(rows).to_csv(OUT / "threshold_analysis.csv", index=False)

# AP descriptive results at 0.5
ap_rows = []
for m in models:
    d = dfs[m]
    d = d[d.Projection == "AP"]
    y, p = d.target.to_numpy(), d.probability.to_numpy()
    tn, fp, fn, tp = confusion_matrix(
        y, p >= 0.5, labels=[0,1]
    ).ravel()
    ap_rows.append({
        "Model": m.upper(), "N": len(d),
        "Negatives": int((y == 0).sum()),
        "Positives": int((y == 1).sum()),
        "AUROC": roc_auc_score(y,p),
        "AUPRC": average_precision_score(y,p),
        "Sensitivity": tp/(tp+fn) if tp+fn else np.nan,
        "Specificity": tn/(tn+fp) if tn+fp else np.nan
    })
pd.DataFrame(ap_rows).to_csv(OUT / "ap_descriptive.csv", index=False)

# File provenance: hashes and checkpoint metadata
files = {
    "Swin checkpoint": Path("checkpoints/swin_best.pt"),
    "XCiT checkpoint": Path("checkpoints/xcit_best.pt"),
    "VMamba checkpoint": Path(r"E:\AI-Research\experiment-results\vmamba_external_handoff\artifacts\vmamba_nih_v3\best_model.pth"),
}
for m in models:
    files[f"{m.upper()} predictions"] = ROOT / f"{m}_predictions.csv"

provenance = {}
for name, path in files.items():
    if path.exists():
        provenance[name] = {
            "path": str(path.resolve()),
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path)
        }
    else:
        provenance[name] = {"error": "File not found"}

with open(OUT / "provenance_hashes.json", "w") as f:
    json.dump(provenance, f, indent=2)

# Checkpoint metadata
import torch
checkpoint_info = {}
for name, path in list(files.items())[:3]:
    if path.exists():
        ck = torch.load(path, map_location="cpu", weights_only=False)
        checkpoint_info[name] = {
            "keys": list(ck.keys()) if isinstance(ck, dict) else [],
            "epoch": ck.get("epoch") if isinstance(ck, dict) else None,
            "best_val_auroc": ck.get("best_val_auroc") if isinstance(ck, dict) else None,
            "state_dict_keys": [
                k for k in ["model_state_dict", "model"] if k in ck
            ] if isinstance(ck, dict) else []
        }
        del ck

with open(OUT / "checkpoint_metadata.json", "w") as f:
    json.dump(checkpoint_info, f, indent=2, default=str)

report = """# PadChest External Validation — Limitations

- PadChest is an external cohort; its label definitions differ from NIH ChestX-ray14.
- `normal` only was mapped to negative; all other non-`unchanged` labels were mapped to positive.
- `unchanged`-only records were excluded from the primary cohort.
- This is a dataset-level label proxy, not clinical equivalence to NIH No Finding.
- The primary cohort contains 1,869 images from 1,759 patients.
- AP contains only 53 images, including six negatives; AP metrics are descriptive and unstable.
- The 0.5 threshold is the reported operating point; threshold analysis is provided separately.
- Patient-level bootstrap confidence intervals quantify sampling uncertainty, not label-mapping uncertainty or domain-shift causes.
- Model comparisons are based on paired patient-level bootstrap intervals.
- No clinical deployment or diagnostic claim is supported by these experiments.
"""
(OUT / "limitations.md").write_text(report, encoding="utf-8")

print("FINAL VALIDATION ARTIFACTS CREATED:")
for p in sorted(OUT.iterdir()):
    print(p.name, "-", p.stat().st_size, "bytes")
print("\nAP DESCRIPTIVE RESULTS:")
print(pd.DataFrame(ap_rows).to_string(index=False))
print("\nSaved to:", OUT.resolve())
