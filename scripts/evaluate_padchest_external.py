import os, sys, ast, json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    roc_auc_score, average_precision_score, accuracy_score,
    f1_score, confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(r"E:\AI-Research\experiment-results\padchest_external\padchest_external_manifest.csv")
OUTPUT = ROOT / "experiment-results" / "padchest_external_evaluation"
OUTPUT.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 4

class PadChestDataset(Dataset):
    def __init__(self):
        df = pd.read_csv(MANIFEST)
        df["labels"] = df["Labels"].apply(ast.literal_eval)
        df = df[df["labels"].apply(lambda x: x != ["unchanged"])].copy()
        df["target"] = df["labels"].apply(
            lambda x: 0 if x == ["normal"] else 1
        )
        self.df = df.reset_index(drop=True)

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(
                (0.485, 0.456, 0.406),
                (0.229, 0.224, 0.225)
            )
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        with Image.open(row["image_path"]) as im:
            image = self.transform(im.convert("L"))
        return image, int(row["target"]), str(row["ImageID"]), str(row["PatientID"]), str(row["Projection"])

def metrics(y, p):
    pred = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)),
        "negatives": int((y == 0).sum()),
        "positives": int((y == 1).sum()),
        "auroc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "auprc": float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else None,
        "accuracy": float(accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else None,
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)
    }

def run_model(name, model, loader):
    model.to(DEVICE).eval()
    records = []

    with torch.inference_mode():
        for images, labels, image_ids, patient_ids, projections in loader:
            images = images.to(DEVICE)
            logits = model(images)
            probs = torch.sigmoid(logits.reshape(-1)).cpu().numpy()

            for i, prob in enumerate(probs):
                records.append({
                    "ImageID": image_ids[i],
                    "PatientID": patient_ids[i],
                    "Projection": projections[i],
                    "target": int(labels[i]),
                    "probability": float(prob)
                })

    del model
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    result = pd.DataFrame(records)
    result.to_csv(OUTPUT / f"{name.lower()}_predictions.csv", index=False)

    report = {"overall": metrics(result.target.values, result.probability.values)}
    for projection in ["PA", "AP"]:
        subset = result[result.Projection == projection]
        report[projection] = metrics(
            subset.target.values, subset.probability.values
        )

    print(f"\n===== {name} =====")
    print(json.dumps(report, indent=2))
    return report

def main():
    dataset = PadChestDataset()
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print("DEVICE:", DEVICE)
    print("IMAGES:", len(dataset))
    print("PATIENTS:", dataset.df.PatientID.nunique())
    print("TARGET COUNTS:", dataset.df.target.value_counts().to_dict())
    print("PROJECTIONS:", dataset.df.Projection.value_counts().to_dict())

    from src.models.research_models import build_research_model

    reports = {}

    for name, checkpoint_path, architecture in [
        ("Swin", ROOT / "checkpoints" / "swin_best.pt", "swin"),
        ("XCiT", ROOT / "checkpoints" / "xcit_best.pt", "xcit")
    ]:
        print(f"\nLoading {name}...")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model = build_research_model(architecture, pretrained=False)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        reports[name] = run_model(name, model, loader)
        del checkpoint

    print("\nLoading VMamba...")
    vmroot = ROOT / "external" / "VMamba" / "classification"
    os.chdir(vmroot)
    sys.path.insert(0, str(vmroot))

    from config import get_config
    from models import build_model

    args = SimpleNamespace(
        cfg="configs/vssm/vmambav2v_tiny_224.yaml",
        opts=["MODEL.NUM_CLASSES", "1"],
        batch_size=BATCH_SIZE, data_path="", zip=False,
        cache_mode="no", pretrained="", resume="",
        accumulation_steps=2, use_checkpoint=False,
        disable_amp=False, output="artifacts/vmamba_nih_v3",
        tag="nih_vmamba", eval=False, throughput=False,
        traincost=False, enable_amp=False,
        fused_layernorm=False, optim=None
    )
    cfg = get_config(args)
    model = build_model(cfg)

    checkpoint = torch.load(
        r"E:\AI-Research\experiment-results\vmamba_external_handoff\artifacts\vmamba_nih_v3\best_model.pth",
        map_location="cpu", weights_only=False
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    reports["VMamba"] = run_model("VMamba", model, loader)

    with open(OUTPUT / "metrics_summary.json", "w") as f:
        json.dump(reports, f, indent=2)

    print("\nALL MODELS COMPLETED")
    print("RESULTS:", OUTPUT)

if __name__ == "__main__":
    main()
