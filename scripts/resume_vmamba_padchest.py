import os, sys, ast, csv, json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader, Subset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(r"E:\AI-Research\experiment-results\padchest_external\padchest_external_manifest.csv")
CKPT = Path(r"E:\AI-Research\experiment-results\vmamba_external_handoff\artifacts\vmamba_nih_v3\best_model.pth")
OUT = ROOT / "experiment-results" / "padchest_external_evaluation"
OUT.mkdir(parents=True, exist_ok=True)
PRED = OUT / "vmamba_predictions.csv"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class DatasetPadChest(Dataset):
    def __init__(self):
        d = pd.read_csv(MANIFEST)
        d["labels"] = d["Labels"].apply(ast.literal_eval)
        d = d[d["labels"].apply(lambda x: x != ["unchanged"])].copy()
        d["target"] = d["labels"].apply(lambda x: 0 if x == ["normal"] else 1)
        self.d = d.reset_index(drop=True)
        self.tf = transforms.Compose([
            transforms.Resize((224,224)),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))
        ])

    def __len__(self):
        return len(self.d)

    def __getitem__(self, i):
        r = self.d.iloc[i]
        with Image.open(r["image_path"]) as im:
            x = self.tf(im.convert("L"))
        return x, int(r["target"]), str(r["ImageID"]), str(r["PatientID"]), str(r["Projection"])

def main():
    ds = DatasetPadChest()

    done = set()
    if PRED.exists():
        old = pd.read_csv(PRED)
        done = set(old["ImageID"].astype(str))
        print("Already completed:", len(done))

    indices = [i for i, r in ds.d.iterrows() if str(r["ImageID"]) not in done]
    print("Device:", DEVICE)
    print("Total cohort:", len(ds))
    print("Remaining:", len(indices))

    if not indices:
        print("All VMamba predictions already exist.")
        return

    vmroot = ROOT / "external" / "VMamba" / "classification"
    os.chdir(vmroot)
    sys.path.insert(0, str(vmroot))
    from config import get_config
    from models import build_model

    args = SimpleNamespace(
        cfg="configs/vssm/vmambav2v_tiny_224.yaml",
        opts=["MODEL.NUM_CLASSES", "1"],
        batch_size=1, data_path="", zip=False, cache_mode="no",
        pretrained="", resume="", accumulation_steps=2,
        use_checkpoint=False, disable_amp=False,
        output="artifacts/vmamba_nih_v3", tag="nih_vmamba",
        eval=False, throughput=False, traincost=False,
        enable_amp=False, fused_layernorm=False, optim=None
    )
    model = build_model(get_config(args))
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(DEVICE).eval()
    del ckpt

    loader = DataLoader(Subset(ds, indices), batch_size=1, shuffle=False, num_workers=0)
    fields = ["ImageID","PatientID","Projection","target","probability"]

    with open(PRED, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if not PRED.exists() or PRED.stat().st_size == 0:
            writer.writeheader()
            f.flush()

        for batch in tqdm(loader, desc="VMamba inference"):
            x, y, image_id, patient_id, projection = batch
            x = x.to(DEVICE)
            with torch.inference_mode():
                probability = torch.sigmoid(model(x).reshape(-1))[0].item()

            writer.writerow({
                "ImageID": image_id[0],
                "PatientID": patient_id[0],
                "Projection": projection[0],
                "target": int(y.item()),
                "probability": float(probability)
            })
            f.flush()

    print("VMamba predictions saved:", PRED)
    print("Completed predictions:", len(pd.read_csv(PRED)))

if __name__ == "__main__":
    main()
