import torch
import inspect
from pathlib import Path
from src.models.research_models import build_research_model

print("MODEL BUILDER SIGNATURE:")
print(inspect.signature(build_research_model))

files = {
    "Swin": Path("checkpoints/swin_best.pt"),
    "XCiT": Path("checkpoints/xcit_best.pt"),
}

for name, path in files.items():
    print(f"\n===== {name} =====")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)

    for key in ["architecture", "model_name", "epoch", "validation_auroc", "seed"]:
        print(f"{key}: {checkpoint.get(key, 'NOT FOUND')}")

    state = checkpoint.get("model_state_dict", {})
    print("State dict tensors:", len(state))
    print("Checkpoint size:", round(path.stat().st_size / 1024**2, 2), "MB")
