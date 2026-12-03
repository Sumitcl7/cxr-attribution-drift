import sys
import torch
from pathlib import Path

VMAMBA_ROOT = Path("external/vmamba_original")
CHECKPOINT = Path(
    r"E:\AI-Research\experiment-results\vmamba_external_handoff\artifacts\vmamba_nih_v3\best_model.pth"
)

print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("CUDA:", torch.cuda.is_available())

print("\nCheckpoint exists:", CHECKPOINT.exists())
print("Checkpoint size:", round(CHECKPOINT.stat().st_size / 1024**2, 2), "MB")

print("\nVMamba source:", VMAMBA_ROOT.exists())
print("VMamba config:",
      list(VMAMBA_ROOT.rglob("vmambav2v_tiny_224.yaml")))

checkpoint = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=False
)

print("\nCheckpoint keys:", list(checkpoint.keys()))

for key, value in checkpoint.items():
    if not isinstance(value, dict):
        print(key, ":", value)

state = checkpoint.get("model", checkpoint.get("model_state_dict"))

if state is None:
    print("WARNING: Model state dictionary key needs inspection.")
else:
    print("State dictionary tensors:", len(state))
    print("First five keys:", list(state.keys())[:5])

print("\nCHECKPOINT INSPECTION COMPLETED")
