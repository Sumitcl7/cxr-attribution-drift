import torch
import gc
from src.models.research_models import build_research_model

files = {
    "Swin": ("checkpoints/swin_best.pt", "swin"),
    "XCiT": ("checkpoints/xcit_best.pt", "xcit"),
}

for name, (path, architecture) in files.items():
    print(f"\n===== TESTING {name} =====")

    checkpoint = torch.load(
        path, map_location="cpu", weights_only=False
    )

    print("Checkpoint keys:", list(checkpoint.keys()))
    print("Arguments:", checkpoint.get("arguments", "NOT FOUND"))

    model = build_research_model(
        architecture, pretrained=False
    )

    result = model.load_state_dict(
        checkpoint["model_state_dict"], strict=True
    )

    model.eval()

    print("Strict loading: SUCCESS")
    print("Missing keys:", result.missing_keys)
    print("Unexpected keys:", result.unexpected_keys)
    print("Model parameters:", sum(p.numel() for p in model.parameters()))

    del model, checkpoint
    gc.collect()

print("\nALL TESTS COMPLETED")
