import torch
from PIL import Image
from torchvision import transforms
from src.models.research_models import build_research_model

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    )
])

image_path = r"E:\PadChest\selected\126631559477564604199530324581839142652_97316b.png"

image = Image.open(image_path).convert("L")
tensor = transform(image).unsqueeze(0).to(DEVICE)

models = {
    "Swin": ("checkpoints/swin_best.pt", "swin"),
    "XCiT": ("checkpoints/xcit_best.pt", "xcit")
}

for name, (path, architecture) in models.items():
    print(f"\n===== {name} INFERENCE =====")

    checkpoint = torch.load(
        path, map_location="cpu", weights_only=False
    )

    model = build_research_model(
        architecture, pretrained=False
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model = model.to(DEVICE).eval()

    with torch.inference_mode():
        logits = model(tensor)
        probability = torch.sigmoid(logits).item()

    print("Device:", DEVICE)
    print("Output shape:", tuple(logits.shape))
    print("Probability:", round(probability, 6))

    del model, checkpoint
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

print("\nSINGLE IMAGE TEST COMPLETED")
