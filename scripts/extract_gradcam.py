
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Subset
from pytorch_grad_cam import GradCAMPlusPlus
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

from src.data.nih_dataset import NIHCXRDataset
from src.models.research_models import build_research_model


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract Grad-CAM++ maps for NIH CXR models."
    )
    parser.add_argument("--model", choices=["swin", "xcit"], required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split-csv", required=True)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--split",
        choices=["train", "validation", "test"],
        default="test",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def reshape_swin(tensor):
    return tensor.permute(0, 3, 1, 2)


def reshape_xcit(tensor):
    batch, tokens, channels = tensor.shape
    height = width = int(tokens ** 0.5)

    if height * width != tokens:
        raise ValueError(f"Unexpected XCiT token count: {tokens}")

    return (
        tensor.reshape(batch, height, width, channels)
        .permute(0, 3, 1, 2)
    )


def main():
    args = parse_args()

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")

    checkpoint_path = Path(args.checkpoint)
    split_csv = Path(args.split_csv)
    image_dir = Path(args.image_dir)
    output_dir = Path(args.output_dir)

    for path in (checkpoint_path, split_csv):
        if not path.is_file():
            raise FileNotFoundError(path)

    if not image_dir.is_dir():
        raise FileNotFoundError(image_dir)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if checkpoint.get("architecture") != args.model:
        raise ValueError(
            f"Checkpoint architecture mismatch: "
            f"{checkpoint.get('architecture')} != {args.model}"
        )

    model = build_research_model(args.model, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model = model.to(device)
    model.eval()

    if args.model == "swin":
        target_layer = model.layers[-1].blocks[-1].norm1
        reshape_transform = reshape_swin
    else:
        target_layer = model.blocks[-1].norm1
        reshape_transform = reshape_xcit

    dataset = NIHCXRDataset(
        split_csv, image_dir, args.split, image_size=224
    )

    expected_counts = {
        "train": 2710,
        "validation": 580,
        "test": 584,
    }

    if len(dataset) != expected_counts[args.split]:
        raise ValueError(
            f"Expected {expected_counts[args.split]} "
            f"{args.split} images, found {len(dataset)}."
        )

    # Use PA-only training data as the reference population.
    if args.split == "train":
        pa_indices = dataset.data.index[
            dataset.data["View Position"] == "PA"
        ].tolist()

        if len(pa_indices) != 1355:
            raise ValueError(
                f"Expected 1355 PA training images, found {len(pa_indices)}."
            )

        dataset = Subset(dataset, pa_indices)

    total = len(dataset) if args.limit <= 0 else min(
        args.limit, len(dataset)
    )

    raw_dir = output_dir / "raw_maps"
    overlay_dir = output_dir / "overlays"
    raw_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)

    metadata = []

    print("Architecture:", args.model)
    print("Device:", device)
    print("Checkpoint epoch:", checkpoint.get("epoch"))
    print("Split:", args.split)
    print("Images to process:", total)
    print("Target layer:", target_layer)

    with GradCAMPlusPlus(
        model=model,
        target_layers=[target_layer],
        reshape_transform=reshape_transform,
    ) as cam:

        for index in range(total):
            sample = dataset[index]
            input_tensor = sample["image"].unsqueeze(0).to(device)
            targets = [ClassifierOutputTarget(0)]

            grayscale_cam = cam(
                input_tensor=input_tensor,
                targets=targets,
            )[0]

            if not np.isfinite(grayscale_cam).all():
                raise ValueError(
                    f"Non-finite CAM values for {sample['image_name']}"
                )

            grayscale_cam = np.clip(
                grayscale_cam.astype(np.float32), 0.0, 1.0
            )

            with torch.no_grad():
                logits = model(input_tensor).reshape(-1)
                probability = torch.sigmoid(logits)[0].item()

            image_name = sample["image_name"]
            safe_name = Path(image_name).stem

            np.save(raw_dir / f"{safe_name}.npy", grayscale_cam)

            source_path = image_dir / image_name
            with Image.open(source_path) as source:
                original = source.convert("L").resize((224, 224))

            gray_array = np.asarray(original, dtype=np.float32) / 255.0
            rgb_image = np.repeat(gray_array[..., None], 3, axis=2)

            visualization = show_cam_on_image(
                rgb_image,
                grayscale_cam,
                use_rgb=True,
            )

            Image.fromarray(visualization).save(
                overlay_dir / f"{safe_name}.png"
            )

            metadata.append({
                "image_name": image_name,
                "patient_id": sample["patient_id"],
                "view": sample["view"],
                "true_label": int(sample["label"].item()),
                "predicted_probability": float(probability),
                "predicted_class": int(probability >= 0.5),
                "target": "positive_class_logit",
                "cam_min": float(grayscale_cam.min()),
                "cam_max": float(grayscale_cam.max()),
                "cam_mean": float(grayscale_cam.mean()),
                "raw_map": f"raw_maps/{safe_name}.npy",
                "overlay": f"overlays/{safe_name}.png",
            })

            print(
                f"[{index + 1}/{total}] {image_name} "
                f"view={sample['view']} "
                f"probability={probability:.4f}"
            )

    pd.DataFrame(metadata).to_csv(
        output_dir / "gradcam_metadata.csv",
        index=False,
    )

    print("\nGrad-CAM++ extraction completed.")
    print("Output:", output_dir)
    print("Maps:", len(metadata))


if __name__ == "__main__":
    main()
