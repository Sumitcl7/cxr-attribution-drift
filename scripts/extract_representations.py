import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.nih_dataset import NIHCXRDataset
from src.models.research_models import build_research_model


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract output and embedding representations."
    )
    parser.add_argument("--model", choices=["swin", "xcit"], required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split-csv", required=True)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=["train", "validation", "test"],
        default=["validation", "test"],
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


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

    for path in [checkpoint_path, split_csv]:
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

    output_dir.mkdir(parents=True, exist_ok=True)

    print("Architecture:", args.model)
    print("Device:", device)
    print("Checkpoint epoch:", checkpoint.get("epoch"))

    for split in args.splits:
        dataset = NIHCXRDataset(
            split_csv, image_dir, split, image_size=224
        )

        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=(device.type == "cuda"),
        )

        embeddings = []
        logits_list = []
        probabilities_list = []
        labels_list = []
        names = []
        patient_ids = []
        views = []

        print(f"\nExtracting {split}: {len(dataset)} images")

        with torch.inference_mode():
            for batch in tqdm(loader, desc=f"{args.model} {split}"):
                images = batch["image"].to(device)

                # Extract final pre-classifier representation.
                features = model.forward_features(images)
                embedding = model.forward_head(
                    features, pre_logits=True
                )

                # Obtain the model's actual single-logit output.
                logits = model.forward_head(features).reshape(-1)
                probabilities = torch.sigmoid(logits)

                embeddings.append(
                    embedding.detach().cpu().numpy()
                )
                logits_list.extend(
                    logits.cpu().numpy().astype(float).tolist()
                )
                probabilities_list.extend(
                    probabilities.cpu().numpy().astype(float).tolist()
                )
                labels_list.extend(
                    batch["label"].numpy().astype(int).tolist()
                )
                names.extend(batch["image_name"])
                patient_ids.extend(
                    batch["patient_id"].numpy().astype(int).tolist()
                )
                views.extend(batch["view"])

        embedding_array = np.concatenate(embeddings, axis=0)

        if len(embedding_array) != len(dataset):
            raise RuntimeError("Embedding count does not match dataset.")

        if not np.isfinite(embedding_array).all():
            raise ValueError("Non-finite embedding values detected.")

        if not np.isfinite(logits_list).all():
            raise ValueError("Non-finite logits detected.")

        split_dir = output_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)

        np.savez(
            split_dir / "representations.npz",
            embeddings=embedding_array.astype(np.float32),
            logits=np.asarray(logits_list, dtype=np.float32),
            probabilities=np.asarray(
                probabilities_list, dtype=np.float32
            ),
            labels=np.asarray(labels_list, dtype=np.int64),
        )

        metadata = pd.DataFrame({
            "image_name": names,
            "patient_id": patient_ids,
            "view": views,
            "true_label": labels_list,
        })

        metadata.to_csv(
            split_dir / "metadata.csv",
            index=False,
        )

        print("Split:", split)
        print("Samples:", len(dataset))
        print("Embedding shape:", embedding_array.shape)
        print("Saved:", split_dir)

    print("\nRepresentation extraction completed.")


if __name__ == "__main__":
    main()
