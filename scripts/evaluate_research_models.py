import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.nih_dataset import NIHCXRDataset
from src.models.research_models import build_research_model


def parse_args():
    parser = argparse.ArgumentParser(
        description="Independent test evaluation for NIH CXR research models."
    )
    parser.add_argument("--model", choices=["swin", "xcit"], required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split-csv", required=True)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def calculate_metrics(labels, probabilities):
    predictions = (probabilities >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        labels, predictions, labels=[0, 1]
    ).ravel()

    return {
        "auroc": float(roc_auc_score(labels, probabilities)),
        "auprc": float(average_precision_score(labels, probabilities)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else 0.0,
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "threshold": 0.5,
        "sample_count": int(len(labels)),
    }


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

    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )

    if checkpoint.get("architecture") != args.model:
        raise ValueError(
            f"Checkpoint architecture is {checkpoint.get('architecture')}, "
            f"but requested model is {args.model}."
        )

    model = build_research_model(args.model, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model = model.to(device)
    model.eval()

    dataset = NIHCXRDataset(
        split_csv, image_dir, "test", image_size=224
    )

    if len(dataset) != 584:
        raise ValueError(
            f"Expected 584 test images, found {len(dataset)}. "
            "Check the split CSV before proceeding."
        )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )

    all_labels = []
    all_probabilities = []
    all_names = []
    all_patients = []
    all_views = []

    with torch.inference_mode():
        for batch in tqdm(loader, desc=f"Evaluating {args.model}"):
            images = batch["image"].to(device)
            labels = batch["label"]

            logits = model(images)

            if isinstance(logits, (tuple, list)):
                logits = logits[0]

            probabilities = torch.sigmoid(logits.reshape(-1))

            all_labels.extend(labels.numpy().astype(int).tolist())
            all_probabilities.extend(
                probabilities.cpu().numpy().astype(float).tolist()
            )
            all_names.extend(batch["image_name"])
            all_patients.extend(
                batch["patient_id"].numpy().astype(int).tolist()
            )
            all_views.extend(batch["view"])

    labels = np.asarray(all_labels, dtype=int)
    probabilities = np.asarray(all_probabilities, dtype=float)

    if len(np.unique(labels)) != 2:
        raise ValueError("Test set must contain both binary classes.")

    predictions = (probabilities >= 0.5).astype(int)

    predictions_df = pd.DataFrame({
        "image_name": all_names,
        "patient_id": all_patients,
        "view": all_views,
        "true_label": labels,
        "predicted_probability": probabilities,
        "predicted_class": predictions,
    })

    predictions_df.to_csv(
        output_dir / "test_predictions.csv", index=False
    )

    metrics = calculate_metrics(labels, probabilities)
    metrics.update({
        "architecture": args.model,
        "checkpoint": str(checkpoint_path),
        "device": str(device),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "validation_auroc": checkpoint.get("validation_auroc"),
        "evaluation_split": "test",
        "test_set_used_for_training": False,
    })

    with open(output_dir / "test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\nTEST RESULTS")
    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nSaved:", output_dir)


if __name__ == "__main__":
    main()
