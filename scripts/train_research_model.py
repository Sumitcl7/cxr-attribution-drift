import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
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


MODEL_NAMES = {
    "swin": "swin_tiny_patch4_window7_224",
    "xcit": "xcit_small_12_p8_224",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train Swin or XCiT on NIH ChestX-ray14."
    )
    parser.add_argument("--model", choices=["swin", "xcit"], required=True)
    parser.add_argument("--split-csv", required=True)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
    }


def run_epoch(model, loader, device, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_items = 0
    all_labels = []
    all_probabilities = []

    context = torch.enable_grad() if training else torch.no_grad()

    with context:
        for batch in tqdm(loader, leave=False):
            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)

            if isinstance(logits, (tuple, list)):
                logits = logits[0]

            logits = logits.reshape(-1)
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=1.0
                )
                optimizer.step()

            probabilities = torch.sigmoid(logits)
            count = labels.size(0)

            total_loss += loss.item() * count
            total_items += count

            all_labels.extend(labels.detach().cpu().numpy().tolist())
            all_probabilities.extend(
                probabilities.detach().cpu().numpy().tolist()
            )

    labels_array = np.asarray(all_labels, dtype=int)
    probabilities_array = np.asarray(all_probabilities, dtype=float)

    metrics = calculate_metrics(labels_array, probabilities_array)
    metrics["loss"] = float(total_loss / total_items)

    return metrics


def main():
    args = parse_args()
    seed_everything(args.seed)

    split_csv = Path(args.split_csv)
    image_dir = Path(args.image_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not split_csv.is_file():
        raise FileNotFoundError(f"Split CSV not found: {split_csv}")

    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(args.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA/ROCm device requested but unavailable.")

    print("Architecture:", MODEL_NAMES[args.model])
    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    train_dataset = NIHCXRDataset(
        split_csv, image_dir, "train", image_size=224
    )
    val_dataset = NIHCXRDataset(
        split_csv, image_dir, "validation", image_size=224
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )

    train_labels = np.asarray(train_dataset.labels, dtype=int)
    negatives = int((train_labels == 0).sum())
    positives = int((train_labels == 1).sum())

    if positives == 0 or negatives == 0:
        raise ValueError("Training split must contain both classes.")

    pos_weight = torch.tensor(
        [negatives / positives], dtype=torch.float32, device=device
    )

    print("Training images:", len(train_dataset))
    print("Validation images:", len(val_dataset))
    print("Training negatives:", negatives)
    print("Training positives:", positives)
    print("Positive-class loss weight:", round(pos_weight.item(), 4))

    model = build_research_model(
        args.model, pretrained=args.pretrained
    ).to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    best_auroc = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        print(f"\n===== EPOCH {epoch}/{args.epochs} =====")

        train_metrics = run_epoch(
            model, train_loader, device, criterion, optimizer
        )

        val_metrics = run_epoch(
            model, val_loader, device, criterion
        )

        print(
            f"Train loss={train_metrics['loss']:.4f} "
            f"AUROC={train_metrics['auroc']:.4f} "
            f"AUPRC={train_metrics['auprc']:.4f}"
        )

        print(
            f"Val loss={val_metrics['loss']:.4f} "
            f"AUROC={val_metrics['auroc']:.4f} "
            f"AUPRC={val_metrics['auprc']:.4f} "
            f"F1={val_metrics['f1']:.4f}"
        )

        history.append({
            "epoch": epoch,
            "train": train_metrics,
            "validation": val_metrics,
        })

        checkpoint = {
            "architecture": args.model,
            "model_name": MODEL_NAMES[args.model],
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "validation_auroc": val_metrics["auroc"],
            "arguments": vars(args),
            "seed": args.seed,
        }

        torch.save(checkpoint, output_dir / "last_model.pt")

        if val_metrics["auroc"] > best_auroc:
            best_auroc = val_metrics["auroc"]
            torch.save(checkpoint, output_dir / "best_model.pt")
            print("Saved best checkpoint.")

        with open(output_dir / "training_history.json", "w") as f:
            json.dump(history, f, indent=2)

        if device.type == "cuda":
            peak_memory = (
                torch.cuda.max_memory_allocated() / 1024**2
            )
            print("Peak GPU memory (MiB):", round(peak_memory, 1))

    print("\nTraining complete.")
    print("Best validation AUROC:", round(best_auroc, 4))
    print("Output directory:", output_dir)
    print("Test set has NOT been evaluated.")


if __name__ == "__main__":
    main()
