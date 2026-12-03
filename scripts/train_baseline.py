import json
import os
import random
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
from src.models.resnet_baseline import build_resnet18_baseline


SEED = 42
IMAGE_SIZE = 224
BATCH_SIZE = 8
EPOCHS = 5
LEARNING_RATE = 1e-4

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLIT_CSV = PROJECT_ROOT / "artifacts/nih_patient_splits/nih_primary_patient_splits_seed42.csv"
IMAGE_DIR = Path(r"E:\AI-Research\datasets\NIH_ChestXray14\images")
CHECKPOINT_DIR = Path(os.getenv(
    "CXR_CHECKPOINT_ROOT",
    r"E:\AI-Research\checkpoints"
)) / "resnet18_baseline"
RESULT_DIR = Path(os.getenv(
    "CXR_EXPERIMENT_RESULTS_ROOT",
    r"E:\AI-Research\experiment-results"
)) / "resnet18_baseline"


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

    if training:
        model.bn1.eval()
        model.layer1.eval()
        model.layer2.eval()
        model.layer3.eval()

    all_labels = []
    all_probabilities = []
    total_loss = 0.0
    total_items = 0

    context = torch.enable_grad() if training else torch.no_grad()

    with context:
        for batch in tqdm(loader, leave=False):
            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images).squeeze(1)
            loss = criterion(logits, labels)

            if training:
                loss.backward()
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
    metrics["loss"] = total_loss / total_items

    return metrics


def main():
    seed_everything(SEED)

    if not SPLIT_CSV.is_file():
        raise FileNotFoundError(f"Split CSV not found: {SPLIT_CSV}")
    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(f"Image directory not found: {IMAGE_DIR}")

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    train_dataset = NIHCXRDataset(
        SPLIT_CSV, IMAGE_DIR, "train", IMAGE_SIZE
    )
    val_dataset = NIHCXRDataset(
        SPLIT_CSV, IMAGE_DIR, "validation", IMAGE_SIZE
    )

    print(f"Training images: {len(train_dataset)}")
    print(f"Validation images: {len(val_dataset)}")

    train_labels = np.asarray(train_dataset.labels, dtype=int)
    negatives = int((train_labels == 0).sum())
    positives = int((train_labels == 1).sum())
    pos_weight = torch.tensor(
        [negatives / positives], dtype=torch.float32, device=device
    )

    print(f"Training negatives: {negatives}")
    print(f"Training positives: {positives}")
    print(f"Positive-class loss weight: {pos_weight.item():.4f}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    model = build_resnet18_baseline(pretrained=True).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable, lr=LEARNING_RATE, weight_decay=1e-4
    )
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_auroc = -1.0
    history = []

    for epoch in range(1, EPOCHS + 1):
        print(f"\n===== EPOCH {epoch}/{EPOCHS} =====")

        train_metrics = run_epoch(
            model, train_loader, device, criterion, optimizer
        )
        val_metrics = run_epoch(
            model, val_loader, device, criterion
        )

        record = {
            "epoch": epoch,
            "train": train_metrics,
            "validation": val_metrics,
        }
        history.append(record)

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

        if val_metrics["auroc"] > best_auroc:
            best_auroc = val_metrics["auroc"]
            checkpoint_path = CHECKPOINT_DIR / "best_model.pt"

            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "validation_metrics": val_metrics,
                "seed": SEED,
                "image_size": IMAGE_SIZE,
            }, checkpoint_path)

            print(f"Saved best checkpoint: {checkpoint_path}")

        if device.type == "cuda":
            print(
                "Peak GPU memory (MiB):",
                round(torch.cuda.max_memory_allocated() / 1024**2, 1),
            )

    with open(RESULT_DIR / "training_history.json", "w") as file:
        json.dump(history, file, indent=2)

    print("\nTraining complete.")
    print(f"Best validation AUROC: {best_auroc:.4f}")
    print(f"Checkpoint directory: {CHECKPOINT_DIR}")
    print(f"Results directory: {RESULT_DIR}")
    print("The test set has NOT been evaluated.")


if __name__ == "__main__":
    main()
