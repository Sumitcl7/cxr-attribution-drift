import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from pytorch_grad_cam import GradCAMPlusPlus
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.nih_dataset import NIHCXRDataset


CHECKPOINTS = {
    "Swin": ROOT / "checkpoints" / "swin_best.pt",
    "XCiT": ROOT / "checkpoints" / "xcit_best.pt",
    "VMamba": Path(
        r"E:\AI-Research\experiment-results\vmamba_external_handoff"
        r"\artifacts\vmamba_nih_v3\best_model.pth"
    ),
}

SPLIT_CSV = ROOT / "artifacts" / "nih_patient_splits" / (
    "nih_primary_patient_splits_seed42.csv"
)
IMAGE_DIR = Path(r"E:\AI-Research\datasets\NIH_ChestXray14\images")

TARGET_SIZE = 16
N_PERTURBATIONS = 20
BASE_SEED = 42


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


def get_target_layer(model, name):
    if name == "Swin":
        return model.layers[-1].blocks[-1].norm1
    if name == "XCiT":
        return model.blocks[-1].norm1
    if name == "VMamba":
        return model.layers[-1].blocks[-1]
    raise ValueError(f"Unknown model: {name}")


def get_reshape_transform(name):
    if name == "Swin":
        return reshape_swin
    if name == "XCiT":
        return reshape_xcit
    return None


def load_model(name, device):
    checkpoint_path = CHECKPOINTS[name]

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"{name} checkpoint not found: {checkpoint_path}"
        )

    print(f"\nLoading {name} checkpoint...")

    if name in ("Swin", "XCiT"):
        from src.models.research_models import build_research_model

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )

        model = build_research_model(
            name.lower(),
            pretrained=False,
        )
        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )
        del checkpoint

    else:
        vmroot = ROOT / "external" / "VMamba" / "classification"

        if not vmroot.is_dir():
            raise FileNotFoundError(
                f"VMamba source directory not found: {vmroot}"
            )

        previous_cwd = Path.cwd()
        sys.path.insert(0, str(vmroot))

        try:
            os.chdir(vmroot)

            from config import get_config
            from models import build_model

            args = SimpleNamespace(
                cfg="configs/vssm/vmambav2v_tiny_224.yaml",
                opts=["MODEL.NUM_CLASSES", "1"],
                batch_size=1,
                data_path="",
                zip=False,
                cache_mode="no",
                pretrained="",
                resume="",
                accumulation_steps=2,
                use_checkpoint=False,
                disable_amp=False,
                output="artifacts/vmamba_nih_v3",
                tag="nih_vmamba",
                eval=False,
                throughput=False,
                traincost=False,
                enable_amp=False,
                fused_layernorm=False,
                optim=None,
            )

            config = get_config(args)
            model = build_model(config)

        finally:
            os.chdir(previous_cwd)

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
        model.load_state_dict(checkpoint["model"], strict=True)
        del checkpoint

    model.eval()
    model.to(device)

    print(f"{name} loaded successfully on {device}.")
    return model


def generate_cam(model, name, input_tensor):
    target_layer = get_target_layer(model, name)

    # Swin and XCiT retain the dashboard implementation.
    if name != "VMamba":
        reshape_transform = get_reshape_transform(name)

        with GradCAMPlusPlus(
            model=model,
            target_layers=[target_layer],
            reshape_transform=reshape_transform,
        ) as cam_generator:

            grayscale_cam = cam_generator(
                input_tensor=input_tensor,
                targets=[ClassifierOutputTarget(0)],
            )[0]

        cam = np.asarray(grayscale_cam, dtype=np.float32)

    # VMamba uses the manual Grad-CAM++ calculation.
    else:
        activations = {}
        gradients = {}

        def forward_hook(module, inputs, output):
            activations["value"] = output

        def backward_hook(module, grad_input, grad_output):
            gradients["value"] = grad_output[0]

        h1 = target_layer.register_forward_hook(forward_hook)
        h2 = target_layer.register_full_backward_hook(backward_hook)

        try:
            model.zero_grad(set_to_none=True)

            output = model(input_tensor)
            positive_logit = output.reshape(-1)[0]
            positive_logit.backward()

            activation = activations["value"].detach()
            gradient = gradients["value"].detach()

            grad2 = gradient.pow(2)
            grad3 = gradient.pow(3)

            activation_sum = activation.sum(
                dim=(2, 3),
                keepdim=True,
            )

            denominator = (
                2.0 * grad2
                + activation_sum * grad3
                + 1e-6
            )

            alpha = grad2 / denominator

            alpha = torch.where(
                gradient != 0,
                alpha,
                torch.zeros_like(alpha),
            )

            weights = (
                alpha * torch.relu(gradient)
            ).sum(dim=(2, 3), keepdim=True)

            cam_tensor = torch.relu(
                (weights * activation).sum(dim=1, keepdim=True)
            )

            cam_tensor = F.interpolate(
                cam_tensor,
                size=(224, 224),
                mode="bilinear",
                align_corners=False,
            )[0, 0]

            cam_tensor = cam_tensor - cam_tensor.min()
            cam_tensor = cam_tensor / (cam_tensor.max() + 1e-8)

            cam = cam_tensor.detach().cpu().numpy().astype(np.float32)

        finally:
            h1.remove()
            h2.remove()

    if not np.isfinite(cam).all():
        raise ValueError("Non-finite attribution map")

    cam = np.clip(cam, 0.0, 1.0)

    if float(cam.max() - cam.min()) < 1e-8:
        raise ValueError("Degenerate attribution map")

    return cam


def downsample_16(cam):
    image = Image.fromarray(cam.astype(np.float32), mode="F")
    resized = image.resize(
        (TARGET_SIZE, TARGET_SIZE),
        resample=Image.Resampling.BILINEAR,
    )
    return np.asarray(resized, dtype=np.float32)


def cosine_similarity(map_a, map_b):
    a = torch.from_numpy(map_a.reshape(1, -1).copy())
    b = torch.from_numpy(map_b.reshape(1, -1).copy())
    return float(F.cosine_similarity(a, b).item())


def evaluate_image(model, model_name, image_tensor, noise_std, seed):
    device = image_tensor.device
    baseline_cam = generate_cam(model, model_name, image_tensor)
    baseline_16 = downsample_16(baseline_cam)

    generator = torch.Generator(device=device)
    generator.manual_seed(seed)

    similarities_224 = []
    similarities_16 = []
    failures = []

    for perturbation_index in range(1, N_PERTURBATIONS + 1):
        noise = torch.randn(
            image_tensor.shape,
            generator=generator,
            device=device,
            dtype=image_tensor.dtype,
        ) * noise_std

        perturbed = image_tensor + noise

        try:
            changed_cam = generate_cam(
                model,
                model_name,
                perturbed,
            )
            changed_16 = downsample_16(changed_cam)

            similarities_224.append(
                cosine_similarity(baseline_cam, changed_cam)
            )
            similarities_16.append(
                cosine_similarity(baseline_16, changed_16)
            )

        except Exception as exc:
            failures.append({
                "perturbation_index": perturbation_index,
                "error_type": type(exc).__name__,
                "error": str(exc)[:500],
            })

        del noise, perturbed

    def stats(values):
        if not values:
            return {
                "mean": None,
                "std": None,
                "min": None,
                "max": None,
            }

        arr = np.asarray(values, dtype=np.float64)
        return {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if len(arr) > 1 else None,
            "min": float(arr.min()),
            "max": float(arr.max()),
        }

    return {
        "status": (
            "complete" if len(similarities_16) == N_PERTURBATIONS
            else "partial" if similarities_16
            else "inconclusive"
        ),
        "noise_std": float(noise_std),
        "n_requested": N_PERTURBATIONS,
        "n_successful": len(similarities_16),
        "n_failed": len(failures),
        "failed_perturbations": failures,
        "cosine_224": stats(similarities_224),
        "cosine_16": stats(similarities_16),
    }


def main():
    parser = argparse.ArgumentParser(
        description="NIH test-set attribution stability evaluation"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["Swin", "XCiT", "VMamba"],
        default=["Swin", "XCiT", "VMamba"],
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=2,
        help="Number of test images; use 2 for the initial smoke test.",
    )
    parser.add_argument(
        "--noise-stds",
        nargs="+",
        type=float,
        default=[0.01],
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "experiment-results" / "nih_attribution_stability",
    )
    args = parser.parse_args()

    if args.limit < 1:
        raise ValueError("--limit must be at least 1")

    if not args.noise_stds or any(
        value <= 0 for value in args.noise_stds
    ):
        raise ValueError("All noise standard deviations must be positive.")

    if not SPLIT_CSV.is_file():
        raise FileNotFoundError(SPLIT_CSV)

    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(IMAGE_DIR)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. This evaluator requires CUDA for "
            "the current VMamba implementation."
        )

    device = torch.device("cuda")
    print(f"Device: {device}")
    print(f"Split CSV: {SPLIT_CSV}")
    print(f"Image directory: {IMAGE_DIR}")

    dataset = NIHCXRDataset(
        csv_path=SPLIT_CSV,
        image_dir=IMAGE_DIR,
        split="test",
        image_size=224,
    )

    metadata = dataset.data.reset_index(drop=True)

    if len(dataset) != 584:
        raise RuntimeError(
            f"Expected 584 test images, found {len(dataset)}"
        )

    if metadata["Patient ID"].nunique() != 584:
        raise RuntimeError("Test split does not contain 584 unique patients.")

    if metadata["View Position"].value_counts().to_dict() != {
        "AP": 292,
        "PA": 292,
    }:
        raise RuntimeError("Unexpected AP/PA distribution.")

    # Balanced, deterministic AP/PA subset
    ap_indices = metadata.index[metadata["View Position"].astype(str).str.upper() == "AP"].tolist()
    pa_indices = metadata.index[metadata["View Position"].astype(str).str.upper() == "PA"].tolist()

    if args.limit == 100:
        rng = np.random.default_rng(BASE_SEED)
        selected_ap = sorted(rng.choice(ap_indices, size=50, replace=False).tolist())
        selected_pa = sorted(rng.choice(pa_indices, size=50, replace=False).tolist())
        selected_indices = sorted(selected_ap + selected_pa)
    else:
        selected_indices = list(range(min(args.limit, len(dataset))))

    print(f"Images selected: {len(selected_indices)}")
    print(f"Selected AP: {sum(metadata.iloc[i]['View Position'] == 'AP' for i in selected_indices)}")
    print(f"Selected PA: {sum(metadata.iloc[i]['View Position'] == 'PA' for i in selected_indices)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []

    for model_name in args.models:
        model = load_model(model_name, device)

        try:
            for image_index in tqdm(
                selected_indices,
                desc=f"{model_name}",
                unit="image",
            ):
                sample = dataset[image_index]
                image_tensor = sample["image"].unsqueeze(0).to(device)

                image_name = str(sample["image_name"])
                patient_id = int(sample["patient_id"])
                view = str(sample["view"])
                label = int(sample["label"].item())

                for noise_index, noise_std in enumerate(args.noise_stds):
                    # Fixed, distinct seed for each image/model/noise level.
                    seed = (
                        BASE_SEED
                        + image_index * 100_000
                        + noise_index * 1_000
                        + args.models.index(model_name) * 10_000_000
                    )

                    print(
                        f"\n{model_name} | {image_name} | "
                        f"{view} | noise={noise_std}"
                    )

                    try:
                        result = evaluate_image(
                            model,
                            model_name,
                            image_tensor,
                            noise_std,
                            seed,
                        )

                        row = {
                            "model": model_name,
                            "image_name": image_name,
                            "patient_id": patient_id,
                            "view": view,
                            "label_binary": label,
                            "seed": seed,
                            **result,
                        }

                    except Exception as exc:
                        row = {
                            "model": model_name,
                            "image_name": image_name,
                            "patient_id": patient_id,
                            "view": view,
                            "label_binary": label,
                            "seed": seed,
                            "noise_std": float(noise_std),
                            "status": "baseline_failed",
                            "n_requested": N_PERTURBATIONS,
                            "n_successful": 0,
                            "n_failed": N_PERTURBATIONS,
                            "failed_perturbations": [],
                            "cosine_224": {
                                "mean": None, "std": None,
                                "min": None, "max": None,
                            },
                            "cosine_16": {
                                "mean": None, "std": None,
                                "min": None, "max": None,
                            },
                            "baseline_error": (
                                f"{type(exc).__name__}: {str(exc)[:500]}"
                            ),
                        }

                    all_rows.append(row)

                    # Save progressively so completed work is not lost.
                    save_results(all_rows, args.output_dir)

                del image_tensor
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        finally:
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    save_results(all_rows, args.output_dir)
    print("\nEvaluation finished.")
    print(f"Results saved in: {args.output_dir.resolve()}")


def save_results(rows, output_dir):
    if not rows:
        return

    flat_rows = []

    for row in rows:
        flat = {
            key: value
            for key, value in row.items()
            if key not in ("cosine_224", "cosine_16", "failed_perturbations")
        }

        for resolution in ("cosine_224", "cosine_16"):
            for metric, value in row.get(resolution, {}).items():
                flat[f"{resolution}_{metric}"] = value

        flat["failed_perturbations_json"] = json.dumps(
            row.get("failed_perturbations", [])
        )
        flat_rows.append(flat)

    results_df = pd.DataFrame(flat_rows)
    results_df.to_csv(
        output_dir / "stability_per_image.csv",
        index=False,
    )

    summary_rows = []

    for (model, noise_std, view), group in results_df.groupby(
        ["model", "noise_std", "view"],
        dropna=False,
    ):
        for resolution in ("cosine_224", "cosine_16"):
            values = pd.to_numeric(
                group[f"{resolution}_mean"],
                errors="coerce",
            ).dropna()

            summary_rows.append({
                "model": model,
                "noise_std": noise_std,
                "view": view,
                "resolution": resolution,
                "images": len(group),
                "images_with_valid_results": int(values.count()),
                "mean_image_cosine": (
                    float(values.mean()) if len(values) else None
                ),
                "std_across_image_means": (
                    float(values.std(ddof=1)) if len(values) > 1 else None
                ),
                "total_perturbations_requested": int(
                    group["n_requested"].fillna(0).sum()
                ),
                "total_perturbations_successful": int(
                    group["n_successful"].fillna(0).sum()
                ),
                "total_perturbations_failed": int(
                    group["n_failed"].fillna(0).sum()
                ),
            })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(
        output_dir / "stability_summary_by_view.csv",
        index=False,
    )

    with open(output_dir / "stability_results.json", "w", encoding="utf-8") as file:
        json.dump(rows, file, indent=2)


if __name__ == "__main__":
    main()

