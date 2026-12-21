
import base64
import copy
import io

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from pytorch_grad_cam import GradCAMPlusPlus
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


# ============================================================
# MODEL-SPECIFIC TARGET LAYERS
# ============================================================

TARGET_LAYERS = {
    "Swin": "layers.3.blocks.1.norm1",
    "XCiT": "blocks.11.norm1",
    "VMamba": "layers.3.blocks.1",
}

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


# ============================================================
# ARCHITECTURE-SPECIFIC RESHAPE TRANSFORMS
# ============================================================

def reshape_swin(tensor):
    """
    Swin output:
    [B, H, W, C] -> [B, C, H, W]
    """
    return tensor.permute(0, 3, 1, 2)


def reshape_xcit(tensor):
    """
    XCiT output:
    [B, N, C] -> [B, C, H, W]
    """

    batch, tokens, channels = tensor.shape

    height = width = int(tokens ** 0.5)

    if height * width != tokens:
        raise ValueError(
            f"Unexpected XCiT token count: {tokens}"
        )

    return (
        tensor.reshape(batch, height, width, channels)
        .permute(0, 3, 1, 2)
    )


def get_target_layer(model, model_name):

    if model_name == "Swin":
        return model.layers[-1].blocks[-1].norm1

    if model_name == "XCiT":
        return model.blocks[-1].norm1

    if model_name == "VMamba":
        return model.layers[-1].blocks[-1]

    raise ValueError(
        f"Unknown model: {model_name}"
    )


def get_reshape_transform(model_name):

    if model_name == "Swin":
        return reshape_swin

    if model_name == "XCiT":
        return reshape_xcit

    if model_name == "VMamba":
        return None

    raise ValueError(
        f"Unknown model: {model_name}"
    )


# ============================================================
# IMAGE OVERLAY
# ============================================================

def overlay_png(original, cam):

    original = original.convert("L").resize((224, 224))

    gray = np.asarray(
        original,
        dtype=np.float32
    ) / 255.0

    heat = cam.detach().cpu().numpy()

    red = np.clip(1.5 * heat, 0, 1)

    green = np.clip(
        1.5 - np.abs(2 * heat - 1) * 1.5,
        0,
        1,
    )

    blue = np.clip(
        1.2 - 1.5 * heat,
        0,
        1,
    )

    color = np.stack(
        [red, green, blue],
        axis=-1,
    )

    base = np.stack(
        [gray] * 3,
        axis=-1,
    )

    result = np.clip(
        0.55 * base + 0.45 * color,
        0,
        1,
    )

    image = Image.fromarray(
        (result * 255).astype(np.uint8)
    )

    buffer = io.BytesIO()

    image.save(
        buffer,
        format="PNG",
    )

    return base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")


# ============================================================
# GRAD-CAM++ EXPLANATION
# ============================================================

def generate_explanation(
    model,
    model_name,
    input_tensor,
    original_image,
    device,
):

    target_layer = get_target_layer(
        model,
        model_name,
    )

    reshape_transform = get_reshape_transform(
        model_name
    )

    model.eval()

    x = input_tensor.to(device)

    # GradCAMPlusPlus internally handles activation hooks,
    # gradient computation and attribution generation.
    #
    # Do not wrap this operation in inference_mode().

    with GradCAMPlusPlus(
        model=model,
        target_layers=[target_layer],
        reshape_transform=reshape_transform,
    ) as cam_generator:

        grayscale_cam = cam_generator(
            input_tensor=x,
            targets=[
                ClassifierOutputTarget(0)
            ],
        )[0]

    if not np.isfinite(grayscale_cam).all():
        raise ValueError(
            "Non-finite attribution map"
        )

    grayscale_cam = np.clip(
        grayscale_cam.astype(np.float32),
        0.0,
        1.0,
    )

    if (
        grayscale_cam.max() -
        grayscale_cam.min()
    ) < 1e-8:

        raise ValueError(
            "Degenerate attribution map"
        )

    cam_tensor = torch.from_numpy(
        grayscale_cam.copy()
    ).to(device)

    # Calculate the positive-class probability.
    with torch.no_grad():

        logits = model(x).reshape(-1)

        score = torch.sigmoid(
            logits[0]
        ).item()

    return {
        "status": "success",
        "score": float(score),
        "target_layer": TARGET_LAYERS[model_name],
        "activation_shape": None,
        "heatmap_size": "224x224",
        "overlay_png_base64": overlay_png(
            original_image,
            cam_tensor,
        ),
        "cam": cam_tensor.detach(),
        "method": "Grad-CAM++ (pytorch-grad-cam)",
        "notice": (
            "Experimental research visualization. "
            "Not a clinical diagnosis. "
            "Attribution quality and faithfulness require "
            "independent validation."
        ),
    }


# ============================================================
# DELETION DIAGNOSTIC
# ============================================================

def normalized_mean_baseline(x):
    """
    Zero in normalized ImageNet space corresponds to
    the ImageNet mean RGB value, not black.
    """
    return torch.zeros_like(x)


def deletion_test(
    model,
    input_tensor,
    cam,
    device,
):

    x = input_tensor.to(device).detach()

    with torch.no_grad():

        original_score = torch.sigmoid(
            model(x).reshape(-1)[0]
        ).item()

    cam = cam.detach().to(device)

    order = torch.argsort(
        cam.flatten(),
        descending=True,
    )

    fractions = [
        0.0,
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
    ]

    curve = []

    baseline = normalized_mean_baseline(x)

    for fraction in fractions:

        count = int(
            len(order) * fraction
        )

        mask = torch.ones(
            224 * 224,
            device=device,
            dtype=x.dtype,
        )

        mask[order[:count]] = 0

        mask = mask.reshape(
            1,
            1,
            224,
            224,
        )

        masked = (
            x * mask
            + baseline * (1 - mask)
        )

        with torch.no_grad():

            score = torch.sigmoid(
                model(masked).reshape(-1)[0]
            ).item()

        curve.append({
            "fraction_removed": fraction,
            "score": score,
        })

    return {
        "baseline_score": original_score,
        "curve": curve,
        "score_drop_at_50_percent": (
            original_score - curve[-1]["score"]
        ),
        "mask_baseline": (
            "ImageNet mean in normalized space"
        ),
        "interpretation": (
            "Score reduction after removing highly attributed "
            "regions is a diagnostic of attribution faithfulness. "
            "It is not conclusive and depends on the masking baseline."
        ),
    }


# ============================================================
# ATTRIBUTION STABILITY DIAGNOSTIC
# ============================================================



def stability_test(
    model,
    model_name,
    input_tensor,
    original_image,
    device,
):
    """
    Repeated Grad-CAM++ stability test.

    Failed or degenerate perturbations are recorded,
    never silently treated as successful comparisons.
    """

    import numpy as np

    n_perturbations = 20
    perturbation_std = 0.01
    random_seed = 42

    baseline = generate_explanation(
        model,
        model_name,
        input_tensor,
        original_image,
        device,
    )["cam"]

    x = input_tensor.to(device).detach()

    generator = torch.Generator(device=x.device)
    generator.manual_seed(random_seed)

    similarities = []
    failed_indices = []

    for index in range(n_perturbations):

        noise = torch.randn(
            x.shape,
            generator=generator,
            device=x.device,
            dtype=x.dtype,
        ) * perturbation_std

        perturbed = x + noise

        try:
            changed = generate_explanation(
                model,
                model_name,
                perturbed,
                original_image,
                device,
            )["cam"]

        except ValueError as exc:
            if "Degenerate attribution map" not in str(exc):
                raise

            failed_indices.append(index + 1)
            continue

        a = baseline.flatten()
        b = changed.flatten()

        similarity = F.cosine_similarity(
            a.unsqueeze(0),
            b.unsqueeze(0),
        ).item()

        similarities.append(float(similarity))

    values = np.asarray(similarities, dtype=np.float64)

    if len(values) == 0:
        return {
            "status": "inconclusive",
            "cosine_similarity": None,
            "cosine_similarity_std": None,
            "cosine_similarity_min": None,
            "cosine_similarity_max": None,
            "individual_similarities": [],
            "n_perturbations": n_perturbations,
            "n_successful": 0,
            "n_failed": len(failed_indices),
            "failed_indices": failed_indices,
            "perturbation_std": perturbation_std,
            "random_seed": random_seed,
            "reason": "No valid perturbed attribution maps.",
        }

    status = (
        "complete"
        if len(values) == n_perturbations
        else "partial"
    )

    return {
        "status": status,
        "cosine_similarity": float(values.mean()),
        "cosine_similarity_std": (
            float(values.std(ddof=1))
            if len(values) > 1
            else None
        ),
        "cosine_similarity_min": float(values.min()),
        "cosine_similarity_max": float(values.max()),
        "individual_similarities": similarities,
        "n_perturbations": n_perturbations,
        "n_successful": len(values),
        "n_failed": len(failed_indices),
        "failed_indices": failed_indices,
        "perturbation_std": perturbation_std,
        "perturbation_space": "ImageNet-normalized input",
        "random_seed": random_seed,
        "interpretation": (
            "Statistics use valid perturbations only. "
            "Incomplete results must be interpreted cautiously."
        ),
    }




# ============================================================
# WEIGHT RANDOMIZATION DIAGNOSTIC
# ============================================================

def weight_randomization_test(
    model,
    model_name,
    input_tensor,
    original_image,
    device,
):

    """
    Compare trained-model attribution with attribution
    from a copy whose parameters have been randomized.

    The original trained model is never modified.
    """

    randomized_model = copy.deepcopy(
        model
    ).to(device).eval()

    try:

        trained = generate_explanation(
            model,
            model_name,
            input_tensor,
            original_image,
            device,
        )["cam"]

        # Randomize all learned parameters in the copy.
        with torch.no_grad():

            for parameter in randomized_model.parameters():

                parameter.copy_(
                    torch.randn_like(parameter) * 0.02
                )

        try:

            randomized = generate_explanation(
                randomized_model,
                model_name,
                input_tensor,
                original_image,
                device,
            )["cam"]

        except ValueError as exc:

            if "Degenerate attribution map" not in str(exc):
                raise

            return {
                "status": "inconclusive",
                "test": "Full parameter randomization",
                "reason": (
                    "The randomized model produced a degenerate "
                    "attribution map. Similarity cannot be calculated."
                ),
            }

        similarity = F.cosine_similarity(
            trained.flatten().unsqueeze(0),
            randomized.flatten().unsqueeze(0),
        ).item()

        return {
            "status": "completed",
            "randomized_map_similarity": float(similarity),
            "test": "Full parameter randomization",
            "interpretation": (
                "Lower similarity suggests the attribution "
                "depends on learned parameters. This is a "
                "preliminary sanity check, not proof of faithfulness."
            ),
        }

    finally:

        del randomized_model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
