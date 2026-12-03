
import base64
import io

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


TARGET_LAYERS = {
    "Swin": "layers.3.blocks.1",
    "XCiT": "blocks.11.local_mp.conv2",
    "VMamba": "layers.3.blocks.1",
}

# ImageNet normalization used by backend/main.py
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def to_nchw(x, model_name):
    if model_name == "Swin":
        return x.permute(0, 3, 1, 2)
    return x


def make_cam(activation, gradient, model_name):
    activation = to_nchw(activation, model_name)
    gradient = to_nchw(gradient, model_name)

    grad2 = gradient.pow(2)
    grad3 = gradient.pow(3)

    activation_sum = activation.sum(
        dim=(2, 3), keepdim=True
    )

    denominator = (
        2 * grad2 + activation_sum * grad3 + 1e-8
    )

    alpha = grad2 / denominator
    weights = (
        alpha * F.relu(gradient)
    ).sum(dim=(2, 3), keepdim=True)

    cam = (weights * activation).sum(dim=1, keepdim=True)
    cam = F.relu(cam)

    cam = F.interpolate(
        cam,
        size=(224, 224),
        mode="bilinear",
        align_corners=False,
    )[0, 0]

    if not torch.isfinite(cam).all():
        raise ValueError("Non-finite attribution map")

    lo, hi = cam.min(), cam.max()

    if (hi - lo).item() < 1e-8:
        raise ValueError("Degenerate attribution map")

    return ((cam - lo) / (hi - lo)).detach()


def overlay_png(original, cam):
    original = original.convert("L").resize((224, 224))
    gray = np.asarray(original, dtype=np.float32) / 255.0

    heat = cam.detach().cpu().numpy()

    red = np.clip(1.5 * heat, 0, 1)
    green = np.clip(
        1.5 - np.abs(2 * heat - 1) * 1.5, 0, 1
    )
    blue = np.clip(1.2 - 1.5 * heat, 0, 1)

    color = np.stack([red, green, blue], axis=-1)
    base = np.stack([gray] * 3, axis=-1)

    result = np.clip(
        0.55 * base + 0.45 * color, 0, 1
    )

    image = Image.fromarray(
        (result * 255).astype(np.uint8)
    )

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    return base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")


def generate_explanation(
    model,
    model_name,
    input_tensor,
    original_image,
    device,
):
    target_name = TARGET_LAYERS[model_name]
    target = model.get_submodule(target_name)

    captured = {}

    def hook(module, inputs, output):
        captured["activation"] = output

    handle = target.register_forward_hook(hook)

    try:
        model.eval()
        x = input_tensor.to(device).detach()

        with torch.enable_grad():
            x.requires_grad_(True)
            logits = model(x)
            score = logits.reshape(-1)[0]
            activation = captured["activation"]

            gradient = torch.autograd.grad(
                score,
                activation,
                retain_graph=False,
                create_graph=False,
            )[0]

        cam = make_cam(
            activation.detach(),
            gradient.detach(),
            model_name,
        )

        return {
            "status": "success",
            "score": float(
                torch.sigmoid(score.detach()).item()
            ),
            "target_layer": target_name,
            "activation_shape": list(activation.shape),
            "heatmap_size": "224x224",
            "overlay_png_base64": overlay_png(
                original_image, cam
            ),
            "cam": cam.detach(),
            "method": "Gradient-based Grad-CAM++ approximation",
            "notice": (
                "Experimental research visualization. "
                "Not a clinical diagnosis. "
                "Higher-order Grad-CAM++ verification is pending."
            ),
        }

    finally:
        handle.remove()


def normalized_mean_baseline(x):
    """
    Zero in normalized ImageNet space corresponds to
    the ImageNet mean RGB value, not black.
    """
    return torch.zeros_like(x)


def deletion_test(model, input_tensor, cam, device):
    """
    Progressively replace the highest-attribution pixels
    with the normalized mean-image baseline.
    """
    x = input_tensor.to(device).detach()

    with torch.no_grad():
        original_score = torch.sigmoid(
            model(x).reshape(-1)[0]
        ).item()

    cam = cam.detach().to(device)
    order = torch.argsort(cam.flatten(), descending=True)

    fractions = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    curve = []

    baseline = normalized_mean_baseline(x)

    for fraction in fractions:
        count = int(len(order) * fraction)

        mask = torch.ones(
            224 * 224,
            device=device,
            dtype=x.dtype,
        )
        mask[order[:count]] = 0
        mask = mask.reshape(1, 1, 224, 224)

        masked = x * mask + baseline * (1 - mask)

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
        "mask_baseline": "ImageNet mean in normalized space",
        "interpretation": (
            "Score reduction after removing highly attributed "
            "regions is a diagnostic of attribution faithfulness. "
            "It is not conclusive and depends on the masking baseline."
        ),
    }


def stability_test(
    model,
    model_name,
    input_tensor,
    original_image,
    device,
):
    """
    Compare attribution maps after small Gaussian perturbations
    in normalized input space. No [0,1] clamp is applied.
    """
    baseline = generate_explanation(
        model,
        model_name,
        input_tensor,
        original_image,
        device,
    )["cam"]

    x = input_tensor.to(device).detach()

    # Small perturbation in normalized tensor space.
    noise = torch.randn_like(x) * 0.01
    perturbed = x + noise

    changed = generate_explanation(
        model,
        model_name,
        perturbed,
        original_image,
        device,
    )["cam"]

    a = baseline.flatten()
    b = changed.flatten()

    similarity = F.cosine_similarity(
        a.unsqueeze(0),
        b.unsqueeze(0),
    ).item()

    return {
        "cosine_similarity": float(similarity),
        "perturbation_std": 0.01,
        "perturbation_space": "ImageNet-normalized input",
        "interpretation": (
            "Higher similarity indicates greater attribution "
            "stability for this particular perturbation. "
            "Repeat across images and random seeds for robust evidence."
        ),
    }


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

    A degenerate randomized map is reported as inconclusive.
    The original trained model is never modified.
    """
    import copy

    randomized_model = copy.deepcopy(model).to(device).eval()

    try:
        trained = generate_explanation(
            model,
            model_name,
            input_tensor,
            original_image,
            device,
        )["cam"]

        # Randomize all learned parameters in the copied model.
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

