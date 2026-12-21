
from __future__ import annotations

import numpy as np
import torch


def extract_model_features(model, model_name, input_tensor):
    """
    Extract the same pre-classification representations used
    by the original NIH research extraction scripts.

    Returns CPU NumPy arrays:
        logits:        (N, 1)
        probabilities: (N, 1)
        embeddings:    (N, D)
    """

    name = model_name.strip().lower()

    model.eval()
    captured = {}

    if name in ("swin", "xcit"):
        with torch.inference_mode():
            features = model.forward_features(input_tensor)

            embedding = model.forward_head(
                features,
                pre_logits=True,
            )

            logits = model.forward_head(features)

    elif name == "vmamba":

        def capture_embedding(module, inputs, output):
            captured["embedding"] = output.detach()

        hook = model.classifier.flatten.register_forward_hook(
            capture_embedding
        )

        try:
            with torch.inference_mode():
                logits = model(input_tensor)
        finally:
            hook.remove()

        if "embedding" not in captured:
            raise RuntimeError(
                "VMamba embedding hook did not execute."
            )

        embedding = captured["embedding"]

    else:
        raise ValueError(
            f"Unsupported model architecture: {model_name}"
        )

    logits = logits.reshape(-1, 1)

    if embedding.ndim != 2:
        raise RuntimeError(
            f"{model_name}: expected 2D embedding, "
            f"received {tuple(embedding.shape)}"
        )

    if logits.shape[0] != embedding.shape[0]:
        raise RuntimeError(
            f"{model_name}: logits and embedding "
            "batch dimensions differ."
        )

    probabilities = torch.sigmoid(logits)

    logits_np = logits.detach().float().cpu().numpy()
    probabilities_np = probabilities.detach().float().cpu().numpy()
    embeddings_np = embedding.detach().float().cpu().numpy()

    for label, values in (
        ("logits", logits_np),
        ("probabilities", probabilities_np),
        ("embeddings", embeddings_np),
    ):
        if not np.isfinite(values).all():
            raise RuntimeError(
                f"{model_name}: non-finite values in {label}."
            )

    return {
        "logits": logits_np,
        "probabilities": probabilities_np,
        "embeddings": embeddings_np,
    }
