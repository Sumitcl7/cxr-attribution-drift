import timm
import torch.nn as nn


MODEL_CONFIGS = {
    "swin": {
        "name": "swin_tiny_patch4_window7_224",
        "image_size": 224,
    },
    "xcit": {
        "name": "xcit_small_12_p8_224",
        "image_size": 224,
    },
    "vmamba": {
        "name": None,
        "image_size": 224,
    },
}


def build_research_model(architecture, pretrained=True):
    architecture = architecture.lower()

    if architecture not in MODEL_CONFIGS:
        raise ValueError(
            f"Unsupported architecture: {architecture}. "
            f"Choose from {list(MODEL_CONFIGS)}"
        )

    if architecture == "vmamba":
        raise NotImplementedError(
            "VMamba requires a separate compatible implementation."
        )

    model_name = MODEL_CONFIGS[architecture]["name"]

    model = timm.create_model(
        model_name,
        pretrained=pretrained,
        num_classes=1,
    )

    return model
