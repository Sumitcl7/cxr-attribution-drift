import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


def build_resnet18_baseline(pretrained=True):
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)

    # Freeze the early feature extractor for the initial low-resource baseline.
    for parameter in model.parameters():
        parameter.requires_grad = False

    # Fine-tune the final residual block and binary classifier.
    for parameter in model.layer4.parameters():
        parameter.requires_grad = True

    input_features = model.fc.in_features
    model.fc = nn.Linear(input_features, 1)

    return model
