"""Models used in the OzFish comparison."""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models


class ConvBlock(nn.Sequential):
    """Convolution, batch normalization, ReLU, and 2x2 max-pooling block."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )


class SimpleCNN(nn.Module):
    """Four-block CNN trained entirely from scratch."""

    def __init__(self, num_classes: int, dropout: float = 0.30):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
            ConvBlock(128, 256),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))


def build_resnet18(num_classes: int, pretrained: bool = True) -> nn.Module:
    """Create ResNet-18 with a task-specific classification head."""

    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def freeze_resnet_backbone(model: nn.Module) -> None:
    """Freeze all ResNet parameters except the final classification head."""

    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.fc.parameters():
        parameter.requires_grad = True


def unfreeze_resnet_layer4(model: nn.Module) -> None:
    """Unfreeze the final residual block (layer4) and classification head for stage-2 fine-tuning."""

    for parameter in model.layer4.parameters():
        parameter.requires_grad = True
    for parameter in model.fc.parameters():
        parameter.requires_grad = True


def parameter_counts(model: nn.Module) -> dict[str, int]:
    """Return total and currently trainable parameter counts for a PyTorch model."""

    return {
        "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameters": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
    }
