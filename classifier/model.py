"""Classifier models (issue M1-02).

SmallCNN: 3 blocks (2 x conv + BatchNorm + ReLU, then max-pool), a 4x4 spatial grid,
a hidden layer, dropout and a linear layer. Under 1 million parameters.
Input: float tensor (N, 3, 64, 64) in [0, 1]. Output: raw logits (N, 43).
Normalization with the dataset mean and std is done inside the model, so
callers (training, inference, CARLA) all pass plain [0, 1] images.
"""
from __future__ import annotations

import torch
from torch import nn

from common.interface import NUM_CLASSES

# GTSRB mean and std are close to these; a fixed constant keeps the model self-contained.
MEAN = (0.34, 0.31, 0.32)
STD = (0.27, 0.26, 0.27)


class Normalize(nn.Module):
    def __init__(self, mean=MEAN, std=STD):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    """Two 3x3 convolutions (each with BatchNorm and ReLU), then halve the size."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.3):
        super().__init__()
        self.normalize = Normalize()
        self.features = nn.Sequential(conv_block(3, 32), conv_block(32, 64), conv_block(64, 128))
        # keep a 4x4 grid so the head still knows WHERE each feature is in the sign
        self.pool = nn.AdaptiveAvgPool2d(4)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(128 * 4 * 4, 256), nn.ReLU(inplace=True),
                                  nn.Dropout(dropout), nn.Linear(256, num_classes))

    def forward(self, x):
        x = self.features(self.normalize(x))
        return self.head(self.pool(x))


def build_model(name: str = "smallcnn", num_classes: int = NUM_CLASSES, dropout: float = 0.3,
                pretrained: bool = True) -> nn.Module:
    if name == "smallcnn":
        return SmallCNN(num_classes, dropout)
    if name == "resnet18":
        from torchvision import models

        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        net.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(net.fc.in_features, num_classes))
        return nn.Sequential(Normalize(), net)
    raise ValueError(f"unknown model '{name}' (use smallcnn or resnet18)")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
