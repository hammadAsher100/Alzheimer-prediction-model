"""ResNet-18 established backbone and standalone baseline classifier."""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as tv_models


class ResNet18Classifier(nn.Module):
    """Torchvision ResNet-18 wrapper exposing spatial feature maps and 4-class head."""

    def __init__(self, num_classes: int = 4, pretrained: bool = True, dropout: float = 0.0) -> None:
        super().__init__()
        weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = tv_models.resnet18(weights=weights)

        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.avgpool = backbone.avgpool

        self.num_features = 512
        self.num_classes = num_classes
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.fc = nn.Linear(self.num_features, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x

    def forward_pre_logits(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.forward_features(x)
        pooled = self.avgpool(feats).flatten(1)
        return pooled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = self.forward_pre_logits(x)
        return self.fc(self.drop(pooled))


def build_resnet18(num_classes: int = 4, pretrained: bool = True, dropout: float = 0.0) -> ResNet18Classifier:
    return ResNet18Classifier(num_classes=num_classes, pretrained=pretrained, dropout=dropout)
