"""Hybrid dual-branch network: ConvNeXt V2-Femto (novel) + ResNet-18 (established) with SE channel-gate."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.models.convnextv2 import ConvNeXtV2, LayerNorm2d, build_convnextv2
from common.models.resnet18 import ResNet18Classifier
from common.utils import load_checkpoint


class SEChannelGate(nn.Module):
    """Squeeze-and-Excitation channel attention gate over concatenated branch features."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(16, channels // reduction)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=(-2, -1), keepdim=True)
        w = self.fc1(w)
        w = self.act(w)
        w = torch.sigmoid(self.fc2(w))
        return x * w


class HybridConvNeXtResNet(nn.Module):
    """Dual-branch hybrid joining ConvNeXt V2-Femto (384ch) and ResNet-18 (512ch)."""

    def __init__(
        self,
        num_classes: int = 4,
        convnext_variant: str = "femto",
        branch_b_name: str = "resnet18",
        drop_path_rate: float = 0.1,
        dropout: float = 0.3,
        proj_channels: int = 256,
        use_aux_heads: bool = True,
        pretrained_branches: bool = True,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.branch_b_name = branch_b_name
        self.use_aux_heads = use_aux_heads

        self.branch_a: ConvNeXtV2 = build_convnextv2(
            variant=convnext_variant,
            num_classes=num_classes,
            drop_path_rate=drop_path_rate,
            pretrained=pretrained_branches,
        )
        if branch_b_name == "resnet18":
            self.branch_b = ResNet18Classifier(
                num_classes=num_classes,
                pretrained=pretrained_branches,
            )
        else:
            from common.models.radimagenet import build_radimagenet_branch

            self.branch_b = build_radimagenet_branch(
                arch=branch_b_name,
                num_classes=num_classes,
                pretrained=pretrained_branches,
            )

        ch_a = self.branch_a.num_features  # 384 for Femto
        ch_b = self.branch_b.num_features  # 512 for ResNet-18
        fused_ch = proj_channels * 2

        self.proj_a = nn.Sequential(
            nn.Conv2d(ch_a, proj_channels, kernel_size=1, bias=False),
            LayerNorm2d(proj_channels, eps=1e-6),
        )
        self.proj_b = nn.Sequential(
            nn.Conv2d(ch_b, proj_channels, kernel_size=1, bias=False),
            LayerNorm2d(proj_channels, eps=1e-6),
        )
        self.se_gate = SEChannelGate(fused_ch, reduction=8)
        self.head_norm = nn.LayerNorm(fused_ch, eps=1e-6)
        self.head_drop = nn.Dropout(dropout)
        self.head_fc = nn.Linear(fused_ch, num_classes)

        if use_aux_heads:
            self.aux_head_a = nn.Linear(ch_a, num_classes)
            self.aux_head_b = nn.Linear(ch_b, num_classes)
        else:
            self.aux_head_a = None
            self.aux_head_b = None

    def load_branch_a_checkpoint(self, ckpt_path: Path) -> None:
        """Load trained Model 1 weights strictly into Branch A."""
        ckpt = load_checkpoint(ckpt_path, map_location="cpu")
        state = ckpt["model_state_dict"]
        self.branch_a.load_state_dict(state, strict=True)

    def configure_stage(self, stage: int) -> None:
        """Stage 1: freeze Branch A, keep Branch B BatchNorm eval; Stage 2: unfreeze all."""
        if stage == 1:
            for p in self.branch_a.parameters():
                p.requires_grad = False
            for p in self.branch_b.parameters():
                p.requires_grad = True
            self.branch_a.eval()
        elif stage == 2:
            for p in self.parameters():
                p.requires_grad = True
        else:
            raise ValueError(f"Invalid stage {stage}; expected 1 or 2.")

    def freeze_branch_b_bn(self) -> None:
        """Put ResNet-18 BatchNorm layers in eval mode during Stage 1."""
        for m in self.branch_b.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()

    def forward_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat_a = self.branch_a.forward_features(x)
        feat_b = self.branch_b.forward_features(x)
        if feat_b.shape[-2:] != feat_a.shape[-2:]:
            feat_b = F.interpolate(feat_b, size=feat_a.shape[-2:], mode="bilinear", align_corners=False)

        pa = self.proj_a(feat_a)
        pb = self.proj_b(feat_b)
        fused = torch.cat([pa, pb], dim=1)
        gated = self.se_gate(fused)
        return gated, feat_a, feat_b

    def forward_with_aux(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        gated, feat_a, feat_b = self.forward_features(x)
        pooled = self.head_norm(gated.mean(dim=(-2, -1)))
        logits = self.head_fc(self.head_drop(pooled))

        aux_a = self.aux_head_a(feat_a.mean(dim=(-2, -1))) if self.aux_head_a is not None else None
        aux_b = self.aux_head_b(feat_b.mean(dim=(-2, -1))) if self.aux_head_b is not None else None
        return logits, aux_a, aux_b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _, _ = self.forward_with_aux(x)
        return logits


def build_hybrid(
    num_classes: int = 4,
    convnext_variant: str = "femto",
    branch_b_name: str = "resnet18",
    drop_path_rate: float = 0.1,
    dropout: float = 0.3,
    use_aux_heads: bool = True,
    pretrained_branches: bool = True,
    branch_a_ckpt: Path | None = None,
) -> HybridConvNeXtResNet:
    model = HybridConvNeXtResNet(
        num_classes=num_classes,
        convnext_variant=convnext_variant,
        branch_b_name=branch_b_name,
        drop_path_rate=drop_path_rate,
        dropout=dropout,
        use_aux_heads=use_aux_heads,
        pretrained_branches=pretrained_branches,
    )
    if branch_a_ckpt is not None:
        model.load_branch_a_checkpoint(branch_a_ckpt)
    return model
