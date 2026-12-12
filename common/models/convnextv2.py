"""Own implementation of ConvNeXt V2 (CVPR 2023) with Global Response Normalization (GRN).

Module hierarchy and parameter names intentionally align with timm's `convnextv2` layout
so official ImageNet-1k FCMAE weights can be mapped explicitly and verified for numerical parity.
"""

from __future__ import annotations

import os
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

CONVNEXTV2_VARIANTS: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {
    "atto": ((2, 2, 6, 2), (40, 80, 160, 320)),
    "femto": ((2, 2, 6, 2), (48, 96, 192, 384)),
    "pico": ((2, 2, 6, 2), (64, 128, 256, 512)),
    "nano": ((2, 2, 8, 2), (80, 160, 320, 640)),
}


def drop_path_fn(x: torch.Tensor, drop_prob: float = 0.0, training: bool = False) -> torch.Tensor:
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0:
        random_tensor = random_tensor.div(keep_prob)
    return x * random_tensor


class DropPath(nn.Module):
    """Stochastic depth per sample."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return drop_path_fn(x, self.drop_prob, self.training)


class LayerNorm2d(nn.Module):
    """Channel-wise LayerNorm for NCHW tensors."""

    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.normalized_shape = (num_channels,)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        return x.permute(0, 3, 1, 2)


class GlobalResponseNorm(nn.Module):
    """Global Response Normalization (GRN) for NCHW tensors (ConvNeXt V2)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gx = x.norm(p=2, dim=(2, 3), keepdim=True)
        nx = gx / (gx.mean(dim=1, keepdim=True) + self.eps)
        return x + torch.addcmul(self.bias.view(1, -1, 1, 1), self.weight.view(1, -1, 1, 1), x * nx)


class GlobalResponseNormMlp(nn.Module):
    """Inverted bottleneck MLP with 1x1 convolutions and GRN."""

    def __init__(self, dim: int, mlp_ratio: int = 4) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Conv2d(dim, hidden, kernel_size=1)
        self.act = nn.GELU()
        self.grn = GlobalResponseNorm(hidden)
        self.fc2 = nn.Conv2d(hidden, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.grn(x)
        x = self.fc2(x)
        return x


class ConvNeXtV2Block(nn.Module):
    """ConvNeXt V2 residual block: DWConv 7x7 -> LN -> 1x1 expand -> GELU -> GRN -> 1x1 project."""

    def __init__(self, dim: int, drop_path: float = 0.0) -> None:
        super().__init__()
        self.conv_dw = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = LayerNorm2d(dim, eps=1e-6)
        self.mlp = GlobalResponseNormMlp(dim, mlp_ratio=4)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.conv_dw(x)
        x = self.norm(x)
        x = self.mlp(x)
        return shortcut + self.drop_path(x)


class ConvNeXtV2Stage(nn.Module):
    """One ConvNeXt V2 resolution stage with optional 2x downsampling."""

    def __init__(
        self,
        in_chs: int,
        out_chs: int,
        depth: int,
        downsample: bool,
        drop_path_rates: Iterable[float],
    ) -> None:
        super().__init__()
        if downsample:
            self.downsample: nn.Module = nn.Sequential(
                LayerNorm2d(in_chs, eps=1e-6),
                nn.Conv2d(in_chs, out_chs, kernel_size=2, stride=2),
            )
        else:
            self.downsample = nn.Identity()

        self.blocks = nn.Sequential(
            *[ConvNeXtV2Block(out_chs, drop_path=dp) for dp in drop_path_rates]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.downsample(x)
        return self.blocks(x)


class ConvNeXtV2Head(nn.Module):
    """Global average pool + LayerNorm + linear classifier head."""

    def __init__(self, in_features: int, num_classes: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_features, eps=1e-6)
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor, pre_logits: bool = False) -> torch.Tensor:
        x = x.mean(dim=(-2, -1))
        x = self.norm(x)
        return x if pre_logits else self.fc(x)


class ConvNeXtV2(nn.Module):
    """Custom ConvNeXt V2 architecture."""

    def __init__(
        self,
        variant: str = "femto",
        in_chans: int = 3,
        num_classes: int = 4,
        drop_path_rate: float = 0.1,
    ) -> None:
        super().__init__()
        if variant not in CONVNEXTV2_VARIANTS:
            raise ValueError(f"Unknown ConvNeXtV2 variant '{variant}'. Expected one of {list(CONVNEXTV2_VARIANTS)}.")

        depths, dims = CONVNEXTV2_VARIANTS[variant]
        self.variant = variant
        self.depths = depths
        self.dims = dims
        self.num_features = dims[-1]
        self.num_classes = num_classes

        self.stem = nn.Sequential(
            nn.Conv2d(in_chans, dims[0], kernel_size=4, stride=4),
            LayerNorm2d(dims[0], eps=1e-6),
        )

        total_blocks = sum(depths)
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, total_blocks)]
        stages = []
        cursor = 0
        for stage_idx in range(4):
            in_chs = dims[stage_idx - 1] if stage_idx > 0 else dims[0]
            out_chs = dims[stage_idx]
            d = depths[stage_idx]
            stages.append(
                ConvNeXtV2Stage(
                    in_chs=in_chs,
                    out_chs=out_chs,
                    depth=d,
                    downsample=(stage_idx > 0),
                    drop_path_rates=dp_rates[cursor : cursor + d],
                )
            )
            cursor += d
        self.stages = nn.Sequential(*stages)
        self.head = ConvNeXtV2Head(dims[-1], num_classes)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def reset_classifier(self, num_classes: int) -> None:
        self.num_classes = num_classes
        self.head.fc = nn.Linear(self.num_features, num_classes)
        nn.init.trunc_normal_(self.head.fc.weight, std=0.02)
        nn.init.zeros_(self.head.fc.bias)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        return self.stages(x)

    def forward_pre_logits(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.forward_features(x)
        return self.head(feats, pre_logits=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.forward_features(x)
        return self.head(feats, pre_logits=False)


def map_timm_state_dict(
    donor_sd: dict[str, torch.Tensor],
    target_sd: dict[str, torch.Tensor],
    include_head_fc: bool = True,
    verbose: bool = True,
) -> dict[str, torch.Tensor]:
    """Explicitly map timm convnextv2 state_dict into our ConvNeXtV2 state_dict."""
    if verbose:
        print(f"--- Donor timm state_dict ({len(donor_sd)} keys) ---")
        for k, v in donor_sd.items():
            print(f"  donor  | {k:46s} {tuple(v.shape)}")
        print(f"--- Target ConvNeXtV2 state_dict ({len(target_sd)} keys) ---")
        for k, v in target_sd.items():
            print(f"  target | {k:46s} {tuple(v.shape)}")

    mapped: dict[str, torch.Tensor] = {}
    for k, target_val in target_sd.items():
        if not include_head_fc and k.startswith("head.fc."):
            mapped[k] = target_val.clone()
            continue
        if k not in donor_sd:
            raise KeyError(f"Missing key in timm donor state_dict: '{k}'")
        donor_val = donor_sd[k]
        if donor_val.shape != target_val.shape:
            if donor_val.numel() == target_val.numel():
                donor_val = donor_val.reshape(target_val.shape)
            else:
                raise ValueError(
                    f"Shape mismatch for key '{k}': donor {tuple(donor_val.shape)} vs target {tuple(target_val.shape)}"
                )
        mapped[k] = donor_val.clone()
    return mapped


def build_convnextv2(
    variant: str = "femto",
    num_classes: int = 4,
    drop_path_rate: float = 0.1,
    pretrained: bool = True,
    pretrained_tag: str = "convnextv2_femto.fcmae_ft_in1k",
    verbose_keys: bool = False,
) -> ConvNeXtV2:
    """Build custom ConvNeXtV2 and optionally load mapped timm ImageNet weights."""
    model = ConvNeXtV2(variant=variant, num_classes=1000 if pretrained else num_classes, drop_path_rate=drop_path_rate)
    if pretrained:
        import timm

        donor = timm.create_model(pretrained_tag, pretrained=True)
        mapped = map_timm_state_dict(
            donor.state_dict(),
            model.state_dict(),
            include_head_fc=True,
            verbose=verbose_keys,
        )
        model.load_state_dict(mapped, strict=True)
        if num_classes != 1000:
            model.reset_classifier(num_classes)
    return model


def build_convnextv2_llrd_param_groups(
    model: ConvNeXtV2,
    base_lr: float,
    head_lr: float,
    layer_decay: float = 0.75,
    weight_decay: float = 0.05,
) -> list[dict]:
    """Build AdamW parameter groups with stage-wise layer-wise LR decay (LLRD) and higher head LR."""
    # 5 depth groups: stem (depth 4), stages.0 (3), stages.1 (2), stages.2 (1), stages.3 (0), head (head_lr)
    groups: dict[tuple[str, float, float], list[nn.Parameter]] = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        wd = 0.0 if (param.ndim <= 1 or name.endswith(".bias") or ".norm." in name or ".grn." in name) else weight_decay
        if name.startswith("head."):
            lr = head_lr
            tag = "head"
        elif name.startswith("stages.3."):
            lr = base_lr * (layer_decay ** 0)
            tag = "stage3"
        elif name.startswith("stages.2."):
            lr = base_lr * (layer_decay ** 1)
            tag = "stage2"
        elif name.startswith("stages.1."):
            lr = base_lr * (layer_decay ** 2)
            tag = "stage1"
        elif name.startswith("stages.0."):
            lr = base_lr * (layer_decay ** 3)
            tag = "stage0"
        else:
            lr = base_lr * (layer_decay ** 4)
            tag = "stem"

        key = (tag, lr, wd)
        groups.setdefault(key, []).append(param)

    return [
        {"params": params, "lr": lr, "weight_decay": wd, "name": f"{tag}_wd{wd}"}
        for (tag, lr, wd), params in groups.items()
    ]
