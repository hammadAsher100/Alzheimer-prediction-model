"""Single shared preprocessing and batched tensor augmentation module."""

from __future__ import annotations

from pathlib import Path
import math

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

import config


def load_pil_grayscale_rgb(path: Path | str) -> Image.Image:
    """Load an image as grayscale and replicate to 3 identical RGB channels."""
    with Image.open(path) as img:
        img.load()
        gray = img.convert("L")
        return Image.merge("RGB", (gray, gray, gray))


def resize_uint8_hwc(img: Image.Image, image_size: int = config.IMAGE_SIZE) -> np.ndarray:
    """Convert PIL image to grayscale->3ch RGB and resize to (H, W, 3) uint8 array."""
    if img.mode != "RGB":
        gray = img.convert("L")
        img = Image.merge("RGB", (gray, gray, gray))
    else:
        # Ensure channel equality in case an already-RGB image has slight color tint
        gray = img.convert("L")
        img = Image.merge("RGB", (gray, gray, gray))

    if img.size != (image_size, image_size):
        img = img.resize((image_size, image_size), resample=Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.uint8).copy()


def normalize_imagenet(x: torch.Tensor) -> torch.Tensor:
    """Normalize a [0, 1] float tensor of shape (..., 3, H, W) with ImageNet stats."""
    mean = torch.tensor(config.IMAGENET_MEAN, dtype=x.dtype, device=x.device).view(
        *([1] * (x.ndim - 3)), 3, 1, 1
    )
    std = torch.tensor(config.IMAGENET_STD, dtype=x.dtype, device=x.device).view(
        *([1] * (x.ndim - 3)), 3, 1, 1
    )
    return (x - mean) / std


def preprocess_uint8_tensor(x_uint8: torch.Tensor, image_size: int = config.IMAGE_SIZE) -> torch.Tensor:
    """Convert uint8 (..., 3, H, W) tensor to resized & ImageNet-normalized float32."""
    x = x_uint8.to(dtype=torch.float32) / 255.0
    was_3d = x.ndim == 3
    if was_3d:
        x = x.unsqueeze(0)
    if x.shape[-2:] != (image_size, image_size):
        x = F.interpolate(x, size=(image_size, image_size), mode="bilinear", align_corners=False)
    x = normalize_imagenet(x)
    return x.squeeze(0) if was_3d else x


def preprocess_pil(img: Image.Image, image_size: int = config.IMAGE_SIZE) -> torch.Tensor:
    """Shared deterministic preprocessing for eval and inference: returns (3, H, W) float32."""
    arr = resize_uint8_hwc(img, image_size=image_size)
    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    return preprocess_uint8_tensor(tensor, image_size=image_size)


def preprocess_path(path: Path | str, image_size: int = config.IMAGE_SIZE) -> torch.Tensor:
    """Load image from path and apply shared deterministic preprocessing."""
    img = load_pil_grayscale_rgb(path)
    return preprocess_pil(img, image_size=image_size)


class BatchedTrainAugment(nn.Module):
    """Vectorized batched tensor augmentation on (B, 3, H, W) uint8 or [0, 1] tensors.

    Applied ONLY to the training split on the fly:
    - Horizontal flip (p=0.5); NO vertical flip, NO CutMix
    - Random affine: rotation +-15 deg, translation +-8%, scale 0.85-1.15
    - Brightness / contrast jitter +-20% (identical across 3 replicated gray channels)
    - Light Gaussian noise (sigma up to 0.03)
    Outputs ImageNet-normalized float32 tensors.
    """

    def __init__(
        self,
        max_degrees: float = 15.0,
        max_translate: float = 0.08,
        scale_range: tuple[float, float] = (0.85, 1.15),
        brightness_contrast: float = 0.20,
        noise_std_max: float = 0.03,
        hflip_prob: float = 0.5,
        minority_boost: float = 1.0,
    ) -> None:
        super().__init__()
        self.max_degrees = max_degrees
        self.max_translate = max_translate
        self.scale_range = scale_range
        self.brightness_contrast = brightness_contrast
        self.noise_std_max = noise_std_max
        self.hflip_prob = hflip_prob
        self.minority_boost = minority_boost

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.uint8:
            x = x.to(dtype=torch.float32) / 255.0
        else:
            x = x.to(dtype=torch.float32)

        b, c, h, w = x.shape
        device = x.device

        # 1. Horizontal flip (per-sample)
        flip_mask = torch.rand(b, device=device) < self.hflip_prob
        if flip_mask.any():
            x = x.clone()
            x[flip_mask] = torch.flip(x[flip_mask], dims=[-1])

        # 2. Vectorized affine transform (rotation + scale + translation)
        deg = self.max_degrees * self.minority_boost
        trans = self.max_translate * self.minority_boost
        angles = (torch.rand(b, device=device) * 2.0 - 1.0) * (deg * math.pi / 180.0)
        scales = torch.empty(b, device=device).uniform_(self.scale_range[0], self.scale_range[1])
        tx = (torch.rand(b, device=device) * 2.0 - 1.0) * (2.0 * trans)
        ty = (torch.rand(b, device=device) * 2.0 - 1.0) * (2.0 * trans)

        cos_a = torch.cos(angles) / scales
        sin_a = torch.sin(angles) / scales

        theta = torch.zeros((b, 2, 3), dtype=x.dtype, device=device)
        theta[:, 0, 0] = cos_a
        theta[:, 0, 1] = -sin_a
        theta[:, 0, 2] = tx
        theta[:, 1, 0] = sin_a
        theta[:, 1, 1] = cos_a
        theta[:, 1, 2] = ty

        grid = F.affine_grid(theta, size=(b, c, h, w), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)

        # 3. Brightness & contrast jitter (shared scalar per sample to keep gray channels identical)
        delta = self.brightness_contrast
        contrast = torch.empty((b, 1, 1, 1), device=device).uniform_(1.0 - delta, 1.0 + delta)
        brightness = torch.empty((b, 1, 1, 1), device=device).uniform_(1.0 - delta, 1.0 + delta)
        mean_val = x.mean(dim=(-2, -1), keepdim=True)
        x = (x - mean_val) * contrast + mean_val * brightness
        x = x.clamp(0.0, 1.0)

        # 4. Light Gaussian noise (same noise map across 3 gray channels)
        if self.noise_std_max > 0:
            noise_std = torch.empty((b, 1, 1, 1), device=device).uniform_(0.0, self.noise_std_max)
            noise = torch.randn((b, 1, h, w), device=device) * noise_std
            x = (x + noise).clamp(0.0, 1.0)

        return normalize_imagenet(x)
