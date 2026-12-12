"""Single shared preprocessing and batched tensor augmentation module."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

import config

ImageSizeType = Union[int, tuple[int, int], list[int], str]


def parse_image_size(image_size: ImageSizeType = config.IMAGE_SIZE) -> tuple[int, int]:
    """Normalize image_size into (height, width) tuple."""
    if isinstance(image_size, int):
        return (image_size, image_size)
    if isinstance(image_size, str):
        s = image_size.lower().strip()
        if "x" in s:
            h_s, w_s = s.split("x", 1)
            return (int(h_s), int(w_s))
        val = int(s)
        return (val, val)
    if isinstance(image_size, (tuple, list)) and len(image_size) == 2:
        return (int(image_size[0]), int(image_size[1]))
    raise ValueError(f"Unsupported image_size specification: {image_size!r}")


def image_size_tag(image_size: ImageSizeType = config.IMAGE_SIZE) -> str:
    """Return canonical cache/filename tag: '128' for square or '208x176' for rectangular."""
    h, w = parse_image_size(image_size)
    return str(h) if h == w else f"{h}x{w}"


def load_pil_grayscale_rgb(path: Path | str) -> Image.Image:
    """Load an image as grayscale and replicate to 3 identical RGB channels."""
    with Image.open(path) as img:
        img.load()
        gray = img.convert("L")
        return Image.merge("RGB", (gray, gray, gray))


def resize_uint8_hwc(img: Image.Image, image_size: ImageSizeType = config.IMAGE_SIZE) -> np.ndarray:
    """Convert PIL image to grayscale->3ch RGB and resize to (H, W, 3) uint8 array."""
    h, w = parse_image_size(image_size)
    gray = img.convert("L")
    img = Image.merge("RGB", (gray, gray, gray))
    if img.size != (w, h):
        img = img.resize((w, h), resample=Image.Resampling.BILINEAR)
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


def preprocess_uint8_tensor(
    x_uint8: torch.Tensor,
    image_size: ImageSizeType = config.IMAGE_SIZE,
) -> torch.Tensor:
    """Convert uint8 (..., 3, H, W) tensor to resized & ImageNet-normalized float32."""
    h, w = parse_image_size(image_size)
    x = x_uint8.to(dtype=torch.float32) / 255.0
    was_3d = x.ndim == 3
    if was_3d:
        x = x.unsqueeze(0)
    if x.shape[-2:] != (h, w):
        x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
    x = normalize_imagenet(x)
    return x.squeeze(0) if was_3d else x


def preprocess_pil(img: Image.Image, image_size: ImageSizeType = config.IMAGE_SIZE) -> torch.Tensor:
    """Shared deterministic preprocessing for eval and inference: returns (3, H, W) float32."""
    arr = resize_uint8_hwc(img, image_size=image_size)
    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    return preprocess_uint8_tensor(tensor, image_size=image_size)


def preprocess_path(path: Path | str, image_size: ImageSizeType = config.IMAGE_SIZE) -> torch.Tensor:
    """Load image from path and apply shared deterministic preprocessing."""
    img = load_pil_grayscale_rgb(path)
    return preprocess_pil(img, image_size=image_size)


def build_tta_views(x: torch.Tensor, shift_px: int = 2) -> list[torch.Tensor]:
    """Build deterministic TTA views from normalized (B, 3, H, W) tensor: orig, hflip, +-2px shifts."""
    views = [x, torch.flip(x, dims=[-1])]
    if shift_px > 0:
        b, c, h, w = x.shape
        padded = F.pad(x, (shift_px, shift_px, shift_px, shift_px), mode="replicate")
        views.append(padded[:, :, shift_px : shift_px + h, 0:w])                  # shift right (+x)
        views.append(padded[:, :, shift_px : shift_px + h, 2 * shift_px : 2 * shift_px + w])  # shift left (-x)
        views.append(padded[:, :, 0:h, shift_px : shift_px + w])                  # shift down (+y)
        views.append(padded[:, :, 2 * shift_px : 2 * shift_px + h, shift_px : shift_px + w])  # shift up (-y)
    return views


class BatchedTrainAugment(nn.Module):
    """Vectorized batched tensor augmentation on (B, 3, H, W) uint8 or [0, 1] tensors.

    Applied ONLY to the training split on the fly:
    - Horizontal flip (p=0.5); NO vertical flip
    - Random affine: rotation +-15 deg, translation +-8%, scale 0.85-1.15
    - Brightness / contrast jitter +-20% (identical across 3 replicated gray channels)
    - Light Gaussian noise (sigma up to 0.03)
    - Optional random erasing (small patch, for strong-aug probe only)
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
        random_erasing_prob: float = 0.0,
        erasing_scale: tuple[float, float] = (0.02, 0.10),
    ) -> None:
        super().__init__()
        self.max_degrees = max_degrees
        self.max_translate = max_translate
        self.scale_range = scale_range
        self.brightness_contrast = brightness_contrast
        self.noise_std_max = noise_std_max
        self.hflip_prob = hflip_prob
        self.random_erasing_prob = random_erasing_prob
        self.erasing_scale = erasing_scale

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
        angles = (torch.rand(b, device=device) * 2.0 - 1.0) * (self.max_degrees * math.pi / 180.0)
        scales = torch.empty(b, device=device).uniform_(self.scale_range[0], self.scale_range[1])
        tx = (torch.rand(b, device=device) * 2.0 - 1.0) * (2.0 * self.max_translate)
        ty = (torch.rand(b, device=device) * 2.0 - 1.0) * (2.0 * self.max_translate)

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

        # 3. Brightness & contrast jitter (shared scalar per sample)
        delta = self.brightness_contrast
        contrast = torch.empty((b, 1, 1, 1), device=device).uniform_(1.0 - delta, 1.0 + delta)
        brightness = torch.empty((b, 1, 1, 1), device=device).uniform_(1.0 - delta, 1.0 + delta)
        mean_val = x.mean(dim=(-2, -1), keepdim=True)
        x = (x - mean_val) * contrast + mean_val * brightness
        x = x.clamp(0.0, 1.0)

        # 4. Light Gaussian noise
        if self.noise_std_max > 0:
            noise_std = torch.empty((b, 1, 1, 1), device=device).uniform_(0.0, self.noise_std_max)
            noise = torch.randn((b, 1, h, w), device=device) * noise_std
            x = (x + noise).clamp(0.0, 1.0)

        # 5. Optional small random erasing (mean-fill)
        if self.random_erasing_prob > 0:
            erase_mask = torch.rand(b, device=device) < self.random_erasing_prob
            for i in torch.where(erase_mask)[0].tolist():
                area = h * w * float(torch.empty(1).uniform_(self.erasing_scale[0], self.erasing_scale[1]).item())
                aspect = float(torch.empty(1).uniform_(0.5, 2.0).item())
                eh = max(2, min(h - 1, int(round(math.sqrt(area * aspect)))))
                ew = max(2, min(w - 1, int(round(math.sqrt(area / aspect)))))
                y0 = int(torch.randint(0, h - eh + 1, (1,)).item())
                x0 = int(torch.randint(0, w - ew + 1, (1,)).item())
                x[i, :, y0 : y0 + eh, x0 : x0 + ew] = x[i].mean()

        return normalize_imagenet(x)
