"""Shared inference and Grad-CAM module used by predict.py and the Streamlit UI."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

import config
from common.models.convnextv2 import ConvNeXtV2, build_convnextv2
from common.models.hybrid import HybridConvNeXtResNet, build_hybrid
from common.preprocess import (
    ImageSizeType,
    build_tta_views,
    load_pil_grayscale_rgb,
    parse_image_size,
    preprocess_pil,
    resize_uint8_hwc,
)


def resolve_checkpoint_path(
    explicit_path: Path | str | None,
    model_key: str,
    tag: str = config.INFERENCE_TAG,
) -> Path:
    """Resolve checkpoint: explicit path -> exported models/ -> outputs/*_best.pt."""
    if explicit_path is not None:
        p = Path(explicit_path)
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        return p

    suffix = f"_{tag}" if tag and tag != "v1" else ""
    exported = config.PROJECT_ROOT / "models" / f"{model_key}{suffix}.pt"
    if exported.exists():
        return exported

    if tag and tag != "v1":
        fallback = config.OUTPUT_DIR / f"{model_key}_{tag}_best.pt"
    else:
        fallback = config.MODEL1_BEST_CKPT if model_key == "model1" else config.MODEL2_BEST_CKPT
    if fallback.exists():
        return fallback

    raise FileNotFoundError(
        f"No checkpoint found for '{model_key}' (tag='{tag}'). Checked {exported} and {fallback}."
    )


def _cast_state_dict_fp32(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        k: (v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
        for k, v in state_dict.items()
    }


def _read_weights(path: Path) -> tuple[dict, dict[str, torch.Tensor]]:
    """Accept slim inference exports and the evaluated weights of training checkpoints."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ckpt.get("config", {})
    names = list(cfg.get("class_names", config.CLASS_NAMES))
    if names != config.CLASS_NAMES or list(ckpt.get("class_names", names)) != names:
        raise ValueError(f"Unexpected class order in {path.name}")
    state = ckpt["state_dict"] if "state_dict" in ckpt else ckpt["model_state_dict"]
    return cfg, _cast_state_dict_fp32(state)


def load_model1(
    ckpt_path: Path | str | None = None,
    device: str | torch.device | None = None,
    tag: str = config.INFERENCE_TAG,
) -> tuple[ConvNeXtV2, dict[str, Any]]:
    """Load Model 1 (ConvNeXt V2) into eval mode in float32."""
    dev = torch.device(device or config.DEVICE)
    path = resolve_checkpoint_path(ckpt_path, "model1", tag=tag)
    cfg, state = _read_weights(path)
    variant = cfg.get("convnext_variant", config.CONVNEXT_VARIANT)
    class_names = list(cfg.get("class_names", config.CLASS_NAMES))
    img_sz = parse_image_size(cfg.get("image_size", config.IMAGE_SIZE))

    model = build_convnextv2(
        variant=variant,
        num_classes=len(class_names),
        drop_path_rate=0.0,
        pretrained=False,
    )
    model.load_state_dict(state, strict=True)
    model.eval().to(dev)
    meta = {
        "checkpoint": str(path),
        "tag": cfg.get("tag", tag),
        "source_checkpoint": cfg.get("source_checkpoint", path.name),
        "variant": variant,
        "image_size": img_sz,
        "class_names": class_names,
        "params": sum(p.numel() for p in model.parameters()),
        "model_size_mb": round(path.stat().st_size / (1024.0 * 1024.0), 2),
    }
    return model, meta


def load_model2(
    ckpt_path: Path | str | None = None,
    device: str | torch.device | None = None,
    tag: str = config.INFERENCE_TAG,
) -> tuple[HybridConvNeXtResNet, dict[str, Any]]:
    """Load Model 2 (Hybrid) into eval mode in float32."""
    dev = torch.device(device or config.DEVICE)
    path = resolve_checkpoint_path(ckpt_path, "model2", tag=tag)
    cfg, state = _read_weights(path)
    variant = cfg.get("convnext_variant", config.CONVNEXT_VARIANT)
    branch_b_name = cfg.get("branch_b_name", config.ESTABLISHED_BACKBONE)
    class_names = list(cfg.get("class_names", config.CLASS_NAMES))
    img_sz = parse_image_size(cfg.get("image_size", config.IMAGE_SIZE))
    has_aux = any(k.startswith("aux_head_a.") for k in state)

    model = build_hybrid(
        num_classes=len(class_names),
        convnext_variant=variant,
        branch_b_name=branch_b_name,
        drop_path_rate=0.0,
        dropout=0.0,
        use_aux_heads=has_aux,
        pretrained_branches=False,
    )
    model.load_state_dict(state, strict=True)
    model.eval().to(dev)
    meta = {
        "checkpoint": str(path),
        "tag": cfg.get("tag", tag),
        "source_checkpoint": cfg.get("source_checkpoint", path.name),
        "variant": variant,
        "branch_b_name": branch_b_name,
        "image_size": img_sz,
        "class_names": class_names,
        "params": sum(p.numel() for p in model.parameters()),
        "model_size_mb": round(path.stat().st_size / (1024.0 * 1024.0), 2),
    }
    return model, meta


def load_models(
    model1_ckpt: Path | str | None = None,
    model2_ckpt: Path | str | None = None,
    device: str | torch.device | None = None,
    tag: str = config.INFERENCE_TAG,
) -> dict[str, Any]:
    """Load both Model 1 and Model 2 with metadata."""
    m1, meta1 = load_model1(model1_ckpt, device=device, tag=tag)
    m2, meta2 = load_model2(model2_ckpt, device=device, tag=tag)
    return {
        "model1": m1,
        "model1_meta": meta1,
        "model2": m2,
        "model2_meta": meta2,
        "device": str(device or config.DEVICE),
    }


def _to_pil_rgb(image_input: Path | str | Image.Image) -> Image.Image:
    if isinstance(image_input, Image.Image):
        gray = image_input.convert("L")
        return Image.merge("RGB", (gray, gray, gray))
    return load_pil_grayscale_rgb(image_input)


@torch.no_grad()
def predict_single(
    model: nn.Module,
    image_input: Path | str | Image.Image,
    image_size: ImageSizeType = config.IMAGE_SIZE,
    class_names: list[str] | tuple[str, ...] = config.CLASS_NAMES,
    device: str | torch.device | None = None,
    tta: bool = config.INFERENCE_TTA,
) -> dict[str, Any]:
    """Run single-image inference (with optional TTA) returning probabilities, confidence, entropy, margin, and ms."""
    dev = torch.device(device or next(model.parameters()).device)
    img_hw = parse_image_size(image_size)
    pil_img = _to_pil_rgb(image_input)
    x = preprocess_pil(pil_img, image_size=img_hw).unsqueeze(0).to(dev)

    model.eval()
    t0 = time.perf_counter()
    branch_contributions = None

    views = build_tta_views(x, shift_px=2) if tta else [x]
    probs_sum = None
    aux_a_sum = None
    aux_b_sum = None

    for v in views:
        if isinstance(model, HybridConvNeXtResNet) and model.use_aux_heads:
            logits, aux_a, aux_b = model.forward_with_aux(v)
            if aux_a is not None and aux_b is not None:
                pa = torch.softmax(aux_a, dim=1)
                pb = torch.softmax(aux_b, dim=1)
                aux_a_sum = pa if aux_a_sum is None else (aux_a_sum + pa)
                aux_b_sum = pb if aux_b_sum is None else (aux_b_sum + pb)
        else:
            logits = model(v)
        p = torch.softmax(logits, dim=1)
        probs_sum = p if probs_sum is None else (probs_sum + p)

    probs_t = (probs_sum / float(len(views)))[0].cpu().numpy()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    if aux_a_sum is not None and aux_b_sum is not None:
        pa_avg = (aux_a_sum / float(len(views)))[0].cpu().tolist()
        pb_avg = (aux_b_sum / float(len(views)))[0].cpu().tolist()
        branch_contributions = {
            "convnextv2": {cls: round(float(p), 6) for cls, p in zip(class_names, pa_avg)},
            "established_branch": {cls: round(float(p), 6) for cls, p in zip(class_names, pb_avg)},
        }

    sorted_p = np.sort(probs_t)[::-1]
    pred_idx = int(np.argmax(probs_t))
    top2_margin = float(sorted_p[0] - sorted_p[1]) if len(sorted_p) > 1 else float(sorted_p[0])
    entropy = float(-np.sum(probs_t * np.log(np.clip(probs_t, 1e-12, 1.0))))
    norm_entropy = float(entropy / math.log(max(2, len(class_names))))

    return {
        "predicted_idx": pred_idx,
        "predicted_class": class_names[pred_idx],
        "confidence": round(float(probs_t[pred_idx]), 6),
        "top2_margin": round(top2_margin, 6),
        "normalized_entropy": round(norm_entropy, 6),
        "latency_ms": round(latency_ms, 2),
        "tta": tta,
        "probabilities": {cls: round(float(p), 6) for cls, p in zip(class_names, probs_t.tolist())},
        "branch_contributions": branch_contributions,
    }


def predict(
    image_input: Path | str | Image.Image,
    bundle: dict[str, Any] | None = None,
    device: str | torch.device | None = None,
    tta: bool = config.INFERENCE_TTA,
) -> dict[str, Any]:
    """Run both Model 1 and Model 2 on one image."""
    if bundle is None:
        bundle = load_models(device=device)
    res1 = predict_single(
        bundle["model1"],
        image_input,
        image_size=bundle["model1_meta"]["image_size"],
        class_names=bundle["model1_meta"]["class_names"],
        device=bundle["device"],
        tta=tta,
    )
    res2 = predict_single(
        bundle["model2"],
        image_input,
        image_size=bundle["model2_meta"]["image_size"],
        class_names=bundle["model2_meta"]["class_names"],
        device=bundle["device"],
        tta=tta,
    )
    return {
        "model1": res1,
        "model2": res2,
        "agreement": res1["predicted_class"] == res2["predicted_class"],
    }


def gradcam(
    model: nn.Module,
    image_input: Path | str | Image.Image,
    target_class: int | None = None,
    image_size: ImageSizeType = config.IMAGE_SIZE,
    class_names: list[str] | tuple[str, ...] = config.CLASS_NAMES,
    device: str | torch.device | None = None,
    alpha: float = 0.45,
) -> dict[str, Any]:
    """Compute Grad-CAM heatmap and RGB overlay for Model 1 (ConvNeXtV2) or Model 2 (Hybrid)."""
    dev = torch.device(device or next(model.parameters()).device)
    h, w = parse_image_size(image_size)
    pil_img = _to_pil_rgb(image_input)
    gray_hwc = resize_uint8_hwc(pil_img, image_size=(h, w))
    gray_01 = gray_hwc[:, :, 0].astype(np.float32) / 255.0
    x = preprocess_pil(pil_img, image_size=(h, w)).unsqueeze(0).to(dev)

    if isinstance(model, ConvNeXtV2):
        target_layer = model.stages[-1]
    elif isinstance(model, HybridConvNeXtResNet):
        target_layer = model.se_gate
    else:
        raise TypeError(f"Unsupported model type for gradcam: {type(model)}")

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def fwd_hook(_mod, _inp, out):
        activations.append(out)

    def bwd_hook(_mod, _grad_in, grad_out):
        gradients.append(grad_out[0])

    h_f = target_layer.register_forward_hook(fwd_hook)
    h_b = target_layer.register_full_backward_hook(bwd_hook)

    model.eval()
    model.zero_grad(set_to_none=True)
    x_in = x.clone().detach().requires_grad_(True)
    logits = model(x_in)
    probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
    cls_idx = int(np.argmax(probs)) if target_class is None else int(target_class)

    logits[0, cls_idx].backward()
    h_f.remove()
    h_b.remove()

    act = activations[0].detach()
    grad = gradients[0].detach()
    weights = grad.mean(dim=(-2, -1), keepdim=True)
    cam = F.relu((weights * act).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=(h, w), mode="bilinear", align_corners=False)
    cam_np = cam.squeeze().cpu().numpy().astype(np.float32)
    mx = float(cam_np.max())
    if mx > 1e-8:
        cam_np = cam_np / mx

    import matplotlib.cm as cm
    cmap_rgba = cm.get_cmap("inferno")(cam_np)
    heat_rgb = cmap_rgba[:, :, :3].astype(np.float32)
    base_rgb = np.stack([gray_01, gray_01, gray_01], axis=-1)
    blended = np.clip((1.0 - alpha) * base_rgb + alpha * heat_rgb, 0.0, 1.0)
    overlay_u8 = (blended * 255.0).round().astype(np.uint8)

    return {
        "heatmap": cam_np,
        "gray_image": gray_01,
        "overlay_rgb": overlay_u8,
        "target_idx": cls_idx,
        "target_class": class_names[cls_idx],
        "probabilities": {cls: round(float(p), 6) for cls, p in zip(class_names, probs.tolist())},
    }
