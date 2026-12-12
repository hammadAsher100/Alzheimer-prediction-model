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
from common.preprocess import load_pil_grayscale_rgb, preprocess_pil, resize_uint8_hwc
from common.utils import load_checkpoint


def resolve_checkpoint_path(explicit_path: Path | str | None, model_key: str) -> Path:
    """Prefer exported float16 weights in models/, falling back to outputs/*_best.pt."""
    if explicit_path is not None:
        p = Path(explicit_path)
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        return p

    exported = config.PROJECT_ROOT / "models" / f"{model_key}.pt"
    if exported.exists():
        return exported

    fallback = config.MODEL1_BEST_CKPT if model_key == "model1" else config.MODEL2_BEST_CKPT
    if fallback.exists():
        return fallback

    raise FileNotFoundError(
        f"No checkpoint found for '{model_key}'. Checked {exported} and {fallback}."
    )


def _cast_state_dict_fp32(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        k: (v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
        for k, v in state_dict.items()
    }


def load_model1(
    ckpt_path: Path | str | None = None,
    device: str | torch.device | None = None,
) -> tuple[ConvNeXtV2, dict[str, Any]]:
    """Load Model 1 (ConvNeXt V2-Femto) into eval mode in float32."""
    dev = torch.device(device or config.DEVICE)
    path = resolve_checkpoint_path(ckpt_path, "model1")
    ckpt = load_checkpoint(path, map_location="cpu")
    cfg = ckpt.get("config", {})
    variant = cfg.get("convnext_variant", config.CONVNEXT_VARIANT)
    class_names = list(cfg.get("class_names", config.CLASS_NAMES))

    model = build_convnextv2(
        variant=variant,
        num_classes=len(class_names),
        drop_path_rate=0.0,
        pretrained=False,
    )
    model.load_state_dict(_cast_state_dict_fp32(ckpt["model_state_dict"]), strict=True)
    model.eval().to(dev)
    meta = {
        "checkpoint": str(path),
        "image_size": int(cfg.get("image_size", config.IMAGE_SIZE)),
        "class_names": class_names,
        "params": sum(p.numel() for p in model.parameters()),
    }
    return model, meta


def load_model2(
    ckpt_path: Path | str | None = None,
    device: str | torch.device | None = None,
) -> tuple[HybridConvNeXtResNet, dict[str, Any]]:
    """Load Model 2 (Hybrid ConvNeXt V2-Femto + ResNet-18) into eval mode in float32."""
    dev = torch.device(device or config.DEVICE)
    path = resolve_checkpoint_path(ckpt_path, "model2")
    ckpt = load_checkpoint(path, map_location="cpu")
    cfg = ckpt.get("config", {})
    variant = cfg.get("convnext_variant", config.CONVNEXT_VARIANT)
    class_names = list(cfg.get("class_names", config.CLASS_NAMES))
    state = _cast_state_dict_fp32(ckpt["model_state_dict"])
    has_aux = any(k.startswith("aux_head_a.") for k in state)

    model = build_hybrid(
        num_classes=len(class_names),
        convnext_variant=variant,
        drop_path_rate=0.0,
        dropout=0.0,
        use_aux_heads=has_aux,
        pretrained_branches=False,
    )
    model.load_state_dict(state, strict=True)
    model.eval().to(dev)
    meta = {
        "checkpoint": str(path),
        "image_size": int(cfg.get("image_size", config.IMAGE_SIZE)),
        "class_names": class_names,
        "params": sum(p.numel() for p in model.parameters()),
    }
    return model, meta


def load_models(
    model1_ckpt: Path | str | None = None,
    model2_ckpt: Path | str | None = None,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Load both Model 1 and Model 2 with metadata."""
    m1, meta1 = load_model1(model1_ckpt, device=device)
    m2, meta2 = load_model2(model2_ckpt, device=device)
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
    image_size: int = config.IMAGE_SIZE,
    class_names: list[str] | tuple[str, ...] = config.CLASS_NAMES,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Run single-image inference returning probabilities, confidence, entropy, margin, and ms."""
    dev = torch.device(device or next(model.parameters()).device)
    pil_img = _to_pil_rgb(image_input)
    x = preprocess_pil(pil_img, image_size=image_size).unsqueeze(0).to(dev)

    model.eval()
    t0 = time.perf_counter()
    branch_contributions = None
    if isinstance(model, HybridConvNeXtResNet) and model.use_aux_heads:
        logits, aux_a, aux_b = model.forward_with_aux(x)
        if aux_a is not None and aux_b is not None:
            pa = torch.softmax(aux_a, dim=1)[0].cpu().tolist()
            pb = torch.softmax(aux_b, dim=1)[0].cpu().tolist()
            branch_contributions = {
                "convnextv2": {cls: round(float(p), 6) for cls, p in zip(class_names, pa)},
                "resnet18": {cls: round(float(p), 6) for cls, p in zip(class_names, pb)},
            }
    else:
        logits = model(x)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    probs_t = torch.softmax(logits, dim=1)[0].cpu().numpy()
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
        "probabilities": {cls: round(float(p), 6) for cls, p in zip(class_names, probs_t.tolist())},
        "branch_contributions": branch_contributions,
    }


def predict(
    image_input: Path | str | Image.Image,
    bundle: dict[str, Any] | None = None,
    device: str | torch.device | None = None,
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
    )
    res2 = predict_single(
        bundle["model2"],
        image_input,
        image_size=bundle["model2_meta"]["image_size"],
        class_names=bundle["model2_meta"]["class_names"],
        device=bundle["device"],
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
    image_size: int = config.IMAGE_SIZE,
    class_names: list[str] | tuple[str, ...] = config.CLASS_NAMES,
    device: str | torch.device | None = None,
    alpha: float = 0.45,
) -> dict[str, Any]:
    """Compute Grad-CAM heatmap and RGB overlay for Model 1 (ConvNeXtV2) or Model 2 (Hybrid)."""
    dev = torch.device(device or next(model.parameters()).device)
    pil_img = _to_pil_rgb(image_input)
    gray_hwc = resize_uint8_hwc(pil_img, image_size=image_size)
    gray_01 = gray_hwc[:, :, 0].astype(np.float32) / 255.0
    x = preprocess_pil(pil_img, image_size=image_size).unsqueeze(0).to(dev)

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
    cam = F.interpolate(cam, size=(image_size, image_size), mode="bilinear", align_corners=False)
    cam_np = cam.squeeze().cpu().numpy().astype(np.float32)
    mx = float(cam_np.max())
    if mx > 1e-8:
        cam_np = cam_np / mx

    # Amber/inferno-inspired colormap for lightbox overlay without matplotlib statefulness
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
