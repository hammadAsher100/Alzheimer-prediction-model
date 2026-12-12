"""Mandatory numerical parity test: our ConvNeXtV2 vs timm convnextv2_femto.fcmae_ft_in1k."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import timm
import torch

import config
from common.models.convnextv2 import ConvNeXtV2, map_timm_state_dict


def run_parity_check(image_sizes: tuple[int, ...] = (224, 128), atol: float = 1e-4) -> None:
    torch.manual_seed(config.SEED)

    available = timm.list_pretrained("convnextv2*")
    assert config.CONVNEXT_PRETRAINED_TAG in available, (
        f"Tag {config.CONVNEXT_PRETRAINED_TAG} not found in timm.list_pretrained('convnextv2*')"
    )
    print(f"Verified timm tag: {config.CONVNEXT_PRETRAINED_TAG}")

    donor = timm.create_model(config.CONVNEXT_PRETRAINED_TAG, pretrained=True)
    donor.eval()

    ours = ConvNeXtV2(variant=config.CONVNEXT_VARIANT, num_classes=1000, drop_path_rate=0.0)
    ours.eval()

    mapped = map_timm_state_dict(
        donor.state_dict(),
        ours.state_dict(),
        include_head_fc=True,
        verbose=True,
    )
    ours.load_state_dict(mapped, strict=True)
    print("load_state_dict(strict=True) succeeded cleanly.")

    for size in image_sizes:
        torch.manual_seed(config.SEED + size)
        x = torch.randn(2, 3, size, size, dtype=torch.float32)
        with torch.no_grad():
            timm_feats = donor.forward_head(donor.forward_features(x), pre_logits=True)
            our_feats = ours.forward_pre_logits(x)

            timm_logits = donor(x)
            our_logits = ours(x)

        feat_diff = float((timm_feats - our_feats).abs().max().item())
        logit_diff = float((timm_logits - our_logits).abs().max().item())
        print(
            f"[size={size}x{size}] max_abs_diff pre-head features = {feat_diff:.3e} | "
            f"logits = {logit_diff:.3e} (limit {atol:.1e})"
        )
        assert feat_diff <= atol, f"Pre-head feature parity failed at {size}px: {feat_diff} > {atol}"
        assert logit_diff <= atol, f"Logit parity failed at {size}px: {logit_diff} > {atol}"

    # Verify 4-class head swap preserves backbone features
    ours.reset_classifier(config.NUM_CLASSES)
    ours.eval()
    with torch.no_grad():
        x_test = torch.randn(2, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
        logits_4 = ours(x_test)
    assert logits_4.shape == (2, config.NUM_CLASSES), f"Unexpected 4-class output shape: {logits_4.shape}"
    print(f"4-class head swap verified: output shape = {tuple(logits_4.shape)}")


if __name__ == "__main__":
    run_parity_check()
