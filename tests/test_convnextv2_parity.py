"""Mandatory numerical parity test: our ConvNeXtV2 vs timm donor weights."""

from __future__ import annotations

import argparse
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
from common.preprocess import parse_image_size


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify ConvNeXtV2 parity against timm.")
    parser.add_argument("--variant", choices=["atto", "femto", "pico", "nano"], default=config.CONVNEXT_VARIANT)
    parser.add_argument("--sizes", nargs="+", default=["224", "128"], help="Sizes like 224 128 160 208x176.")
    parser.add_argument("--atol", type=float, default=1e-4)
    return parser.parse_args()


def run_parity_check(variant: str = "femto", sizes: list[str] | tuple[str, ...] = ("224", "128"), atol: float = 1e-4) -> None:
    torch.manual_seed(config.SEED)
    tag = f"convnextv2_{variant}.fcmae_ft_in1k"

    available = timm.list_pretrained("convnextv2*")
    assert tag in available, f"Tag {tag} not found in timm.list_pretrained('convnextv2*')"
    print(f"Verified timm tag: {tag}")

    donor = timm.create_model(tag, pretrained=True)
    donor.eval()

    ours = ConvNeXtV2(variant=variant, num_classes=1000, drop_path_rate=0.0)
    ours.eval()

    mapped = map_timm_state_dict(
        donor.state_dict(),
        ours.state_dict(),
        include_head_fc=True,
        verbose=False,
    )
    print(f"Donor keys: {len(donor.state_dict())} | Target keys: {len(ours.state_dict())}")
    ours.load_state_dict(mapped, strict=True)
    print("load_state_dict(strict=True) succeeded cleanly.")

    for size_s in sizes:
        h, w = parse_image_size(size_s)
        torch.manual_seed(config.SEED + h + w)
        x = torch.randn(2, 3, h, w, dtype=torch.float32)
        with torch.no_grad():
            timm_feats = donor.forward_head(donor.forward_features(x), pre_logits=True)
            our_feats = ours.forward_pre_logits(x)

            timm_logits = donor(x)
            our_logits = ours(x)

        feat_diff = float((timm_feats - our_feats).abs().max().item())
        logit_diff = float((timm_logits - our_logits).abs().max().item())
        print(
            f"[size={h}x{w}] max_abs_diff pre-head features = {feat_diff:.3e} | "
            f"logits = {logit_diff:.3e} (limit {atol:.1e})"
        )
        assert feat_diff <= atol, f"Pre-head feature parity failed at {h}x{w}: {feat_diff} > {atol}"
        assert logit_diff <= atol, f"Logit parity failed at {h}x{w}: {logit_diff} > {atol}"

    ours.reset_classifier(config.NUM_CLASSES)
    ours.eval()
    h0, w0 = parse_image_size(sizes[-1])
    with torch.no_grad():
        logits_4 = ours(torch.randn(2, 3, h0, w0))
    assert logits_4.shape == (2, config.NUM_CLASSES), f"Unexpected 4-class output shape: {logits_4.shape}"
    print(f"4-class head swap verified: output shape = {tuple(logits_4.shape)}")


if __name__ == "__main__":
    args = parse_args()
    run_parity_check(variant=args.variant, sizes=args.sizes, atol=args.atol)
