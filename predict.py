"""predict.py - Instructor CLI demo running Model 1 and Model 2 on a single MRI image."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import config
from inference import load_models, predict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict Alzheimer stage using Model 1 and Model 2.")
    parser.add_argument("--image", type=Path, required=True, help="Path to input MRI slice image.")
    parser.add_argument("--tag", choices=["v1", "v2", "v3"], default=config.INFERENCE_TAG)
    parser.add_argument("--model1-ckpt", type=Path, default=None, help="Optional explicit Model 1 checkpoint.")
    parser.add_argument("--model2-ckpt", type=Path, default=None, help="Optional explicit Model 2 checkpoint.")
    parser.add_argument("--tta", action=argparse.BooleanOptionalAction, default=config.INFERENCE_TTA)
    parser.add_argument("--device", type=str, default=config.DEVICE, help="cpu or cuda")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON output.")
    return parser.parse_args()


def format_result(name: str, res: dict) -> str:
    probs_str = ", ".join(f"{k}={v:.4f}" for k, v in res["probabilities"].items())
    return (
        f"[{name}] Pred: {res['predicted_class']} (conf={res['confidence']:.4f}, "
        f"margin={res['top2_margin']:.4f}, latency={res['latency_ms']:.2f} ms)\n"
        f"         Probs: {probs_str}"
    )


def main() -> int:
    args = parse_args()
    if not args.image.exists():
        raise FileNotFoundError(f"Input image does not exist: {args.image}")

    bundle = load_models(
        model1_ckpt=args.model1_ckpt,
        model2_ckpt=args.model2_ckpt,
        device=args.device,
        tag=args.tag,
    )
    out = predict(args.image, bundle=bundle, tta=args.tta)

    if args.json:
        print(json.dumps(out, indent=2))
    else:
        print(f"Image: {args.image} | Tag: {args.tag} | TTA: {args.tta} | Device: {bundle['device']}")
        print(format_result("Model 1 (ConvNeXt V2)", out["model1"]))
        print(format_result("Model 2 (Hybrid)     ", out["model2"]))
        print(f"Agreement: {'YES' if out['agreement'] else 'NO'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
