"""Export the selected training checkpoints as verified FP16 inference weights."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import config
import inference
from common.preprocess import parse_image_size
from common.utils import load_checkpoint


TAGS = ("v1", "v2", "v3")


def _prepare_export(source: Path, staged: Path, model_key: str, tag: str) -> None:
    checkpoint = load_checkpoint(source, map_location="cpu")
    source_cfg = checkpoint.get("config")
    if not isinstance(source_cfg, Mapping):
        raise ValueError(f"{source.name} has no checkpoint config")

    stored_tag = source_cfg.get("tag", "v1")
    if stored_tag != tag:
        raise ValueError(f"{source.name} has tag {stored_tag!r}, expected {tag!r}")

    class_names = list(config.CLASS_NAMES)
    for names in (source_cfg.get("class_names"), checkpoint.get("class_names", class_names)):
        if not isinstance(names, (list, tuple)) or list(names) != class_names:
            raise ValueError(f"{source.name} has an unexpected class order: {names!r}")

    variant = source_cfg.get("convnext_variant", config.CONVNEXT_VARIANT)
    image_size = parse_image_size(source_cfg.get("image_size", config.IMAGE_SIZE))
    if min(image_size) <= 0:
        raise ValueError(f"{source.name} has an invalid image size: {image_size!r}")

    export_cfg = {
        "tag": tag,
        "tta": True,
        "model_name": source_cfg.get("model_name", model_key),
        "convnext_variant": variant,
        "image_size": image_size,
        "class_names": class_names,
        "source_checkpoint": source.name,
    }
    loader = inference.load_model1
    if model_key == "model2":
        export_cfg["branch_b_name"] = source_cfg.get("branch_b_name", config.ESTABLISHED_BACKBONE)
        loader = inference.load_model2

    # The trainer stores the evaluated weights here, including EMA when enabled.
    source_state = checkpoint.get("model_state_dict")
    if not isinstance(source_state, Mapping) or not source_state:
        raise ValueError(f"{source.name} has no evaluated model_state_dict")
    state = {}
    for name, tensor in source_state.items():
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"{source.name} has a non-tensor state entry: {name}")
        if tensor.is_floating_point():
            tensor = tensor.to(dtype=torch.float16)
            if not torch.isfinite(tensor).all().item():
                raise ValueError(f"{source.name} tensor {name} is non-finite in FP16")
        state[name] = tensor

    del source_state, checkpoint
    torch.save({"state_dict": state, "config": export_cfg, "class_names": class_names}, staged)

    reloaded, _ = loader(staged, device="cpu", tag=tag)
    reloaded_state = reloaded.state_dict()
    if reloaded_state.keys() != state.keys():
        raise RuntimeError(f"Reloaded tensor keys differ for {source.name}")
    for name, tensor in state.items():
        expected = tensor.float() if tensor.is_floating_point() else tensor
        actual = reloaded_state[name]
        if actual.device.type != "cpu" or actual.dtype != expected.dtype or not torch.equal(actual, expected):
            raise RuntimeError(f"Reloaded tensor differs for {source.name}: {name}")


def export_weights(
    model1_tag: str = "v2", model2_tag: str = "v2", model2_stage1: bool = False
) -> tuple[Path, Path]:
    """Validate both exports before publishing each via atomic replacement."""
    selections = []
    models_dir = config.PROJECT_ROOT / "models"
    for model_key, tag in (("model1", model1_tag), ("model2", model2_tag)):
        if tag not in TAGS:
            raise ValueError(f"Unsupported {model_key} tag: {tag!r}")
        stem = model_key if tag == "v1" else f"{model_key}_{tag}"
        stage = "_stage1" if model_key == "model2" and model2_stage1 else ""
        source = config.OUTPUT_DIR / f"{stem}{stage}_best.pt"
        selections.append((source, models_dir / f"{stem}.pt", model_key, tag))

    models_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".export-", dir=models_dir) as tmp_dir:
        for source, target, model_key, tag in selections:
            _prepare_export(source, Path(tmp_dir) / target.name, model_key, tag)
        for _, target, _, _ in selections:
            os.replace(Path(tmp_dir) / target.name, target)

    return selections[0][1], selections[1][1]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model1-tag", choices=TAGS, default="v2")
    parser.add_argument("--model2-tag", choices=TAGS, default="v2")
    parser.add_argument("--model2-stage1", action="store_true", help="Use the Model 2 stage 1 best checkpoint")
    args = parser.parse_args(argv)
    for path in export_weights(args.model1_tag, args.model2_tag, args.model2_stage1):
        print(f"Exported {path}")


if __name__ == "__main__":
    main()
