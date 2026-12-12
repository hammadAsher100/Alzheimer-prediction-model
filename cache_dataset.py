"""cache_dataset.py - Pre-resize splits to uint8 .npy caches and populate demo_images/."""

from __future__ import annotations

import argparse
import csv
import shutil
from collections import defaultdict

import numpy as np

import config
from common.preprocess import image_size_tag, load_pil_grayscale_rgb, parse_image_size, resize_uint8_hwc
from common.utils import (
    assert_original_dataset_only,
    ensure_dirs,
    save_json,
    seed_everything,
    setup_logger,
)

DEMO_PREFIX = {
    "NonDemented": "non",
    "VeryMildDemented": "verymild",
    "MildDemented": "mild",
    "ModerateDemented": "moderate",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cache resized uint8 .npy images per split.")
    parser.add_argument(
        "--image-size",
        type=str,
        default=str(config.IMAGE_SIZE),
        help="Target size: e.g. '128', '160', or '208x176' (HxW).",
    )
    parser.add_argument("--smoke", action="store_true", help="Cache at most 16 images per split.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    seed_everything()
    ensure_dirs()
    logger = setup_logger("cache_dataset", config.LOG_DIR / "cache_dataset.log")

    if not config.SPLITS_CSV.exists():
        raise FileNotFoundError("Run clean_split.py first so data/splits.csv exists.")

    by_split: dict[str, list[dict]] = defaultdict(list)
    with open(config.SPLITS_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            assert_original_dataset_only(config.PROJECT_ROOT / row["filepath"])
            by_split[row["split"]].append(row)

    h, w = parse_image_size(args.image_size)
    tag = image_size_tag((h, w))
    cache_meta = {"image_size": [h, w], "tag": tag, "smoke": args.smoke, "splits": {}}

    for sp in ("train", "val", "test"):
        rows = by_split[sp]
        if args.smoke:
            rows = rows[:16]
        n = len(rows)
        arr = np.zeros((n, 3, h, w), dtype=np.uint8)
        labels = np.zeros((n,), dtype=np.int64)

        for idx, r in enumerate(rows):
            src_path = config.PROJECT_ROOT / r["filepath"]
            pil_img = load_pil_grayscale_rgb(src_path)
            hwc = resize_uint8_hwc(pil_img, image_size=(h, w))
            arr[idx] = np.transpose(hwc, (2, 0, 1))
            labels[idx] = int(r["class_idx"])

        suffix = "_smoke" if args.smoke else ""
        img_out = config.CACHE_DIR / f"{sp}_images_{tag}{suffix}.npy"
        lbl_out = config.CACHE_DIR / f"{sp}_labels_{tag}{suffix}.npy"
        np.save(img_out, arr)
        np.save(lbl_out, labels)

        mb = arr.nbytes / (1024.0 * 1024.0)
        logger.info("Cached %-5s: shape=%s dtype=%s (%.2f MB) -> %s", sp, arr.shape, arr.dtype, mb, img_out.name)
        cache_meta["splits"][sp] = {
            "count": n,
            "shape": list(arr.shape),
            "images_file": img_out.name,
            "labels_file": lbl_out.name,
            "size_mb": round(mb, 2),
        }

    if not args.smoke:
        save_json(cache_meta, config.CACHE_DIR / f"cache_meta_{tag}.json")

        test_by_cls: dict[str, list[dict]] = defaultdict(list)
        for r in by_split["test"]:
            test_by_cls[r["label"]].append(r)

        copied_demo = []
        for cls_name in config.CLASS_NAMES:
            prefix = DEMO_PREFIX[cls_name]
            samples = sorted(test_by_cls[cls_name], key=lambda x: x["filepath"])[:2]
            for k, s in enumerate(samples, start=1):
                src = config.PROJECT_ROOT / s["filepath"]
                dst = config.DEMO_DIR / f"{prefix}_{k}{src.suffix.lower()}"
                shutil.copy2(src, dst)
                copied_demo.append(dst.name)
        logger.info("Populated demo_images/ with %d test samples: %s", len(copied_demo), copied_demo)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
