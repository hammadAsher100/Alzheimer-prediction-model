"""inspect_data.py - Inspect Dataset/OriginalDataset counts, image sizes, and corrupt files."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

import config
from common.utils import assert_original_dataset_only, ensure_dirs, save_json, seed_everything, setup_logger

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect Dataset/OriginalDataset.")
    parser.add_argument("--smoke", action="store_true", help="Inspect at most 40 files per class.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    seed_everything()
    ensure_dirs()
    logger = setup_logger("inspect_data", config.LOG_DIR / "inspect_data.log")

    assert_original_dataset_only(config.DATA_DIR)
    if not config.DATA_DIR.exists():
        raise FileNotFoundError(f"Expected OriginalDataset at {config.DATA_DIR}")

    subdirs = sorted([d.name for d in config.DATA_DIR.iterdir() if d.is_dir()])
    logger.info("Dataset root: %s", config.DATA_DIR)
    logger.info("Found class directories: %s", subdirs)
    unexpected = set(subdirs) - set(config.CLASS_NAMES)
    if unexpected:
        logger.warning("Unexpected directories in OriginalDataset: %s", sorted(unexpected))

    records: list[dict] = []
    corrupt_files: list[dict] = []
    class_counts: Counter[str] = Counter()
    size_counts: Counter[tuple[int, int]] = Counter()
    mode_counts: Counter[str] = Counter()

    for cls_name in config.CLASS_NAMES:
        cls_dir = config.DATA_DIR / cls_name
        if not cls_dir.exists():
            raise FileNotFoundError(f"Missing class directory: {cls_dir}")

        files = sorted([p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS])
        if args.smoke:
            files = files[:40]

        for p in files:
            assert_original_dataset_only(p)
            rel_path = p.relative_to(config.PROJECT_ROOT).as_posix()
            try:
                with Image.open(p) as img:
                    img.verify()
                with Image.open(p) as img:
                    img.load()
                    w, h = img.size
                    mode = img.mode
                class_counts[cls_name] += 1
                size_counts[(w, h)] += 1
                mode_counts[mode] += 1
                records.append(
                    {
                        "filepath": rel_path,
                        "label": cls_name,
                        "class_idx": config.CLASS_TO_IDX[cls_name],
                        "width": w,
                        "height": h,
                        "mode": mode,
                        "bytes": p.stat().st_size,
                    }
                )
            except Exception as exc:
                corrupt_files.append({"filepath": rel_path, "label": cls_name, "error": str(exc)})

    total_valid = sum(class_counts.values())
    counts_list = [class_counts[c] for c in config.CLASS_NAMES]
    min_cnt = min(counts_list) if counts_list else 0
    max_cnt = max(counts_list) if counts_list else 0
    imbalance_ratio = round(max_cnt / min_cnt, 3) if min_cnt > 0 else float("inf")

    logger.info("Total valid images: %d | Corrupt/unreadable: %d", total_valid, len(corrupt_files))
    for cls_name in config.CLASS_NAMES:
        cnt = class_counts[cls_name]
        pct = 100.0 * cnt / total_valid if total_valid else 0.0
        logger.info("  %-18s: %5d (%5.2f%%)", cls_name, cnt, pct)
    logger.info("Imbalance ratio (max/min): %.3f", imbalance_ratio)
    logger.info("Top image sizes: %s", size_counts.most_common(10))
    logger.info("Image modes: %s", dict(mode_counts))

    # Write CSV & JSON artifacts
    table_path = config.AUDIT_DIR / "inspect_files.csv"
    with open(table_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["filepath", "label", "class_idx", "width", "height", "mode", "bytes"]
        )
        writer.writeheader()
        writer.writerows(records)

    summary = {
        "smoke": args.smoke,
        "dataset_dir": str(config.DATA_DIR),
        "total_valid": total_valid,
        "corrupt_count": len(corrupt_files),
        "corrupt_files": corrupt_files,
        "class_counts": {c: class_counts[c] for c in config.CLASS_NAMES},
        "class_shares_pct": {
            c: round(100.0 * class_counts[c] / total_valid, 3) if total_valid else 0.0
            for c in config.CLASS_NAMES
        },
        "imbalance_ratio": imbalance_ratio,
        "image_sizes": {f"{w}x{h}": n for (w, h), n in size_counts.most_common()},
        "image_modes": dict(mode_counts),
    }
    save_json(summary, config.AUDIT_DIR / "inspect_summary.json")

    # Plot class distribution
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    bars = ax.bar(config.CLASS_NAMES, counts_list, color=["#4c78a8", "#72b7b2", "#f58518", "#e45756"])
    ax.set_title("OriginalDataset Class Distribution")
    ax.set_ylabel("Image Count")
    ax.grid(axis="y", alpha=0.25)
    for bar, cnt in zip(bars, counts_list):
        pct = 100.0 * cnt / total_valid if total_valid else 0.0
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(counts_list) * 0.015,
            f"{cnt}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylim(0, max(counts_list) * 1.18 if counts_list else 1)
    fig.tight_layout()
    fig.savefig(config.AUDIT_DIR / "class_distribution.png")
    plt.close(fig)

    logger.info("Saved inspection artifacts to %s", config.AUDIT_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
