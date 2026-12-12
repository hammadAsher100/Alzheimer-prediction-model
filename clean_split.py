"""clean_split.py - Group-aware stratified 70/15/15 split with zero-leakage assertions."""

from __future__ import annotations

import argparse
import csv
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

import config
from common.utils import (
    assert_original_dataset_only,
    ensure_dirs,
    save_json,
    seed_everything,
    setup_logger,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create group-aware stratified 70/15/15 splits.")
    parser.add_argument("--smoke", action="store_true", help="Run split assertions without overwriting production splits.csv.")
    parser.add_argument("--force", action="store_true", help="Allow overwriting frozen data/splits.csv.")
    return parser.parse_args()


def pick_best_fold(
    folds: list[tuple[np.ndarray, np.ndarray]],
    y: np.ndarray,
    target_frac: float,
    minority_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Select the fold closest to target_frac while preserving minority class count."""
    total = len(y)
    minority_total = max(1, int((y == minority_idx).sum()))
    best_score = float("inf")
    best_split = folds[0]

    for tr_idx, hold_idx in folds:
        hold_minority = int((y[hold_idx] == minority_idx).sum())
        if hold_minority == 0:
            continue
        frac_err = abs((len(hold_idx) / total) - target_frac)
        min_err = abs((hold_minority / minority_total) - target_frac)
        score = frac_err + 2.0 * min_err
        if score < best_score:
            best_score = score
            best_split = (tr_idx, hold_idx)
    return best_split


def main() -> int:
    args = parse_args()
    seed_everything()
    ensure_dirs()
    logger = setup_logger("clean_split", config.LOG_DIR / "clean_split.log")

    if not args.smoke and config.SPLITS_CSV.exists() and not args.force:
        raise RuntimeError(
            f"Refusing to overwrite frozen {config.SPLITS_CSV}. Pass --force explicitly to regenerate splits."
        )

    dedup_csv = config.AUDIT_DIR / "dedup_metadata.csv"
    if not dedup_csv.exists():
        raise FileNotFoundError("Run audit_leakage_imbalance.py first so dedup_metadata.csv exists.")

    with open(dedup_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for r in rows:
        assert_original_dataset_only(config.PROJECT_ROOT / r["filepath"])

    y = np.array([int(r["class_idx"]) for r in rows], dtype=np.int64)
    groups = np.array([int(r["group_id"]) for r in rows], dtype=np.int64)
    indices = np.arange(len(rows))
    minority_idx = config.CLASS_TO_IDX["ModerateDemented"]

    # Stage 1: hold out ~15% test split via 7-fold StratifiedGroupKFold (~14.3%)
    sgkf_test = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=config.SEED)
    test_folds = list(sgkf_test.split(indices, y, groups=groups))
    trainval_idx, test_idx = pick_best_fold(test_folds, y, target_frac=config.TEST_FRAC, minority_idx=minority_idx)

    # Stage 2: split remaining ~85.7% into train (~70%) and val (~15%) via 6-fold StratifiedGroupKFold
    sgkf_val = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=config.SEED)
    val_folds = list(sgkf_val.split(trainval_idx, y[trainval_idx], groups=groups[trainval_idx]))
    target_val_subfrac = config.VAL_FRAC / max(1e-6, (len(trainval_idx) / len(rows)))
    rel_train_idx, rel_val_idx = pick_best_fold(
        val_folds, y[trainval_idx], target_frac=target_val_subfrac, minority_idx=minority_idx
    )
    train_idx = trainval_idx[rel_train_idx]
    val_idx = trainval_idx[rel_val_idx]

    split_map: dict[int, str] = {}
    for i in train_idx.tolist():
        split_map[i] = "train"
    for i in val_idx.tolist():
        split_map[i] = "val"
    for i in test_idx.tolist():
        split_map[i] = "test"

    assert len(split_map) == len(rows), "Split indices do not cover all rows."

    # Mandatory leakage and completeness assertions
    split_groups: dict[str, set[int]] = {"train": set(), "val": set(), "test": set()}
    split_hashes: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    split_class_counts: dict[str, Counter[str]] = {
        "train": Counter(),
        "val": Counter(),
        "test": Counter(),
    }

    output_rows: list[dict] = []
    for idx, r in enumerate(rows):
        sp = split_map[idx]
        gid = int(r["group_id"])
        sha = r["sha256"]
        lbl = r["label"]
        split_groups[sp].add(gid)
        split_hashes[sp].add(sha)
        split_class_counts[sp][lbl] += 1
        output_rows.append(
            {
                "filepath": r["filepath"],
                "label": lbl,
                "class_idx": int(r["class_idx"]),
                "sha256": sha,
                "group_id": gid,
                "split": sp,
            }
        )

    # Assert every class is present in every split
    for sp in ("train", "val", "test"):
        for cls_name in config.CLASS_NAMES:
            cnt = split_class_counts[sp][cls_name]
            assert cnt > 0, f"Class {cls_name} is missing from split {sp}!"

    # Assert zero shared groups and zero shared hashes across splits
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    for a, b in pairs:
        shared_g = split_groups[a] & split_groups[b]
        shared_h = split_hashes[a] & split_hashes[b]
        assert not shared_g, f"Leakage detected! Shared group_ids between {a} and {b}: {shared_g}"
        assert not shared_h, f"Leakage detected! Shared sha256 between {a} and {b}: {shared_h}"

    logger.info("PASSED all split assertions: 0 shared groups, 0 shared hashes, all classes present in train/val/test.")

    out_csv = config.AUDIT_DIR / "splits_smoke.csv" if args.smoke else config.SPLITS_CSV
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filepath", "label", "class_idx", "sha256", "group_id", "split"])
        writer.writeheader()
        writer.writerows(output_rows)

    # Save human-readable split table & JSON
    split_table = []
    for sp in ("train", "val", "test"):
        tot = sum(split_class_counts[sp].values())
        row_dict = {
            "split": sp,
            "total": tot,
            "pct_of_all": round(100.0 * tot / len(rows), 2),
            "n_groups": len(split_groups[sp]),
        }
        for c in config.CLASS_NAMES:
            row_dict[c] = split_class_counts[sp][c]
        split_table.append(row_dict)
        logger.info("Split %-5s: total=%4d (%5.2f%%), groups=%4d | %s",
                    sp, tot, row_dict["pct_of_all"], len(split_groups[sp]),
                    ", ".join(f"{c}={split_class_counts[sp][c]}" for c in config.CLASS_NAMES))

    with open(config.AUDIT_DIR / "split_table.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "total", "pct_of_all", "n_groups", *config.CLASS_NAMES])
        writer.writeheader()
        writer.writerows(split_table)
    save_json({"splits": split_table, "assertions_passed": True}, config.AUDIT_DIR / "split_summary.json")

    # Plot split counts per class
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    x = np.arange(len(config.CLASS_NAMES))
    width = 0.25
    for offset, sp, color in [(-width, "train", "#4c78a8"), (0.0, "val", "#f58518"), (width, "test", "#54a24b")]:
        vals = [split_class_counts[sp][c] for c in config.CLASS_NAMES]
        bars = ax.bar(x + offset, vals, width=width, label=sp, color=color)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 15, str(v), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(config.CLASS_NAMES)
    ax.set_ylabel("Images")
    ax.set_title("Group-Aware Stratified Split Counts (train / val / test)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(config.AUDIT_DIR / "split_distribution.png")
    plt.close(fig)

    logger.info("Saved splits to %s", out_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
