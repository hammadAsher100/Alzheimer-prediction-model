"""step0_checks.py - Error analysis, leakage-stratified evaluation, and val-only TTA check on v1 models."""

from __future__ import annotations

import argparse
import csv
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import config
from common.dataset import CachedMRIDataset, make_dataloader
from common.metrics import compute_classification_metrics
from common.utils import ensure_dirs, save_json, seed_everything, setup_logger
from evaluate import predict_loader
from inference import load_model1, load_model2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Step 0 cheap checks on v1 models.")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def load_predictions_csv(path: Path) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    with open(path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    y_true = np.array([config.CLASS_TO_IDX[r["true_label"]] for r in rows], dtype=np.int64)
    y_pred = np.array([config.CLASS_TO_IDX[r["pred_label"]] for r in rows], dtype=np.int64)
    paths = [r["path"] for r in rows]
    gids = np.array([int(r["group_id"]) for r in rows], dtype=np.int64)
    return y_true, y_pred, paths, gids


def main() -> int:
    t_start = time.perf_counter()
    args = parse_args()
    seed_everything(config.SEED)
    ensure_dirs()
    metrics_dir = config.OUTPUT_DIR / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("step0_checks", config.LOG_DIR / "step0_checks.log")

    # Group sizes from splits.csv (count across whole dataset per group_id)
    with open(config.SPLITS_CSV, "r", encoding="utf-8") as f:
        split_rows = list(csv.DictReader(f))
    group_size_map = Counter(int(r["group_id"]) for r in split_rows)

    # --- 0a. Error analysis vs brain-area fraction & group size ---
    err_rows: list[dict] = []
    for sp in ("val", "test"):
        ds = CachedMRIDataset(sp, image_size=128, smoke=False)
        brain_area = (ds.images[:, 0, :, :] > int(0.05 * 255)).mean(axis=(1, 2))
        area_edges = np.quantile(brain_area, [0.0, 0.25, 0.5, 0.75, 1.0])

        for mk, label in [("model1", "Model 1 (v1)"), ("model2", "Model 2 (v1)")]:
            yt, yp, _, gids = load_predictions_csv(metrics_dir / f"predictions_{mk}_{sp}.csv")
            errs = (yt != yp).astype(np.float64)
            gsizes = np.array([group_size_map[int(g)] for g in gids], dtype=np.int64)

            for q_idx in range(4):
                lo, hi = float(area_edges[q_idx]), float(area_edges[q_idx + 1])
                mask = (brain_area >= lo) & (brain_area <= hi if q_idx == 3 else brain_area < hi)
                err_rows.append(
                    {
                        "split": sp,
                        "model": label,
                        "dimension": "brain_area_quartile",
                        "bucket": f"Q{q_idx+1} [{lo:.3f}, {hi:.3f}]",
                        "n": int(mask.sum()),
                        "errors": int(errs[mask].sum()),
                        "error_rate": round(float(errs[mask].mean()), 4) if mask.any() else 0.0,
                        "accuracy": round(float(1.0 - errs[mask].mean()), 4) if mask.any() else 0.0,
                    }
                )

            for b_name, b_mask in [
                ("size=1 (singleton)", gsizes == 1),
                ("size=2-4", (gsizes >= 2) & (gsizes <= 4)),
                ("size=5-15", (gsizes >= 5) & (gsizes <= 15)),
                ("size=16+", gsizes >= 16),
            ]:
                err_rows.append(
                    {
                        "split": sp,
                        "model": label,
                        "dimension": "group_size_bucket",
                        "bucket": b_name,
                        "n": int(b_mask.sum()),
                        "errors": int(errs[b_mask].sum()),
                        "error_rate": round(float(errs[b_mask].mean()), 4) if b_mask.any() else 0.0,
                        "accuracy": round(float(1.0 - errs[b_mask].mean()), 4) if b_mask.any() else 0.0,
                    }
                )

    with open(metrics_dir / "error_analysis.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(err_rows[0].keys()))
        w.writeheader()
        w.writerows(err_rows)
    logger.info("Saved error_analysis.csv (%d rows).", len(err_rows))

    # --- 0b. Leakage-stratified evaluation using frozen audit embeddings ---
    with open(config.AUDIT_DIR / "dedup_metadata.csv", "r", encoding="utf-8") as f:
        dedup_rows = list(csv.DictReader(f))
    feat_npz = np.load(config.AUDIT_DIR / "audit_features_cache.npz")
    emb_all = feat_npz["embeddings"]
    assert len(dedup_rows) == len(emb_all)
    path_to_emb = {r["filepath"]: emb_all[i] for i, r in enumerate(dedup_rows)}

    train_paths = [r["filepath"] for r in split_rows if r["split"] == "train"]
    train_emb = np.stack([path_to_emb[p] for p in train_paths], axis=0)

    leak_rows: list[dict] = []
    for sp in ("val", "test"):
        for mk, label in [("model1", "Model 1 (v1)"), ("model2", "Model 2 (v1)")]:
            yt, yp, paths, _ = load_predictions_csv(metrics_dir / f"predictions_{mk}_{sp}.csv")
            sp_emb = np.stack([path_to_emb[p] for p in paths], axis=0)
            max_sim = (sp_emb @ train_emb.T).max(axis=1)
            q_edges = np.quantile(max_sim, [0.0, 0.25, 0.50, 0.75, 1.0])

            for q_idx in range(4):
                lo, hi = float(q_edges[q_idx]), float(q_edges[q_idx + 1])
                mask = (max_sim >= lo) & (max_sim <= hi if q_idx == 3 else max_sim < hi)
                acc = float((yt[mask] == yp[mask]).mean()) if mask.any() else 0.0
                leak_rows.append(
                    {
                        "split": sp,
                        "model": label,
                        "quartile": f"Q{q_idx+1} [{lo:.4f}, {hi:.4f}]",
                        "n": int(mask.sum()),
                        "mean_max_sim": round(float(max_sim[mask].mean()), 5),
                        "accuracy": round(acc, 5),
                    }
                )
            # Low-similarity subset (Q1+Q2: below median similarity to train)
            med = float(q_edges[2])
            low_mask = max_sim < med
            leak_rows.append(
                {
                    "split": sp,
                    "model": label,
                    "quartile": f"LOW_SIM_HALF (<{med:.4f})",
                    "n": int(low_mask.sum()),
                    "mean_max_sim": round(float(max_sim[low_mask].mean()), 5),
                    "accuracy": round(float((yt[low_mask] == yp[low_mask]).mean()), 5),
                }
            )

    with open(metrics_dir / "leakage_stratified_eval.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(leak_rows[0].keys()))
        w.writeheader()
        w.writerows(leak_rows)

    logger.info("=== Leakage-Stratified Accuracy (TEST, low-sim Q1 vs high-sim Q4) ===")
    for r in leak_rows:
        if r["split"] == "test":
            logger.info("  %-12s | %-26s | n=%3d | acc=%.4f", r["model"], r["quartile"], r["n"], r["accuracy"])

    # --- 0c. TTA check on VAL ONLY ---
    device = torch.device(config.DEVICE)
    val_ds = CachedMRIDataset("val", image_size=128, smoke=args.smoke)
    val_loader = make_dataloader(val_ds, batch_size=config.BATCH_SIZE, is_train=False)

    m1, _ = load_model1(device=device, tag="v1")
    m2, _ = load_model2(device=device, tag="v1")

    tta_rows: list[dict] = []
    for mk, model in [("Model 1 (v1)", m1), ("Model 2 (v1)", m2)]:
        for use_tta in (False, True):
            t0 = time.perf_counter()
            yt, yp_prob = predict_loader(model, val_loader, device, (128, 128), tta=use_tta)
            dt = time.perf_counter() - t0
            st = compute_classification_metrics(yt, yp_prob)
            tta_rows.append(
                {
                    "model": mk,
                    "split": "val",
                    "tta": use_tta,
                    "val_accuracy": st["accuracy"],
                    "val_balanced_acc": st["balanced_accuracy"],
                    "val_macro_f1": st["macro_f1"],
                    "val_macro_ovr_auc": st["macro_ovr_auc"],
                    "eval_sec": round(dt, 2),
                }
            )
            logger.info(
                "TTA check [%-12s | tta=%-5s]: val_macro_f1=%.5f | val_bal=%.5f | val_acc=%.5f (%.1fs)",
                mk,
                str(use_tta),
                st["macro_f1"],
                st["balanced_accuracy"],
                st["accuracy"],
                dt,
            )

    with open(metrics_dir / "tta_val_check.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(tta_rows[0].keys()))
        w.writeheader()
        w.writerows(tta_rows)

    save_json({"elapsed_sec": round(time.perf_counter() - t_start, 2), "tta_val_check": tta_rows}, metrics_dir / "step0_summary.json")
    logger.info("Step 0 completed in %.1fs.", time.perf_counter() - t_start)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
