"""evaluate.py - Comprehensive terminal & UI-ready evaluation for Model 1, Model 2, and optional baselines."""

from __future__ import annotations

import argparse
import csv
import math
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.stats import binomtest, chi2
from sklearn.metrics import auc, log_loss, precision_recall_curve, roc_curve
import torch
import torch.nn as nn

try:
    from tabulate import tabulate
except ImportError:  # pragma: no cover
    tabulate = None

import config
from common.dataset import CachedMRIDataset, make_dataloader
from common.metrics import compute_classification_metrics, plot_confusion_matrix
from common.models.resnet18 import build_resnet18
from common.preprocess import build_tta_views, parse_image_size, preprocess_uint8_tensor
from common.utils import ensure_dirs, load_checkpoint, load_json, save_json, seed_everything, setup_logger, sha256_file
from inference import load_model1, load_model2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained models across train/val/test splits.")
    parser.add_argument("--models", nargs="+", default=["model1", "model2"],
                        choices=["model1", "model2", "resnet18"],
                        help="Models to evaluate (missing checkpoints are skipped gracefully).")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"],
                        choices=["train", "val", "test"])
    parser.add_argument("--tag", choices=["v1", "v2", "v3"], default=config.INFERENCE_TAG)
    parser.add_argument("--tta", action=argparse.BooleanOptionalAction, default=config.INFERENCE_TTA)
    parser.add_argument("--verify-exports", action="store_true",
                        help="Check both exports against selection_val.csv before allowing test inference.")
    parser.add_argument("--leakage-quartiles", action="store_true",
                        help="Stratify held-out results by similarity to frozen audit embeddings.")
    parser.add_argument("--recompute", action="store_true", help="Recompute instead of reusing cached predictions.")
    parser.add_argument("--save-figs", action="store_true", help="Save PNG figures into outputs/figures/.")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--latency-runs", type=int, default=30)
    parser.add_argument("--bootstrap-resamples", type=int, default=1000)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if len(args.splits) != len(set(args.splits)):
        parser.error("Each split can only be evaluated once.")
    return args


def render_table(rows: list[list[Any]], headers: list[str]) -> str:
    if tabulate is not None:
        return tabulate(rows, headers=headers, tablefmt="simple")
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(headers)]
    fmt = " | ".join(f"{{:<{w}}}" for w in widths)
    sep = "-+-".join("-" * w for w in widths)
    out = [fmt.format(*headers), sep]
    out.extend(fmt.format(*[str(c) for c in r]) for r in rows)
    return "\n".join(out)


def load_split_metadata() -> dict[str, list[dict]]:
    by_split: dict[str, list[dict]] = defaultdict(list)
    groups, hashes = {}, set()
    with open(config.SPLITS_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            path = (config.PROJECT_ROOT / row["filepath"]).resolve()
            if not path.is_relative_to(config.DATA_DIR.resolve()):
                raise ValueError("Only OriginalDataset paths are permitted")
            if groups.setdefault(row["group_id"], row["split"]) != row["split"] or row["sha256"] in hashes:
                raise ValueError("Shared group or duplicate image in the frozen split")
            hashes.add(row["sha256"])
            if config.CLASS_TO_IDX[row["label"]] != int(row["class_idx"]):
                raise ValueError("Class order mismatch")
            by_split[row["split"]].append(row)
    return by_split


def audit_similarities(split_meta: dict, splits: list[str]) -> dict[str, np.ndarray]:
    """Match audit rows by original file and hash, then find nearest training images."""
    with (config.AUDIT_DIR / "dedup_metadata.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with np.load(config.AUDIT_DIR / "audit_features_cache.npz") as data:
        features = data["embeddings"]
    if len(features) != len(rows) or not np.allclose(np.linalg.norm(features, axis=1), 1, atol=1e-5):
        raise ValueError("Audit embeddings are missing or not L2-normalized")
    index = {(r["filepath"], r["sha256"]): i for i, r in enumerate(rows)}

    def gather(split):
        return features[[index[(r["filepath"], r["sha256"])] for r in split_meta[split]]]

    train = gather("train")
    return {sp: (gather(sp) @ train.T).max(axis=1) for sp in splits if sp != "train"}


def quartile_rows(similarities, targets, probabilities):
    rows = []
    for sp, sim in similarities.items():
        edges = np.quantile(sim, [0, .25, .5, .75, 1])
        bins = np.searchsorted(edges[1:-1], sim, side="right")
        for q in range(4):
            mask = bins == q
            for key, probs in probabilities[sp].items():
                correct = targets[sp][mask] == probs[mask].argmax(axis=1)
                rows.append(dict(split=sp, model=key, quartile=f"Q{q+1}", n=len(correct),
                                 lower=round(float(edges[q]), 6), upper=round(float(edges[q+1]), 6),
                                 accuracy=round(float(correct.mean()), 5) if len(correct) else None))
    return rows


def export_references(metrics_dir, args, models):
    if args.smoke or not args.tta or set(models) != {"model1", "model2"} or "val" not in args.splits:
        raise ValueError("Export verification requires both models and full validation with TTA")
    if "test" in args.splits and args.splits.index("test") < args.splits.index("val"):
        raise ValueError("Validation must precede test")
    with (metrics_dir / "selection_val.csv").open(encoding="utf-8") as f:
        selected = {row["model_key"]: row for row in csv.DictReader(f) if row["selected"] == "True"}
    for key, (_, meta) in models.items():
        if (Path(meta["checkpoint"]).parent != config.PROJECT_ROOT / "models"
                or meta["source_checkpoint"] != selected[key]["checkpoint"]
                or meta["tag"] != selected[key]["tag"]):
            raise ValueError(f"{key} does not match the selected export")
    return {k: float(row["macro_f1"]) for k, row in selected.items()}


def resolve_available_models(requested: list[str], tag: str, device: torch.device, logger) -> dict[str, tuple[nn.Module, dict[str, Any]]]:
    models: dict[str, tuple[nn.Module, dict[str, Any]]] = {}
    for m_key in requested:
        try:
            if m_key == "model1":
                mod, meta = load_model1(device=device, tag=tag)
                meta["display_name"] = "Model 1"
                models["model1"] = (mod, meta)
            elif m_key == "model2":
                mod, meta = load_model2(device=device, tag=tag)
                meta["display_name"] = "Model 2"
                models["model2"] = (mod, meta)
            elif m_key == "resnet18":
                ckpt_p = config.RESNET18_BEST_CKPT
                if not ckpt_p.exists():
                    continue
                ckpt = load_checkpoint(ckpt_p, map_location="cpu")
                cfg = ckpt.get("config", {})
                mod = build_resnet18(num_classes=config.NUM_CLASSES, pretrained=False)
                mod.load_state_dict(ckpt["model_state_dict"], strict=True)
                mod.eval().to(device)
                models["resnet18"] = (
                    mod,
                    {
                        "checkpoint": str(ckpt_p),
                        "display_name": "ResNet-18",
                        "image_size": parse_image_size(cfg.get("image_size", config.IMAGE_SIZE)),
                        "params": sum(p.numel() for p in mod.parameters()),
                        "model_size_mb": round(ckpt_p.stat().st_size / (1024.0 * 1024.0), 2),
                    },
                )
        except FileNotFoundError as exc:
            logger.warning("Skipping unavailable model '%s' (tag='%s'): %s", m_key, tag, exc)
    return models


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader,
    device: torch.device,
    image_size: tuple[int, int],
    tta: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []
    for xb_u8, yb in loader:
        xb = preprocess_uint8_tensor(xb_u8.to(device), image_size=image_size)
        views = build_tta_views(xb, shift_px=2) if tta else [xb]
        p_sum = None
        for v in views:
            logits = model(v)
            p = torch.softmax(logits, dim=1)
            p_sum = p if p_sum is None else (p_sum + p)
        probs_list.append((p_sum / float(len(views))).cpu().numpy())
        targets_list.append(yb.numpy())
    return np.concatenate(targets_list, axis=0), np.concatenate(probs_list, axis=0)


@torch.no_grad()
def measure_cpu_latency_p50_p95(
    model: nn.Module,
    image_size: tuple[int, int],
    runs: int = 30,
    tta: bool = False,
) -> tuple[float, float]:
    h, w = image_size
    model_cpu = model.to("cpu").eval()
    x = torch.randn(1, 3, h, w)
    for _ in range(3):
        _ = model_cpu(x)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        views = build_tta_views(x, shift_px=2) if tta else [x]
        for v in views:
            _ = model_cpu(v)
        times.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.percentile(times, 50)), 2), round(float(np.percentile(times, 95)), 2)


def compute_calibration_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[list[dict], float]:
    conf = np.max(y_prob, axis=1)
    pred = np.argmax(y_prob, axis=1)
    correct = (pred == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins_out: list[dict] = []
    ece = 0.0
    n = max(1, len(y_true))
    for b in range(n_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        mask = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            mean_c = float(conf[mask].mean())
            emp_a = float(correct[mask].mean())
            ece += (cnt / n) * abs(emp_a - mean_c)
        else:
            mean_c = 0.0
            emp_a = 0.0
        bins_out.append(
            {
                "bin_idx": b,
                "bin_low": round(lo, 2),
                "bin_high": round(hi, 2),
                "count": cnt,
                "mean_conf": round(mean_c, 5),
                "empirical_acc": round(emp_a, 5),
            }
        )
    return bins_out, round(float(ece), 5)


def save_roc_and_pr_csvs(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    roc_path: Path,
    pr_path: Path,
) -> None:
    n_classes = config.NUM_CLASSES
    y_onehot = np.eye(n_classes, dtype=np.int64)[y_true]

    roc_rows: list[dict] = []
    pr_rows: list[dict] = []
    per_cls_fpr: list[np.ndarray] = []
    per_cls_tpr: list[np.ndarray] = []

    for i, cls_name in enumerate(config.CLASS_NAMES):
        yi = y_onehot[:, i]
        pi = y_prob[:, i]
        if 0 < int(yi.sum()) < len(yi):
            fpr, tpr, thresh = roc_curve(yi, pi)
            per_cls_fpr.append(fpr)
            per_cls_tpr.append(tpr)
            for f_v, t_v, th_v in zip(fpr, tpr, thresh):
                roc_rows.append(
                    {
                        "class": cls_name,
                        "fpr": round(float(f_v), 5),
                        "tpr": round(float(t_v), 5),
                        "threshold": round(float(th_v), 6) if np.isfinite(th_v) else "inf",
                    }
                )
            prec, rec, pr_th = precision_recall_curve(yi, pi)
            for idx_p in range(len(prec)):
                th_val = pr_th[idx_p] if idx_p < len(pr_th) else 1.0
                pr_rows.append(
                    {
                        "class": cls_name,
                        "precision": round(float(prec[idx_p]), 5),
                        "recall": round(float(rec[idx_p]), 5),
                        "threshold": round(float(th_val), 6),
                    }
                )

    # Micro-average ROC & PR
    fpr_mic, tpr_mic, th_mic = roc_curve(y_onehot.ravel(), y_prob.ravel())
    for f_v, t_v, th_v in zip(fpr_mic, tpr_mic, th_mic):
        roc_rows.append(
            {
                "class": "micro",
                "fpr": round(float(f_v), 5),
                "tpr": round(float(t_v), 5),
                "threshold": round(float(th_v), 6) if np.isfinite(th_v) else "inf",
            }
        )
    prec_mic, rec_mic, pr_th_mic = precision_recall_curve(y_onehot.ravel(), y_prob.ravel())
    for idx_p in range(len(prec_mic)):
        th_val = pr_th_mic[idx_p] if idx_p < len(pr_th_mic) else 1.0
        pr_rows.append(
            {
                "class": "micro",
                "precision": round(float(prec_mic[idx_p]), 5),
                "recall": round(float(rec_mic[idx_p]), 5),
                "threshold": round(float(th_val), 6),
            }
        )

    # Macro-average ROC
    if per_cls_fpr:
        all_fpr = np.unique(np.concatenate(per_cls_fpr))
        mean_tpr = np.zeros_like(all_fpr)
        for f_arr, t_arr in zip(per_cls_fpr, per_cls_tpr):
            mean_tpr += np.interp(all_fpr, f_arr, t_arr)
        mean_tpr /= float(len(per_cls_fpr))
        for f_v, t_v in zip(all_fpr, mean_tpr):
            roc_rows.append({"class": "macro", "fpr": round(float(f_v), 5), "tpr": round(float(t_v), 5), "threshold": ""})

    with open(roc_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["class", "fpr", "tpr", "threshold"])
        w.writeheader()
        w.writerows(roc_rows)

    with open(pr_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["class", "precision", "recall", "threshold"])
        w.writeheader()
        w.writerows(pr_rows)


def compute_mcnemar(y_true: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> dict[str, Any]:
    pred1 = np.argmax(p1, axis=1)
    pred2 = np.argmax(p2, axis=1)
    c1 = pred1 == y_true
    c2 = pred2 == y_true

    both_right = int((c1 & c2).sum())
    only_m1 = int((c1 & ~c2).sum())
    only_m2 = int((~c1 & c2).sum())
    both_wrong = int((~c1 & ~c2).sum())
    same_pred_pct = round(100.0 * float((pred1 == pred2).mean()), 2)

    n_disc = only_m1 + only_m2
    if n_disc == 0:
        p_val = 1.0
        stat = 0.0
        method = "exact_empty"
    elif n_disc < 25:
        res = binomtest(min(only_m1, only_m2), n_disc, 0.5, alternative="two-sided")
        p_val = float(res.pvalue)
        stat = float(abs(only_m1 - only_m2))
        method = "exact_binomial"
    else:
        stat = float(max(0, abs(only_m1 - only_m2) - 1.0) ** 2 / n_disc)
        p_val = float(1.0 - chi2.cdf(stat, df=1))
        method = "continuity_corrected_chi2"

    return {
        "both_right": both_right,
        "only_model1_right": only_m1,
        "only_model2_right": only_m2,
        "both_wrong": both_wrong,
        "same_prediction_pct": same_pred_pct,
        "mcnemar_method": method,
        "mcnemar_stat": round(stat, 4),
        "mcnemar_p_value": round(p_val, 6),
    }


def group_bootstrap_macro_f1_diff(
    y_true: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    group_ids: np.ndarray,
    n_boot: int = 1000,
    seed: int = config.SEED,
) -> dict[str, float]:
    """Bootstrap 95% CI for macro-F1(Model 2) - macro-F1(Model 1) resampled by pseudo-patient group."""
    rng = np.random.default_rng(seed)
    pred1 = np.argmax(p1, axis=1)
    pred2 = np.argmax(p2, axis=1)

    unique_groups = np.unique(group_ids)
    group_to_idx = [np.where(group_ids == g)[0] for g in unique_groups]
    n_groups = len(unique_groups)

    def fast_macro_f1(yt: np.ndarray, yp: np.ndarray) -> float:
        f1s = []
        for c in range(config.NUM_CLASSES):
            tp = float(((yt == c) & (yp == c)).sum())
            fp = float(((yt != c) & (yp == c)).sum())
            fn = float(((yt == c) & (yp != c)).sum())
            denom = 2.0 * tp + fp + fn
            f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
        return float(np.mean(f1s))

    obs_diff = fast_macro_f1(y_true, pred2) - fast_macro_f1(y_true, pred1)
    diffs = np.zeros(n_boot, dtype=np.float64)
    for b in range(n_boot):
        chosen = rng.integers(0, n_groups, size=n_groups)
        idx = np.concatenate([group_to_idx[g] for g in chosen])
        diffs[b] = fast_macro_f1(y_true[idx], pred2[idx]) - fast_macro_f1(y_true[idx], pred1[idx])

    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "observed_diff": round(obs_diff, 5),
        "ci95_low": round(float(ci_lo), 5),
        "ci95_high": round(float(ci_hi), 5),
        "n_groups": int(n_groups),
        "n_resamples": int(n_boot),
    }


def export_misclassified_thumbs(
    split_rows: list[dict],
    y_true: np.ndarray,
    preds_by_model: dict[str, np.ndarray],
    thumbs_dir: Path,
    max_thumbs: int = 48,
) -> list[dict]:
    """Save up to 48 small JPEG thumbnails (< 20 KB) of misclassified test images."""
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    previous = thumbs_dir / "thumbs_manifest.csv"
    if previous.exists():
        with previous.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                name = row["thumb"]
                if Path(name).name == name and name.startswith("err_") and name.endswith(".jpg"):
                    (thumbs_dir / name).unlink(missing_ok=True)

    m1_p = preds_by_model.get("model1")
    m2_p = preds_by_model.get("model2")
    ref_p = m2_p if m2_p is not None else m1_p
    if ref_p is None:
        return []

    mis_mask = np.zeros(len(y_true), dtype=bool)
    if m1_p is not None:
        mis_mask |= np.argmax(m1_p, axis=1) != y_true
    if m2_p is not None:
        mis_mask |= np.argmax(m2_p, axis=1) != y_true

    mis_indices = np.where(mis_mask)[0].tolist()
    # Prioritize disagreements / confident mistakes
    mis_indices.sort(key=lambda idx: float(np.max(ref_p[idx])), reverse=True)
    chosen = mis_indices[:max_thumbs]

    manifest: list[dict] = []
    for k, idx in enumerate(chosen):
        src = config.PROJECT_ROOT / split_rows[idx]["filepath"]
        thumb_name = f"err_{k:02d}_{src.stem}.jpg"
        dst = thumbs_dir / thumb_name
        with Image.open(src) as img:
            gray = img.convert("L").resize((128, 128), Image.Resampling.BILINEAR)
            gray.save(dst, format="JPEG", quality=75, optimize=True)
        manifest.append(
            {
                "thumb": thumb_name,
                "filepath": split_rows[idx]["filepath"],
                "group_id": split_rows[idx]["group_id"],
                "true_label": config.IDX_TO_CLASS[int(y_true[idx])],
                "model1_pred": config.IDX_TO_CLASS[int(np.argmax(m1_p[idx]))] if m1_p is not None else "",
                "model1_conf": round(float(np.max(m1_p[idx])), 4) if m1_p is not None else "",
                "model2_pred": config.IDX_TO_CLASS[int(np.argmax(m2_p[idx]))] if m2_p is not None else "",
                "model2_conf": round(float(np.max(m2_p[idx])), 4) if m2_p is not None else "",
            }
        )

    with open(thumbs_dir / "thumbs_manifest.csv", "w", newline="", encoding="utf-8") as f:
        if manifest:
            w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
            w.writeheader()
            w.writerows(manifest)
    return manifest


def main() -> int:
    args = parse_args()
    seed_everything(config.SEED)
    ensure_dirs()
    metrics_dir = config.OUTPUT_DIR / "metrics"
    figures_dir = config.OUTPUT_DIR / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    if args.save_figs:
        figures_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("evaluate", config.LOG_DIR / "evaluate.log")

    device = torch.device(config.DEVICE)
    split_meta = load_split_metadata()
    models = resolve_available_models(args.models, args.tag, device, logger)
    if not models:
        raise RuntimeError("No requested models found on disk.")

    model_keys = list(models.keys())
    references = export_references(metrics_dir, args, models) if args.verify_exports else {}
    parity = {}
    similarities = audit_similarities(split_meta, args.splits) if args.leakage_quartiles and not args.smoke else {}
    manifest_path = metrics_dir / "prediction_sources.json"
    manifest = load_json(manifest_path) if manifest_path.exists() else {}
    split_hash = sha256_file(config.SPLITS_CSV)
    suffix_tag = f"_{args.tag}" if args.tag != "v1" else ""
    results: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)  # split -> m_key -> metrics
    probs_cache: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
    targets_cache: dict[str, np.ndarray] = {}
    latency_info: dict[str, dict[str, Any]] = {}

    for m_key, (model, meta) in models.items():
        model.to(memory_format=torch.channels_last)
        p50, p95 = measure_cpu_latency_p50_p95(
            model, meta["image_size"], runs=5 if args.smoke else args.latency_runs, tta=args.tta
        )
        latency_info[m_key] = {
            "display_name": meta["display_name"],
            "params": int(meta["params"]),
            "params_m": round(meta["params"] / 1e6, 3),
            "model_size_mb": meta["model_size_mb"],
            "cpu_latency_p50_ms": p50,
            "cpu_latency_p95_ms": p95,
            "checkpoint": Path(meta["checkpoint"]).relative_to(config.PROJECT_ROOT).as_posix(),
            "sha256": sha256_file(Path(meta["checkpoint"])),
            "source_checkpoint": meta.get("source_checkpoint"),
            "tag": meta.get("tag", args.tag),
            "image_size": list(meta["image_size"]),
        }

        # Copy training history CSV if present
        hist_stem = meta.get("source_checkpoint", "resnet18_best.pt").removesuffix("_best.pt")
        hist_src = config.OUTPUT_DIR / f"{hist_stem}_history.csv"
        if hist_src.exists() and not args.smoke:
            shutil.copy2(hist_src, metrics_dir / f"history_{m_key}{suffix_tag}.csv")

    for sp in args.splits:
        rows_sp = split_meta[sp][:16] if args.smoke else split_meta[sp]
        for m_key, (model, meta) in models.items():
            pred_csv = metrics_dir / f"predictions_{m_key}{suffix_tag}_{sp}.csv"
            provenance = {"weights_sha256": latency_info[m_key]["sha256"], "split_sha256": split_hash,
                          "tta": args.tta, "image_size": list(meta["image_size"])}
            use_cached = (not args.recompute and not args.smoke and pred_csv.exists()
                          and manifest.get(pred_csv.name) == {**provenance, "csv_sha256": sha256_file(pred_csv)})
            logger.info("%s %s | n=%d | TTA=%s | %s", m_key, sp, len(rows_sp), args.tta,
                        "verified cache" if use_cached else "inference")
            if use_cached:
                with open(pred_csv, "r", encoding="utf-8") as f:
                    cached_rows = list(csv.DictReader(f))
                if [(r["path"], r["group_id"]) for r in cached_rows] == [(r["filepath"], r["group_id"]) for r in rows_sp]:
                    y_true = np.array([config.CLASS_TO_IDX[r["true_label"]] for r in cached_rows], dtype=np.int64)
                    y_prob = np.array(
                        [[float(r[f"p_{c}"]) for c in config.CLASS_NAMES] for r in cached_rows],
                        dtype=np.float32,
                    )
                else:
                    use_cached = False

            if not use_cached:
                ds = CachedMRIDataset(sp, image_size=meta["image_size"], smoke=args.smoke)
                if not np.array_equal(ds.labels, [int(r["class_idx"]) for r in rows_sp]):
                    raise ValueError(f"Cache labels do not match frozen split for {sp}")
                loader = make_dataloader(ds, batch_size=args.batch_size, is_train=False)
                y_true, y_prob = predict_loader(model, loader, device, meta["image_size"], tta=args.tta)
                del loader, ds

            if not np.array_equal(y_true, [int(r["class_idx"]) for r in rows_sp]):
                raise ValueError(f"Prediction order mismatch for {sp}")
            if not np.allclose(y_prob.sum(axis=1), 1, atol=1e-5):
                raise ValueError("Invalid prediction probabilities")

            targets_cache[sp] = y_true
            probs_cache[sp][m_key] = y_prob

            m_stats = compute_classification_metrics(y_true, y_prob)
            if references and sp == "val":
                delta = round(abs(m_stats["macro_f1"] - references[m_key]), 6)
                parity[m_key] = dict(source_macro_f1=references[m_key], export_macro_f1=m_stats["macro_f1"],
                                     absolute_difference=delta, tolerance=0.001)
                logger.info("Export validation %s | %s", m_key, parity[m_key])
                if delta > 0.001:
                    raise ValueError(f"{m_key} export failed validation parity")
            try:
                ll = float(log_loss(y_true, np.clip(y_prob, 1e-7, 1.0), labels=list(range(config.NUM_CLASSES))))
            except ValueError:
                ll = float("nan")
            m_stats["log_loss"] = round(ll, 5) if not math.isnan(ll) else None
            m_stats.update(latency_info[m_key])
            results[sp][m_key] = m_stats

            if not args.smoke:
                # per_class_<model>_<split>.csv
                pc_path = metrics_dir / f"per_class_{m_key}{suffix_tag}_{sp}.csv"
                with open(pc_path, "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(
                        f,
                        fieldnames=[
                            "class", "support", "tp", "precision", "recall",
                            "recall_ci95_low", "recall_ci95_high", "f1", "ovr_auc",
                        ],
                    )
                    w.writeheader()
                    for cname, cstats in m_stats["per_class"].items():
                        w.writerow({"class": cname, **cstats})

                # confusion_<model>_<split>.csv
                cm_path = metrics_dir / f"confusion_{m_key}{suffix_tag}_{sp}.csv"
                cm = np.asarray(m_stats["confusion_matrix"], dtype=np.int64)
                cm_norm = np.asarray(m_stats["confusion_matrix_normalized"], dtype=np.float64)
                with open(cm_path, "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(["type", "true_class", *config.CLASS_NAMES])
                    for idx_r, cname in enumerate(config.CLASS_NAMES):
                        w.writerow(["counts", cname, *cm[idx_r].tolist()])
                    for idx_r, cname in enumerate(config.CLASS_NAMES):
                        w.writerow(["normalized", cname, *cm_norm[idx_r].tolist()])

                # roc & pr CSVs
                save_roc_and_pr_csvs(
                    y_true,
                    y_prob,
                    metrics_dir / f"roc_{m_key}{suffix_tag}_{sp}.csv",
                    metrics_dir / f"pr_{m_key}{suffix_tag}_{sp}.csv",
                )

                # calibration CSV
                bins, ece = compute_calibration_bins(y_true, y_prob)
                m_stats["ece"] = ece
                with open(metrics_dir / f"calibration_{m_key}{suffix_tag}_{sp}.csv", "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=["bin_idx", "bin_low", "bin_high", "count", "mean_conf", "empirical_acc", "ece_total"])
                    w.writeheader()
                    for b_row in bins:
                        w.writerow({**b_row, "ece_total": ece})

                # predictions CSV
                with open(pred_csv, "w", newline="", encoding="utf-8") as f:
                    fieldnames = ["path", "true_label", "pred_label", *[f"p_{c}" for c in config.CLASS_NAMES], "group_id"]
                    w = csv.DictWriter(f, fieldnames=fieldnames)
                    w.writeheader()
                    for i_row, r_meta in enumerate(rows_sp):
                        pred_lbl = config.IDX_TO_CLASS[int(np.argmax(y_prob[i_row]))]
                        row_out = {
                            "path": r_meta["filepath"],
                            "true_label": config.IDX_TO_CLASS[int(y_true[i_row])],
                            "pred_label": pred_lbl,
                            "group_id": r_meta["group_id"],
                        }
                        for c_i, cname in enumerate(config.CLASS_NAMES):
                            row_out[f"p_{cname}"] = format(float(y_prob[i_row, c_i]), ".9g")
                        w.writerow(row_out)
                manifest[pred_csv.name] = {**provenance, "csv_sha256": sha256_file(pred_csv)}
                save_json(manifest, manifest_path)

                if args.save_figs:
                    plot_confusion_matrix(
                        m_stats["confusion_matrix"],
                        config.CLASS_NAMES,
                        f"{meta['display_name']} ({sp})",
                        figures_dir / f"confusion_{m_key}{suffix_tag}_{sp}.png",
                    )

    # 1. Print Comparison Tables per split & build comparison_table.csv
    comparison_rows_csv: list[dict] = []
    headline_metrics = [
        ("accuracy", "Accuracy", True),
        ("balanced_accuracy", "Balanced Accuracy", True),
        ("macro_f1", "Macro-F1", True),
        ("weighted_f1", "Weighted F1", True),
        ("macro_precision", "Macro Precision", True),
        ("macro_recall", "Macro Recall", True),
        ("macro_ovr_auc", "Macro OvR AUC", True),
        ("log_loss", "Log Loss", False),
        ("ece", "Calibration error", False),
    ]

    for sp in args.splits:
        print(f"\n=== Comparison Table ({sp.upper()} split, n={len(targets_cache[sp])}, tag={args.tag}, tta={args.tta}) ===")
        tbl_rows = []
        has_both = "model1" in results[sp] and "model2" in results[sp]
        for key, label, higher_better in headline_metrics:
            row_vals = [label]
            for mk in model_keys:
                v = results[sp][mk].get(key)
                row_vals.append(f"{v:.5f}" if v is not None else "N/A")
            if has_both:
                v1, v2 = results[sp]["model1"].get(key), results[sp]["model2"].get(key)
                if v1 is not None and v2 is not None:
                    delta = v2 - v1
                    winner = "Model 2" if (delta > 0 if higher_better else delta < 0) else ("Tie" if abs(delta) < 1e-6 else "Model 1")
                    row_vals.extend([f"{delta:+.5f}", winner])
                else:
                    row_vals.extend(["N/A", "N/A"])
            tbl_rows.append(row_vals)

        for key, label in [
            ("params", "Parameters"),
            ("model_size_mb", "Weights (MiB)"),
            ("cpu_latency_p50_ms", "CPU Latency p50 (ms)"),
            ("cpu_latency_p95_ms", "CPU Latency p95 (ms)"),
        ]:
            row_vals = [label] + [str(results[sp][mk].get(key)) for mk in model_keys]
            if has_both:
                row_vals.extend(["-", "-"])
            tbl_rows.append(row_vals)

        headers = ["Metric"] + [models[mk][1]["display_name"] for mk in model_keys]
        if has_both:
            headers += ["Delta (M2-M1)", "Winner"]
        print(render_table(tbl_rows, headers))

        for mk in model_keys:
            r = results[sp][mk]
            comparison_rows_csv.append(
                {
                    "tag": args.tag,
                    "tta": args.tta,
                    "split": sp,
                    "model_key": mk,
                    "model": models[mk][1]["display_name"],
                    "accuracy": r["accuracy"],
                    "balanced_accuracy": r["balanced_accuracy"],
                    "macro_f1": r["macro_f1"],
                    "weighted_f1": r["weighted_f1"],
                    "macro_precision": r["macro_precision"],
                    "macro_recall": r["macro_recall"],
                    "macro_ovr_auc": r["macro_ovr_auc"],
                    "log_loss": r["log_loss"],
                    "ece": r.get("ece"),
                    "params": r["params"],
                    "model_size_mb": r["model_size_mb"],
                    "cpu_latency_p50_ms": r["cpu_latency_p50_ms"],
                    "cpu_latency_p95_ms": r["cpu_latency_p95_ms"],
                }
            )

    # 2. Per-class tables per split
    for sp in args.splits:
        for mk in model_keys:
            print(f"\n--- Per-Class ({sp.upper()} | {models[mk][1]['display_name']}) ---")
            rows_pc = []
            for cname in config.CLASS_NAMES:
                c = results[sp][mk]["per_class"][cname]
                rows_pc.append(
                    [
                        cname,
                        c["support"],
                        f"{c['precision']:.4f}",
                        f"{c['recall']:.4f} [{c['recall_ci95_low']:.3f}, {c['recall_ci95_high']:.3f}]",
                        f"{c['f1']:.4f}",
                        f"{c['ovr_auc']:.4f}" if c["ovr_auc"] is not None else "N/A",
                    ]
                )
            print(render_table(rows_pc, ["Class", "Support", "Precision", "Recall (Wilson 95% CI)", "F1", "OvR AUC"]))

    # 3. Confusion matrices as text grids
    short_cls = [c.replace("Demented", "") for c in config.CLASS_NAMES]
    for sp in args.splits:
        for mk in model_keys:
            cm = results[sp][mk]["confusion_matrix"]
            cm_n = results[sp][mk]["confusion_matrix_normalized"]
            print(f"\n--- Confusion Matrix ({sp.upper()} | {models[mk][1]['display_name']}) ---")
            grid_rows = [
                [
                    short_cls[i],
                    *[f"{cm[i][j]} ({cm_n[i][j]:.2f})" for j in range(config.NUM_CLASSES)],
                ]
                for i in range(config.NUM_CLASSES)
            ]
            print(render_table(grid_rows, ["True \\ Pred", *short_cls]))

    # 4. Generalisation-gap rows
    gaps: dict[str, dict[str, float]] = {}
    if "train" in results:
        print("\n=== Generalisation Gap ===")
        gap_rows = []
        for mk in model_keys:
            gaps[mk] = {}
            tr = results["train"][mk]
            for hold in ("val", "test"):
                if hold in results:
                    d_acc = round(tr["accuracy"] - results[hold][mk]["accuracy"], 5)
                    d_f1 = round(tr["macro_f1"] - results[hold][mk]["macro_f1"], 5)
                    gaps[mk][f"train_minus_{hold}_acc"] = d_acc
                    gaps[mk][f"train_minus_{hold}_macro_f1"] = d_f1
                    gap_rows.append([models[mk][1]["display_name"], f"train - {hold}", f"{d_acc:+.5f}", f"{d_f1:+.5f}"])
        print(render_table(gap_rows, ["Model", "Gap", "Accuracy Gap", "Macro-F1 Gap"]))

    # 5 & 6. Agreement + McNemar + Group Bootstrap CI on test (if test evaluated and >=2 models)
    stats_test: dict[str, Any] = {}
    if "test" in probs_cache and "model1" in probs_cache["test"] and "model2" in probs_cache["test"]:
        yt_test = targets_cache["test"]
        p1_test = probs_cache["test"]["model1"]
        p2_test = probs_cache["test"]["model2"]
        mcn = compute_mcnemar(yt_test, p1_test, p2_test)

        rows_te = split_meta["test"][:16] if args.smoke else split_meta["test"]
        gids = np.array([int(r["group_id"]) for r in rows_te], dtype=np.int64)
        boot = group_bootstrap_macro_f1_diff(
            yt_test, p1_test, p2_test, gids, n_boot=50 if args.smoke else args.bootstrap_resamples
        )
        stats_test = {"agreement_mcnemar": mcn, "group_bootstrap_macro_f1_diff": boot}

        print("\n=== Test Set Agreement & Statistical Comparison (Model 2 vs Model 1) ===")
        print(
            f"Agreement: same_pred={mcn['same_prediction_pct']}% | both_right={mcn['both_right']} | "
            f"only_M1={mcn['only_model1_right']} | only_M2={mcn['only_model2_right']} | both_wrong={mcn['both_wrong']}"
        )
        print(
            f"McNemar ({mcn['mcnemar_method']}): stat={mcn['mcnemar_stat']}, p={mcn['mcnemar_p_value']}"
        )
        print(
            f"Group-Bootstrap Macro-F1 Diff (M2 - M1, {boot['n_resamples']} resamples over {boot['n_groups']} groups): "
            f"{boot['observed_diff']:+.5f} [95% CI: {boot['ci95_low']:+.5f}, {boot['ci95_high']:+.5f}]"
        )

    quartiles = quartile_rows(similarities, targets_cache, probs_cache)
    if quartiles:
        print("\n=== Accuracy by nearest training image cosine similarity (Q1 lowest) ===")
        print(render_table([list(r.values()) for r in quartiles], list(quartiles[0])))
        with (metrics_dir / f"leakage_stratified_eval{suffix_tag}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(quartiles[0]))
            writer.writeheader()
            writer.writerows(quartiles)

    if not args.smoke:
        with open(metrics_dir / "comparison_table.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(comparison_rows_csv[0].keys()))
            w.writeheader()
            w.writerows(comparison_rows_csv)

        thumbs_manifest = []
        if "test" in probs_cache:
            thumbs_manifest = export_misclassified_thumbs(
                split_meta["test"], targets_cache["test"], probs_cache["test"], metrics_dir / "thumbs"
            )

        summary_payload = {
            "tag": args.tag,
            "tta": args.tta,
            "splits": args.splits,
            "models": latency_info,
            "results": results,
            "generalisation_gaps": gaps,
            "test_statistics": stats_test,
            "export_validation": parity,
            "similarity_quartiles": quartiles,
            "split_sha256": split_hash,
            "cpu_threads": torch.get_num_threads(),
            "misclassified_thumbs_count": len(thumbs_manifest),
        }
        save_json(summary_payload, metrics_dir / "summary.json")

        if args.save_figs:
            for sp in args.splits:
                # ROC curves figure
                fig, axes = plt.subplots(2, 2, figsize=(11, 9), dpi=150)
                colors = ["#4c78a8", "#f58518", "#54a24b"]
                for ax, cname in zip(axes.flat, config.CLASS_NAMES):
                    for mk, col in zip(model_keys, colors):
                        rc = results[sp][mk]["roc_curves"].get(cname, {})
                        fpr, tpr, auc_v = rc.get("fpr", [0, 1]), rc.get("tpr", [0, 1]), rc.get("auc")
                        lbl = f"{models[mk][1]['display_name']} (AUC={auc_v:.3f})" if auc_v is not None else mk
                        ax.plot(fpr, tpr, label=lbl, color=col, linewidth=1.8)
                    ax.plot([0, 1], [0, 1], "--", color="#888888", linewidth=1.0)
                    ax.set_title(f"OvR ROC: {cname}")
                    ax.set_xlabel("False Positive Rate")
                    ax.set_ylabel("True Positive Rate")
                    ax.legend(fontsize=8, loc="lower right")
                    ax.grid(alpha=0.25)
                fig.suptitle(f"ROC Comparison ({sp} split, tag={args.tag})", fontsize=12)
                fig.tight_layout(rect=[0, 0, 1, 0.96])
                fig.savefig(figures_dir / f"roc_curves{suffix_tag}_{sp}.png")
                plt.close(fig)

                # Comparison bars figure
                fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=150)
                metric_keys = ["accuracy", "balanced_accuracy", "macro_f1", "macro_ovr_auc"]
                x = np.arange(len(metric_keys))
                width = 0.72 / max(1, len(model_keys))
                for i, mk in enumerate(model_keys):
                    vals = [results[sp][mk].get(k) or 0.0 for k in metric_keys]
                    offset = (i - (len(model_keys) - 1) / 2.0) * width
                    bars = ax.bar(x + offset, vals, width=width, label=models[mk][1]["display_name"], color=colors[i % len(colors)])
                    for b, v in zip(bars, vals):
                        ax.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
                ax.set_xticks(x)
                ax.set_xticklabels(["Accuracy", "Balanced Acc", "Macro-F1", "Macro AUC"])
                ax.set_ylim(0, 1.12)
                ax.set_title(f"Model Comparison ({sp} split, tag={args.tag})")
                ax.legend()
                ax.grid(axis="y", alpha=0.25)
                fig.tight_layout()
                fig.savefig(figures_dir / f"comparison_bars{suffix_tag}_{sp}.png")
                plt.close(fig)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
