"""evaluate.py - Unified evaluation for Model 1, Model 2, optional ResNet-18, and logit-average ensemble."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

import config
from common.dataset import CachedMRIDataset, make_dataloader
from common.metrics import compute_classification_metrics, plot_confusion_matrix, save_per_class_csv
from common.models.resnet18 import build_resnet18
from common.preprocess import preprocess_uint8_tensor
from common.utils import ensure_dirs, load_checkpoint, save_json, seed_everything, setup_logger
from inference import load_model1, load_model2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained models and save machine-readable outputs.")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--image-size", type=int, default=config.IMAGE_SIZE)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--model1-ckpt", type=Path, default=None)
    parser.add_argument("--model2-ckpt", type=Path, default=None)
    parser.add_argument("--resnet18-ckpt", type=Path, default=config.RESNET18_BEST_CKPT)
    parser.add_argument("--latency-runs", type=int, default=30)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


@torch.no_grad()
def collect_logits(model: nn.Module, loader, device: torch.device, image_size: int) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []
    for xb_u8, yb in loader:
        xb = preprocess_uint8_tensor(xb_u8.to(device), image_size=image_size)
        logits = model(xb)
        logits_list.append(logits.cpu().numpy())
        targets_list.append(yb.numpy())
    return np.concatenate(targets_list, axis=0), np.concatenate(logits_list, axis=0)


@torch.no_grad()
def measure_cpu_latency_ms(model: nn.Module, image_size: int, runs: int = 30) -> float:
    model_cpu = model.to("cpu").eval()
    x = torch.randn(1, 3, image_size, image_size)
    for _ in range(5):
        _ = model_cpu(x)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = model_cpu(x)
        times.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.median(times)), 2)


def plot_roc_comparison(model_metrics: dict[str, dict[str, Any]], out_path: Path, split_name: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), dpi=150)
    colors = ["#4c78a8", "#f58518", "#54a24b", "#b279a2"]

    for ax, cls_name in zip(axes.flat, config.CLASS_NAMES):
        for (m_name, m_data), col in zip(model_metrics.items(), colors):
            rc = m_data["roc_curves"].get(cls_name, {})
            fpr, tpr, auc_v = rc.get("fpr", [0, 1]), rc.get("tpr", [0, 1]), rc.get("auc")
            lbl = f"{m_name} (AUC={auc_v:.3f})" if auc_v is not None else m_name
            ax.plot(fpr, tpr, label=lbl, color=col, linewidth=1.8)
        ax.plot([0, 1], [0, 1], "--", color="#888888", linewidth=1.0)
        ax.set_title(f"OvR ROC: {cls_name}")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(fontsize=8, loc="lower right")
        ax.grid(alpha=0.25)

    fig.suptitle(f"One-vs-Rest ROC Comparison ({split_name} split)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_per_class_f1_comparison(model_metrics: dict[str, dict[str, Any]], out_path: Path, split_name: str) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=150)
    m_names = list(model_metrics.keys())
    x = np.arange(len(config.CLASS_NAMES))
    width = 0.78 / max(1, len(m_names))
    colors = ["#4c78a8", "#f58518", "#54a24b", "#b279a2"]

    for i, m_name in enumerate(m_names):
        vals = [model_metrics[m_name]["per_class"][c]["f1"] for c in config.CLASS_NAMES]
        offset = (i - (len(m_names) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width=width, label=m_name, color=colors[i % len(colors)])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(config.CLASS_NAMES)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("F1 Score")
    ax.set_title(f"Per-Class F1 Comparison ({split_name} split)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    seed_everything(config.SEED)
    ensure_dirs()
    metrics_dir = config.OUTPUT_DIR / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("evaluate", config.LOG_DIR / "evaluate.log")

    device = torch.device(config.DEVICE)
    ds = CachedMRIDataset(args.split, image_size=args.image_size, smoke=args.smoke)
    loader = make_dataloader(ds, batch_size=args.batch_size, is_train=False)

    models_eval: dict[str, tuple[nn.Module, dict[str, Any]]] = {}
    m1, meta1 = load_model1(args.model1_ckpt, device=device)
    models_eval["Model 1 (ConvNeXtV2-Femto)"] = (m1, meta1)

    if args.resnet18_ckpt.exists():
        ckpt_r = load_checkpoint(args.resnet18_ckpt, map_location="cpu")
        mr = build_resnet18(num_classes=config.NUM_CLASSES, pretrained=False)
        mr.load_state_dict(ckpt_r["model_state_dict"], strict=True)
        mr.eval().to(device)
        models_eval["ResNet-18 Baseline"] = (mr, {"params": sum(p.numel() for p in mr.parameters()), "checkpoint": str(args.resnet18_ckpt)})

    m2, meta2 = load_model2(args.model2_ckpt, device=device)
    models_eval["Model 2 (Hybrid)"] = (m2, meta2)

    all_metrics: dict[str, dict[str, Any]] = {}
    all_logits: dict[str, np.ndarray] = {}
    y_true_ref: np.ndarray | None = None
    summary_rows: list[dict[str, Any]] = []

    for m_name, (model, meta) in models_eval.items():
        y_true, logits = collect_logits(model, loader, device=device, image_size=args.image_size)
        if y_true_ref is None:
            y_true_ref = y_true
        probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
        metrics = compute_classification_metrics(y_true, probs)
        lat_ms = measure_cpu_latency_ms(model, args.image_size, runs=5 if args.smoke else args.latency_runs)
        metrics["params"] = int(meta["params"])
        metrics["params_m"] = round(meta["params"] / 1e6, 3)
        metrics["cpu_latency_ms"] = lat_ms
        metrics["checkpoint"] = meta["checkpoint"]

        all_metrics[m_name] = metrics
        all_logits[m_name] = logits

        slug = m_name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "")
        save_json(metrics, metrics_dir / f"{slug}_{args.split}_metrics.json")
        save_per_class_csv(metrics, metrics_dir / f"{slug}_{args.split}_per_class.csv")
        plot_confusion_matrix(
            metrics["confusion_matrix"],
            config.CLASS_NAMES,
            f"{m_name} ({args.split})",
            metrics_dir / f"{slug}_{args.split}_confusion.png",
        )

        mod = metrics["per_class"]["ModerateDemented"]
        summary_rows.append(
            {
                "model": m_name,
                "split": args.split,
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"],
                "macro_ovr_auc": metrics["macro_ovr_auc"],
                "moderate_recall": mod["recall"],
                "moderate_ci95": f"[{mod['recall_ci95_low']:.3f}, {mod['recall_ci95_high']:.3f}]",
                "params_m": metrics["params_m"],
                "cpu_latency_ms": lat_ms,
            }
        )

    # Trivial logit-average ensemble between Model 1 and (ResNet-18 if present else Model 2)
    if "Model 1 (ConvNeXtV2-Femto)" in all_logits and "Model 2 (Hybrid)" in all_logits and y_true_ref is not None:
        ens_key = "Logit-Average (M1+ResNet18)" if "ResNet-18 Baseline" in all_logits else "Logit-Average (M1+M2)"
        other_key = "ResNet-18 Baseline" if "ResNet-18 Baseline" in all_logits else "Model 2 (Hybrid)"
        ens_logits = 0.5 * (all_logits["Model 1 (ConvNeXtV2-Femto)"] + all_logits[other_key])
        ens_probs = torch.softmax(torch.from_numpy(ens_logits), dim=1).numpy()
        ens_metrics = compute_classification_metrics(y_true_ref, ens_probs)
        ens_params = all_metrics["Model 1 (ConvNeXtV2-Femto)"]["params"] + all_metrics[other_key]["params"]
        ens_lat = round(all_metrics["Model 1 (ConvNeXtV2-Femto)"]["cpu_latency_ms"] + all_metrics[other_key]["cpu_latency_ms"], 2)
        ens_metrics["params"] = ens_params
        ens_metrics["params_m"] = round(ens_params / 1e6, 3)
        ens_metrics["cpu_latency_ms"] = ens_lat
        all_metrics[ens_key] = ens_metrics
        save_json(ens_metrics, metrics_dir / f"logit_average_{args.split}_metrics.json")
        mod = ens_metrics["per_class"]["ModerateDemented"]
        summary_rows.append(
            {
                "model": ens_key,
                "split": args.split,
                "accuracy": ens_metrics["accuracy"],
                "balanced_accuracy": ens_metrics["balanced_accuracy"],
                "macro_f1": ens_metrics["macro_f1"],
                "weighted_f1": ens_metrics["weighted_f1"],
                "macro_ovr_auc": ens_metrics["macro_ovr_auc"],
                "moderate_recall": mod["recall"],
                "moderate_ci95": f"[{mod['recall_ci95_low']:.3f}, {mod['recall_ci95_high']:.3f}]",
                "params_m": ens_metrics["params_m"],
                "cpu_latency_ms": ens_lat,
            }
        )

    csv_out = metrics_dir / f"comparison_{args.split}.csv"
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    save_json({"split": args.split, "summary": summary_rows, "models": all_metrics}, metrics_dir / f"evaluation_{args.split}.json")

    if not args.smoke:
        plot_roc_comparison(all_metrics, metrics_dir / f"roc_comparison_{args.split}.png", args.split)
        plot_per_class_f1_comparison(all_metrics, metrics_dir / f"per_class_f1_{args.split}.png", args.split)

    logger.info("=== Evaluation Summary (%s split, n=%d) ===", args.split, len(ds))
    for r in summary_rows:
        logger.info(
            "  %-28s | acc=%.4f | bal_acc=%.4f | macro_f1=%.4f | auc=%s | params=%.2fM | lat=%.1fms",
            r["model"],
            r["accuracy"],
            r["balanced_accuracy"],
            r["macro_f1"],
            f"{r['macro_ovr_auc']:.4f}" if r["macro_ovr_auc"] is not None else "N/A",
            r["params_m"],
            r["cpu_latency_ms"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
