"""Evaluation metrics, Wilson 95% confidence intervals, and diagnostic figures."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

import config


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Compute Wilson 95% binomial confidence interval for k successes out of n."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: list[str] | tuple[str, ...] = config.CLASS_NAMES,
) -> dict[str, Any]:
    """Compute full classification report including macro-F1, balanced acc, Wilson CIs, ROC/AUC."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = np.argmax(y_prob, axis=1)
    n_classes = len(class_names)
    labels = list(range(n_classes))

    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )

    macro_f1 = float(np.mean(f1))
    macro_prec = float(np.mean(prec))
    macro_rec = float(np.mean(rec))
    total_sup = max(1, int(np.sum(sup)))
    weighted_f1 = float(np.sum(f1 * sup) / total_sup)

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    per_class: dict[str, dict[str, Any]] = {}
    roc_data: dict[str, dict[str, Any]] = {}
    aucs: list[float] = []

    for i, name in enumerate(class_names):
        n_i = int(sup[i])
        tp_i = int(cm[i, i])
        ci_low, ci_high = wilson_ci(tp_i, n_i)

        y_bin = (y_true == i).astype(np.int64)
        if 0 < int(y_bin.sum()) < len(y_bin):
            fpr, tpr, _ = roc_curve(y_bin, y_prob[:, i])
            cls_auc = float(auc(fpr, tpr))
            aucs.append(cls_auc)
            roc_data[name] = {
                "fpr": [round(float(v), 5) for v in fpr],
                "tpr": [round(float(v), 5) for v in tpr],
                "auc": round(cls_auc, 5),
            }
        else:
            cls_auc = float("nan")
            roc_data[name] = {"fpr": [0.0, 1.0], "tpr": [0.0, 1.0], "auc": None}

        per_class[name] = {
            "support": n_i,
            "tp": tp_i,
            "precision": round(float(prec[i]), 5),
            "recall": round(float(rec[i]), 5),
            "recall_ci95_low": round(ci_low, 5),
            "recall_ci95_high": round(ci_high, 5),
            "f1": round(float(f1[i]), 5),
            "ovr_auc": round(cls_auc, 5) if not math.isnan(cls_auc) else None,
        }

    macro_auc = float(np.mean(aucs)) if aucs else None
    try:
        weighted_auc = float(
            roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted", labels=labels)
        )
    except ValueError:
        weighted_auc = None

    return {
        "n_samples": int(len(y_true)),
        "accuracy": round(acc, 5),
        "balanced_accuracy": round(bal_acc, 5),
        "macro_precision": round(macro_prec, 5),
        "macro_recall": round(macro_rec, 5),
        "macro_f1": round(macro_f1, 5),
        "weighted_f1": round(weighted_f1, 5),
        "macro_ovr_auc": round(macro_auc, 5) if macro_auc is not None else None,
        "weighted_ovr_auc": round(weighted_auc, 5) if weighted_auc is not None else None,
        "moderate_recall": per_class["ModerateDemented"]["recall"] if "ModerateDemented" in per_class else None,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": [[round(float(v), 4) for v in row] for row in cm_norm],
        "roc_curves": roc_data,
    }


def save_per_class_csv(metrics: dict[str, Any], out_path: Path) -> None:
    """Save clean per-class table with support and Wilson 95% CI."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "class",
                "support",
                "tp",
                "precision",
                "recall",
                "recall_ci95_low",
                "recall_ci95_high",
                "f1",
                "ovr_auc",
            ],
        )
        writer.writeheader()
        for cls_name, stats in metrics["per_class"].items():
            writer.writerow({"class": cls_name, **stats})


def plot_confusion_matrix(
    cm: list[list[int]] | np.ndarray,
    class_names: list[str] | tuple[str, ...],
    title: str,
    out_path: Path,
) -> None:
    """Save side-by-side raw counts and row-normalized confusion matrix figure."""
    cm_arr = np.asarray(cm, dtype=np.int64)
    cm_norm = cm_arr.astype(np.float64) / np.maximum(cm_arr.sum(axis=1, keepdims=True), 1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150)
    short_names = [c.replace("Demented", "") for c in class_names]

    for ax, data, sub, fmt in [
        (axes[0], cm_arr, "Counts", "d"),
        (axes[1], cm_norm, "Row-Normalized", ".2f"),
    ]:
        im = ax.imshow(data, cmap="Blues", vmin=0, vmax=1.0 if fmt == ".2f" else None)
        ax.set_xticks(range(len(short_names)))
        ax.set_yticks(range(len(short_names)))
        ax.set_xticklabels(short_names, rotation=20, ha="right", fontsize=9)
        ax.set_yticklabels(short_names, fontsize=9)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{title} ({sub})", fontsize=10)
        thresh = data.max() * 0.55 if data.size else 0.5
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                val = data[i, j]
                txt = f"{val:{fmt}}"
                ax.text(j, i, txt, ha="center", va="center", color="white" if val > thresh else "black", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_training_curves(history: list[dict[str, Any]], title: str, out_path: Path) -> None:
    """Save loss and validation macro-F1/balanced accuracy curves."""
    if not history:
        return
    epochs = [h["epoch"] for h in history]
    tr_loss = [h["train_loss"] for h in history]
    va_loss = [h["val_loss"] for h in history]
    va_f1 = [h["val_macro_f1"] for h in history]
    va_bal = [h["val_balanced_acc"] for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=150)
    axes[0].plot(epochs, tr_loss, marker="o", label="Train Loss", color="#4c78a8")
    axes[0].plot(epochs, va_loss, marker="s", label="Val Loss", color="#f58518")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, va_f1, marker="o", label="Val Macro-F1", color="#54a24b")
    axes[1].plot(epochs, va_bal, marker="s", label="Val Balanced Acc", color="#b279a2")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_title("Validation Macro-F1 & Balanced Acc")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
