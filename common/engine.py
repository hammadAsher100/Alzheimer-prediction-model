"""Shared training & evaluation engine with per-epoch checkpointing, EMA, mixup, and --resume."""

from __future__ import annotations

import csv
import math
import random
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import config
from common.metrics import compute_classification_metrics, plot_training_curves
from common.preprocess import BatchedTrainAugment, ImageSizeType, parse_image_size, preprocess_uint8_tensor
from common.utils import load_checkpoint, save_checkpoint


def make_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.01,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Per-step linear warmup followed by cosine decay down to min_lr_ratio of initial LR."""
    warmup = min(warmup_steps, max(0, total_steps - 1))

    def lr_lambda(step_idx: int) -> float:
        if warmup > 0 and step_idx < warmup:
            return max(0.05, float(step_idx + 1) / float(warmup))
        denom = max(1, total_steps - warmup)
        progress = float(step_idx - warmup) / float(denom)
        progress = min(max(progress, 0.0), 1.0)
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


class ModelEMA:
    """Exponential Moving Average of model floating-point state."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().clone()
            for k, v in model.state_dict().items()
            if v.is_floating_point()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        sd = model.state_dict()
        d = self.decay
        for k, s_val in self.shadow.items():
            s_val.mul_(d).add_(sd[k].detach(), alpha=1.0 - d)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.clone() for k, v in self.shadow.items()}

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        for k, v in state.items():
            if k in self.shadow:
                self.shadow[k].copy_(v)

    def apply_to(self, model: nn.Module) -> dict[str, torch.Tensor]:
        """Swap EMA weights into model and return backup of raw weights."""
        raw = {k: v.detach().clone() for k, v in model.state_dict().items()}
        merged = dict(raw)
        merged.update(self.shadow)
        model.load_state_dict(merged, strict=True)
        return raw


def _mixup_batch(
    x: torch.Tensor,
    y: torch.Tensor,
    alpha: float,
    criterion: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    lam = float(np.random.beta(alpha, alpha)) if alpha > 0 else 1.0
    perm = torch.randperm(x.size(0), device=x.device)
    x_mix = lam * x + (1.0 - lam) * x[perm]
    return x_mix, y, y[perm], lam


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    image_size: ImageSizeType = config.IMAGE_SIZE,
) -> tuple[float, dict[str, Any], np.ndarray, np.ndarray]:
    """Strict eval() + no_grad() evaluation returning loss, metrics dict, y_true, y_prob."""
    img_hw = parse_image_size(image_size)
    model.eval()
    total_loss = 0.0
    total_items = 0
    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for x_uint8, y in loader:
        x = preprocess_uint8_tensor(x_uint8.to(device), image_size=img_hw)
        y = y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        bs = y.shape[0]
        total_loss += float(loss.item()) * bs
        total_items += bs
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        all_probs.append(probs)
        all_targets.append(y.cpu().numpy())

    avg_loss = total_loss / max(1, total_items)
    y_true = np.concatenate(all_targets, axis=0)
    y_prob = np.concatenate(all_probs, axis=0)
    metrics = compute_classification_metrics(y_true, y_prob)
    return avg_loss, metrics, y_true, y_prob


def save_history_csv(history: list[dict[str, Any]], out_path: Path) -> None:
    if not history:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(history[0].keys())
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    criterion: nn.Module,
    epochs: int,
    device: torch.device,
    best_ckpt_path: Path,
    last_ckpt_path: Path,
    history_csv_path: Path,
    curves_png_path: Path | None,
    runtime_cfg: dict[str, Any],
    logger,
    image_size: ImageSizeType = config.IMAGE_SIZE,
    resume: bool = False,
    continue_from_ckpt: Path | None = None,
    min_best_val_f1: float | None = None,
    patience: int = config.EARLY_STOP_PATIENCE,
    grad_clip_norm: float = config.GRAD_CLIP_NORM,
    augmentor: BatchedTrainAugment | None = None,
    aux_loss_fn: Callable[[nn.Module, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None = None,
    on_epoch_start: Callable[[int, nn.Module], None] | None = None,
    ema_decay: float = 0.0,
    mixup_alpha: float = 0.0,
    title: str = "Model",
) -> dict[str, Any]:
    """Train with per-epoch atomic checkpointing, optional EMA & mixup, and --resume."""
    img_hw = parse_image_size(image_size)
    if augmentor is None:
        augmentor = BatchedTrainAugment().to(device)

    ema: ModelEMA | None = ModelEMA(model, decay=ema_decay) if ema_decay > 0.0 else None

    start_epoch = 1
    end_epoch = epochs
    best_val_f1 = -1.0 if min_best_val_f1 is None else float(min_best_val_f1)
    best_epoch = 0
    epochs_no_improve = 0
    history: list[dict[str, Any]] = []

    if resume and last_ckpt_path.exists():
        ckpt = load_checkpoint(last_ckpt_path, map_location=device)
        raw_sd = ckpt.get("raw_model_state_dict") or ckpt["model_state_dict"]
        model.load_state_dict(raw_sd, strict=True)
        if ema is not None and ckpt.get("ema_state_dict") is not None:
            ema.load_state_dict(ckpt["ema_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_f1 = max(best_val_f1, float(ckpt.get("best_val_macro_f1", -1.0)))
        best_epoch = int(ckpt.get("best_epoch", 0))
        epochs_no_improve = int(ckpt.get("epochs_no_improve", 0))
        history = list(ckpt.get("history", []))
        if "rng" in ckpt:
            state = ckpt["rng"]
            torch.set_rng_state(state["torch"].cpu())
            random.setstate(state["python"])
            kind, keys, pos, has_gauss, cached = state["numpy"]
            np.random.set_state((kind, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))
            if state.get("cuda") and torch.cuda.is_available():
                torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])
            if state["sampler"] is not None:
                train_loader.sampler.generator.set_state(state["sampler"].cpu())
        else:
            logger.warning("Legacy checkpoint lacks RNG state. Resume is not bit-exact.")
        if continue_from_ckpt is not None:
            base_ep = int(load_checkpoint(continue_from_ckpt, map_location="cpu").get("epoch", 0))
            end_epoch = base_ep + epochs
        logger.info(
            "Resumed from %s at epoch %d/%d (best_val_macro_f1=%.5f at epoch %d).",
            last_ckpt_path.name,
            start_epoch,
            end_epoch,
            best_val_f1,
            best_epoch,
        )
    elif continue_from_ckpt is not None:
        ckpt = load_checkpoint(continue_from_ckpt, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        if ema is not None:
            ema = ModelEMA(model, decay=ema_decay)
        base_epoch = int(ckpt["epoch"])
        start_epoch = base_epoch + 1
        end_epoch = base_epoch + epochs
        best_val_f1 = max(best_val_f1, float(ckpt.get("best_val_macro_f1", -1.0)))
        best_epoch = int(ckpt.get("best_epoch", base_epoch))
        epochs_no_improve = 0
        history = list(ckpt.get("history", []))
        logger.info(
            "Continuing from %s (epoch %d) for %d more epochs (%d..%d) with fresh optimizer/schedule.",
            continue_from_ckpt.name,
            base_epoch,
            epochs,
            start_epoch,
            end_epoch,
        )

    epoch_times: list[float] = []

    for epoch in range(start_epoch, end_epoch + 1):
        t0 = time.perf_counter()
        model.train()
        if on_epoch_start is not None:
            on_epoch_start(epoch, model)

        train_loss_sum = 0.0
        train_correct = 0
        train_total = 0

        for x_uint8, y in train_loader:
            x_uint8 = x_uint8.to(device)
            y = y.to(device)
            x = augmentor(x_uint8)

            optimizer.zero_grad(set_to_none=True)
            if aux_loss_fn is not None:
                loss, logits = aux_loss_fn(model, x, y)
            elif mixup_alpha > 0.0:
                x_mix, y_a, y_b, lam = _mixup_batch(x, y, mixup_alpha, criterion)
                logits = model(x_mix)
                loss = lam * criterion(logits, y_a) + (1.0 - lam) * criterion(logits, y_b)
            else:
                logits = model(x)
                loss = criterion(logits, y)

            loss.backward()
            if grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()
            if ema is not None:
                ema.update(model)
            if scheduler is not None:
                scheduler.step()

            bs = y.shape[0]
            train_loss_sum += float(loss.item()) * bs
            train_correct += int((logits.argmax(dim=1) == y).sum().item())
            train_total += bs

        train_loss = train_loss_sum / max(1, train_total)
        train_acc = train_correct / max(1, train_total)

        raw_backup = ema.apply_to(model) if ema is not None else None
        val_loss, val_metrics, _, _ = evaluate_loader(
            model, val_loader, nn.CrossEntropyLoss(), device, image_size=img_hw
        )
        eval_state_dict = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if raw_backup is not None:
            model.load_state_dict(raw_backup, strict=True)

        dt = time.perf_counter() - t0
        epoch_times.append(dt)

        val_f1 = float(val_metrics["macro_f1"])
        val_acc = float(val_metrics["accuracy"])
        val_bal = float(val_metrics["balanced_accuracy"])
        mod_rec = float(val_metrics["moderate_recall"] or 0.0)
        cur_lr = float(optimizer.param_groups[-1]["lr"])

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "train_acc": round(train_acc, 5),
            "val_loss": round(val_loss, 5),
            "val_acc": round(val_acc, 5),
            "val_balanced_acc": round(val_bal, 5),
            "val_macro_f1": round(val_f1, 5),
            "val_moderate_recall": round(mod_rec, 5),
            "lr": round(cur_lr, 8),
            "sec": round(dt, 2),
        }
        history.append(row)
        save_history_csv(history, history_csv_path)

        improved = val_f1 > best_val_f1
        if improved:
            best_val_f1 = val_f1
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        sampler_rng = getattr(train_loader.sampler, "generator", None)
        kind, keys, pos, has_gauss, cached = np.random.get_state()
        ckpt_payload = {
            "rng": {
                "torch": torch.get_rng_state(), "python": random.getstate(),
                "numpy": (kind, keys.tolist(), pos, has_gauss, cached),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "sampler": sampler_rng.get_state() if sampler_rng is not None else None,
            },
            "validation": val_metrics,
            "epoch": epoch,
            "model_state_dict": eval_state_dict,
            "raw_model_state_dict": {k: v.detach().clone() for k, v in model.state_dict().items()} if ema is not None else None,
            "ema_state_dict": ema.state_dict() if ema is not None else None,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "best_val_macro_f1": best_val_f1,
            "best_epoch": best_epoch,
            "epochs_no_improve": epochs_no_improve,
            "history": history,
            "config": runtime_cfg,
        }
        save_checkpoint(ckpt_payload, last_ckpt_path)
        if improved:
            save_checkpoint(ckpt_payload, best_ckpt_path)

        logger.info(
            "Epoch %02d/%02d | %.1fs | tr_loss=%.4f tr_acc=%.3f | val_loss=%.4f val_f1=%.4f "
            "val_bal=%.4f mod_rec=%.3f%s",
            epoch,
            end_epoch,
            dt,
            train_loss,
            train_acc,
            val_loss,
            val_f1,
            val_bal,
            mod_rec,
            " [BEST]" if improved else "",
        )

        if curves_png_path is not None:
            plot_training_curves(history, title=title, out_path=curves_png_path)

        if patience > 0 and epochs_no_improve >= patience:
            logger.info("Early stopping triggered after %d epochs without val macro-F1 improvement.", patience)
            break

    mean_sec = float(np.mean(epoch_times)) if epoch_times else 0.0
    return {
        "best_val_macro_f1": round(best_val_f1, 5),
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "mean_sec_per_epoch": round(mean_sec, 2),
        "total_sec": round(float(np.sum(epoch_times)), 2),
        "history": history,
    }
