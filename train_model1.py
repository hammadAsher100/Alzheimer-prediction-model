"""train_model1.py - Train ConvNeXt V2-Femto (Model 1 / Assignment 2) with --smoke, --overfit-batches, --ablate-imbalance, and --resume."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import config
from common.dataset import CachedMRIDataset, compute_class_weights, make_dataloader, make_subset_dataloader
from common.engine import evaluate_loader, make_warmup_cosine_scheduler, train_model
from common.metrics import plot_confusion_matrix, save_per_class_csv
from common.models.convnextv2 import build_convnextv2
from common.preprocess import preprocess_uint8_tensor
from common.utils import ensure_dirs, load_checkpoint, save_json, seed_everything, setup_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Model 1 (ConvNeXt V2-Femto).")
    parser.add_argument("--mode", choices=["finetune", "scratch"], default="finetune")
    parser.add_argument("--imbalance", choices=["plain", "class_weight", "sampler"], default=config.IMBALANCE_STRATEGY)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--warmup-epochs", type=float, default=None)
    parser.add_argument("--continue-from", type=Path, default=None, help="Continue training from checkpoint with fresh schedule.")
    parser.add_argument("--min-best-f1", type=float, default=None, help="Only overwrite best checkpoint above this val macro-F1.")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--image-size", type=int, default=config.IMAGE_SIZE)
    parser.add_argument("--patience", type=int, default=config.EARLY_STOP_PATIENCE)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--overfit-batches", type=int, default=0, help="Run N-batch overfit sanity check and exit.")
    parser.add_argument("--ablate-imbalance", action="store_true", help="Run 4-epoch val-only comparison of plain/class_weight/sampler.")
    return parser.parse_args()


def run_overfit_check(args: argparse.Namespace, logger) -> int:
    seed_everything(config.SEED)
    device = torch.device(config.DEVICE)
    train_ds = CachedMRIDataset("train", image_size=args.image_size, smoke=False)
    n_samples = min(len(train_ds), args.overfit_batches * args.batch_size)
    # Stratified sample or contiguous slice ensuring multiple classes
    rng = np.random.default_rng(config.SEED)
    idx = rng.choice(len(train_ds), size=n_samples, replace=False)
    loader = make_subset_dataloader(train_ds, idx.tolist(), batch_size=args.batch_size, is_train=True)

    model = build_convnextv2(
        variant=config.CONVNEXT_VARIANT,
        num_classes=config.NUM_CLASSES,
        drop_path_rate=0.0,
        pretrained=(args.mode == "finetune"),
        pretrained_tag=config.CONVNEXT_PRETRAINED_TAG,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.0)
    criterion = nn.CrossEntropyLoss()

    logger.info("Starting Model 1 %d-batch overfit sanity check (%d samples)...", args.overfit_batches, n_samples)
    t_epoch_times = []
    first_loss = None
    last_loss = None
    last_acc = 0.0

    for ep in range(1, 26):
        t0 = time.perf_counter()
        model.train()
        loss_sum = 0.0
        correct = 0
        total = 0
        for xb_u8, yb in loader:
            xb = preprocess_uint8_tensor(xb_u8.to(device), image_size=args.image_size)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP_NORM)
            optimizer.step()
            loss_sum += float(loss.item()) * yb.size(0)
            correct += int((logits.argmax(dim=1) == yb).sum().item())
            total += yb.size(0)
        dt = time.perf_counter() - t0
        t_epoch_times.append(dt)
        ep_loss = loss_sum / total
        ep_acc = correct / total
        if first_loss is None:
            first_loss = ep_loss
        last_loss = ep_loss
        last_acc = ep_acc
        if ep in (1, 5, 10, 15, 20, 25) or ep_acc >= 0.999:
            logger.info("  Overfit epoch %02d | %.2fs | loss=%.5f | acc=%.4f", ep, dt, ep_loss, ep_acc)
        if ep >= 8 and ep_acc >= 0.999:
            break

    sec_per_batch = float(np.mean(t_epoch_times)) / max(1, len(loader))
    est_full_epoch_sec = sec_per_batch * (4570.0 / args.batch_size)
    logger.info(
        "Model 1 overfit result: loss %.5f -> %.5f | acc=%.4f | est full train epoch=%.1fs",
        first_loss,
        last_loss,
        last_acc,
        est_full_epoch_sec,
    )
    assert last_loss < first_loss and last_acc >= 0.95, (
        f"Model 1 failed overfit sanity check: loss {first_loss} -> {last_loss}, acc={last_acc}"
    )
    return 0


def build_criterion_and_loader(
    train_ds: CachedMRIDataset,
    strategy: str,
    batch_size: int,
    label_smoothing: float,
) -> tuple[torch.utils.data.DataLoader, nn.Module]:
    if strategy == "plain":
        loader = make_dataloader(train_ds, batch_size=batch_size, is_train=True, use_weighted_sampler=False)
        criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    elif strategy == "class_weight":
        loader = make_dataloader(train_ds, batch_size=batch_size, is_train=True, use_weighted_sampler=False)
        weights = compute_class_weights(train_ds.labels, config.NUM_CLASSES)
        criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=label_smoothing)
    elif strategy == "sampler":
        loader = make_dataloader(
            train_ds,
            batch_size=batch_size,
            is_train=True,
            use_weighted_sampler=True,
            labels_for_sampler=train_ds.labels,
        )
        criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    else:
        raise ValueError(f"Unknown imbalance strategy: {strategy}")
    return loader, criterion


def run_imbalance_ablation(args: argparse.Namespace, logger) -> int:
    device = torch.device(config.DEVICE)
    train_ds = CachedMRIDataset("train", image_size=args.image_size, smoke=False)
    val_ds = CachedMRIDataset("val", image_size=args.image_size, smoke=False)
    val_loader = make_dataloader(val_ds, batch_size=args.batch_size, is_train=False)

    ablation_epochs = 4
    lr = args.lr or config.MODEL1_FINETUNE_LR
    strategies = [("a_plain_ce", "plain"), ("b_class_weight_ce", "class_weight"), ("c_weighted_sampler", "sampler")]
    results: list[dict] = []

    ablation_dir = config.OUTPUT_DIR / "imbalance_ablation"
    ablation_dir.mkdir(parents=True, exist_ok=True)

    for label_name, strategy in strategies:
        seed_everything(config.SEED)
        logger.info("=== Imbalance ablation: %s (%d epochs, seed=%d) ===", label_name, ablation_epochs, config.SEED)
        train_loader, criterion = build_criterion_and_loader(
            train_ds, strategy=strategy, batch_size=args.batch_size, label_smoothing=config.LABEL_SMOOTHING
        )
        criterion = criterion.to(device)
        model = build_convnextv2(
            variant=config.CONVNEXT_VARIANT,
            num_classes=config.NUM_CLASSES,
            drop_path_rate=config.DROP_PATH_RATE,
            pretrained=True,
            pretrained_tag=config.CONVNEXT_PRETRAINED_TAG,
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=config.WEIGHT_DECAY)
        scheduler = make_warmup_cosine_scheduler(
            optimizer,
            total_steps=ablation_epochs * len(train_loader),
            warmup_steps=len(train_loader),
        )

        best_ckpt = ablation_dir / f"{label_name}_best.pt"
        last_ckpt = ablation_dir / f"{label_name}_last.pt"
        hist_csv = ablation_dir / f"{label_name}_history.csv"

        summary = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            criterion=criterion,
            epochs=ablation_epochs,
            device=device,
            best_ckpt_path=best_ckpt,
            last_ckpt_path=last_ckpt,
            history_csv_path=hist_csv,
            curves_png_path=None,
            runtime_cfg=config.get_runtime_config(imbalance_strategy=strategy, ablation=label_name),
            logger=logger,
            image_size=args.image_size,
            resume=False,
            patience=0,
            title=f"Ablation {label_name}",
        )

        # Evaluate best checkpoint on val
        ckpt = load_checkpoint(best_ckpt, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        val_loss, val_metrics, _, _ = evaluate_loader(
            model, val_loader, nn.CrossEntropyLoss(), device, image_size=args.image_size
        )
        mod_stats = val_metrics["per_class"]["ModerateDemented"]
        results.append(
            {
                "variant": label_name,
                "strategy": strategy,
                "best_epoch": summary["best_epoch"],
                "mean_sec_per_epoch": summary["mean_sec_per_epoch"],
                "val_loss": round(val_loss, 5),
                "val_accuracy": val_metrics["accuracy"],
                "val_balanced_acc": val_metrics["balanced_accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "val_moderate_recall": mod_stats["recall"],
                "val_moderate_tp": mod_stats["tp"],
                "val_moderate_support": mod_stats["support"],
            }
        )

    csv_path = config.OUTPUT_DIR / "imbalance_ablation.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    save_json({"epochs": ablation_epochs, "seed": config.SEED, "results": results}, config.OUTPUT_DIR / "imbalance_ablation.json")

    logger.info("=== Imbalance Ablation Summary (val-only, %d epochs) ===", ablation_epochs)
    for r in results:
        logger.info(
            "  %-20s | macro_f1=%.4f | bal_acc=%.4f | mod_rec=%.4f (%d/%d) | sec/ep=%.1f",
            r["variant"],
            r["val_macro_f1"],
            r["val_balanced_acc"],
            r["val_moderate_recall"],
            r["val_moderate_tp"],
            r["val_moderate_support"],
            r["mean_sec_per_epoch"],
        )
    return 0


def main() -> int:
    args = parse_args()
    ensure_dirs()
    seed_everything(config.SEED)

    log_name = "model1_smoke.log" if args.smoke else (
        "model1_ablate.log" if args.ablate_imbalance else f"model1_{args.mode}.log"
    )
    logger = setup_logger("train_model1", config.LOG_DIR / log_name)
    logger.info("PyTorch %s | Device: %s | ImageSize: %d | NumWorkers: %d",
                torch.__version__, config.DEVICE, args.image_size, config.NUM_WORKERS)

    if args.overfit_batches > 0:
        return run_overfit_check(args, logger)
    if args.ablate_imbalance:
        return run_imbalance_ablation(args, logger)

    device = torch.device(config.DEVICE)
    train_ds = CachedMRIDataset("train", image_size=args.image_size, smoke=args.smoke)
    val_ds = CachedMRIDataset("val", image_size=args.image_size, smoke=args.smoke)
    test_ds = CachedMRIDataset("test", image_size=args.image_size, smoke=args.smoke)

    train_loader, criterion = build_criterion_and_loader(
        train_ds, strategy=args.imbalance, batch_size=args.batch_size, label_smoothing=config.LABEL_SMOOTHING
    )
    criterion = criterion.to(device)
    val_loader = make_dataloader(val_ds, batch_size=args.batch_size, is_train=False)
    test_loader = make_dataloader(test_ds, batch_size=args.batch_size, is_train=False)

    is_finetune = args.mode == "finetune"
    epochs = args.epochs or (1 if args.smoke else (config.MODEL1_FINETUNE_EPOCHS if is_finetune else config.MODEL1_SCRATCH_EPOCHS))
    lr = args.lr or (config.MODEL1_FINETUNE_LR if is_finetune else config.MODEL1_SCRATCH_LR)

    model = build_convnextv2(
        variant=config.CONVNEXT_VARIANT,
        num_classes=config.NUM_CLASSES,
        drop_path_rate=config.DROP_PATH_RATE,
        pretrained=is_finetune,
        pretrained_tag=config.CONVNEXT_PRETRAINED_TAG,
    ).to(device)

    warmup_epochs = args.warmup_epochs if args.warmup_epochs is not None else float(min(config.WARMUP_EPOCHS, max(0, epochs - 1)))
    min_lr_ratio = max(1e-4, min(1.0, args.min_lr / lr))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=config.WEIGHT_DECAY)
    scheduler = make_warmup_cosine_scheduler(
        optimizer,
        total_steps=epochs * len(train_loader),
        warmup_steps=int(round(warmup_epochs * len(train_loader))),
        min_lr_ratio=min_lr_ratio,
    )

    if args.smoke:
        best_ckpt = config.OUTPUT_DIR / "smoke_model1_best.pt"
        last_ckpt = config.OUTPUT_DIR / "smoke_model1_last.pt"
        hist_csv = config.OUTPUT_DIR / "smoke_model1_history.csv"
        curves_png = None
    elif is_finetune:
        best_ckpt = config.MODEL1_BEST_CKPT
        last_ckpt = config.MODEL1_LAST_CKPT
        hist_csv = config.OUTPUT_DIR / "model1_history.csv"
        curves_png = config.OUTPUT_DIR / "model1_curves.png"
    else:
        best_ckpt = config.MODEL1_SCRATCH_BEST_CKPT
        last_ckpt = config.MODEL1_SCRATCH_LAST_CKPT
        hist_csv = config.OUTPUT_DIR / "model1_scratch_history.csv"
        curves_png = config.OUTPUT_DIR / "model1_scratch_curves.png"

    runtime_cfg = config.get_runtime_config(
        model_name="convnextv2_femto",
        mode=args.mode,
        imbalance_strategy=args.imbalance,
        image_size=args.image_size,
        epochs=epochs,
        lr=lr,
    )

    summary = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        epochs=epochs,
        device=device,
        best_ckpt_path=best_ckpt,
        last_ckpt_path=last_ckpt,
        history_csv_path=hist_csv,
        curves_png_path=curves_png,
        runtime_cfg=runtime_cfg,
        logger=logger,
        image_size=args.image_size,
        resume=args.resume,
        continue_from_ckpt=args.continue_from,
        min_best_val_f1=args.min_best_f1,
        patience=0 if args.smoke else args.patience,
        title=f"Model 1 (ConvNeXt V2-Femto, {args.mode})",
    )

    if not args.smoke:
        ckpt = load_checkpoint(best_ckpt, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        val_loss, val_metrics, _, _ = evaluate_loader(model, val_loader, nn.CrossEntropyLoss(), device, args.image_size)
        test_loss, test_metrics, _, _ = evaluate_loader(model, test_loader, nn.CrossEntropyLoss(), device, args.image_size)

        prefix = "model1" if is_finetune else "model1_scratch"
        save_per_class_csv(val_metrics, config.OUTPUT_DIR / f"{prefix}_val_per_class.csv")
        save_per_class_csv(test_metrics, config.OUTPUT_DIR / f"{prefix}_test_per_class.csv")
        plot_confusion_matrix(
            test_metrics["confusion_matrix"],
            config.CLASS_NAMES,
            f"Model 1 ({args.mode}) Test",
            config.OUTPUT_DIR / f"{prefix}_confusion.png",
        )
        save_json(
            {
                "mode": args.mode,
                "imbalance_strategy": args.imbalance,
                "training": summary,
                "val": {"loss": round(val_loss, 5), **val_metrics},
                "test": {"loss": round(test_loss, 5), **test_metrics},
            },
            config.OUTPUT_DIR / f"{prefix}_metrics.json",
        )
        logger.info(
            "Model 1 (%s) DONE | val_macro_f1=%.4f | test_acc=%.4f test_macro_f1=%.4f test_bal_acc=%.4f",
            args.mode,
            val_metrics["macro_f1"],
            test_metrics["accuracy"],
            test_metrics["macro_f1"],
            test_metrics["balanced_accuracy"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
