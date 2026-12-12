"""train_resnet18_baseline.py - Train ResNet-18 baseline with --smoke, --overfit-batches, and --resume."""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.nn as nn

import config
from common.dataset import CachedMRIDataset, compute_class_weights, make_dataloader, make_subset_dataloader
from common.engine import evaluate_loader, make_warmup_cosine_scheduler, train_model
from common.metrics import plot_confusion_matrix, save_per_class_csv
from common.models.resnet18 import build_resnet18
from common.preprocess import preprocess_uint8_tensor
from common.utils import ensure_dirs, load_checkpoint, save_json, seed_everything, setup_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ResNet-18 established baseline.")
    parser.add_argument("--imbalance", choices=["plain", "class_weight", "sampler"], default=config.IMBALANCE_STRATEGY)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=config.RESNET18_LR)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--image-size", type=int, default=config.IMAGE_SIZE)
    parser.add_argument("--patience", type=int, default=config.EARLY_STOP_PATIENCE)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--overfit-batches", type=int, default=0)
    return parser.parse_args()


def run_overfit_check(args: argparse.Namespace, logger) -> int:
    seed_everything(config.SEED)
    device = torch.device(config.DEVICE)
    train_ds = CachedMRIDataset("train", image_size=args.image_size, smoke=False)
    n_samples = min(len(train_ds), args.overfit_batches * args.batch_size)
    rng = np.random.default_rng(config.SEED)
    idx = rng.choice(len(train_ds), size=n_samples, replace=False)
    loader = make_subset_dataloader(train_ds, idx.tolist(), batch_size=args.batch_size, is_train=True)

    model = build_resnet18(num_classes=config.NUM_CLASSES, pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.0)
    criterion = nn.CrossEntropyLoss()

    logger.info("Starting ResNet-18 %d-batch overfit sanity check (%d samples)...", args.overfit_batches, n_samples)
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
        "ResNet-18 overfit result: loss %.5f -> %.5f | acc=%.4f | est full train epoch=%.1fs",
        first_loss,
        last_loss,
        last_acc,
        est_full_epoch_sec,
    )
    assert last_loss < first_loss and last_acc >= 0.95, (
        f"ResNet-18 failed overfit sanity check: loss {first_loss} -> {last_loss}, acc={last_acc}"
    )
    return 0


def main() -> int:
    args = parse_args()
    ensure_dirs()
    seed_everything(config.SEED)
    logger = setup_logger(
        "train_resnet18_baseline",
        config.LOG_DIR / ("resnet18_smoke.log" if args.smoke else "resnet18.log"),
    )

    if args.overfit_batches > 0:
        return run_overfit_check(args, logger)

    device = torch.device(config.DEVICE)
    train_ds = CachedMRIDataset("train", image_size=args.image_size, smoke=args.smoke)
    val_ds = CachedMRIDataset("val", image_size=args.image_size, smoke=args.smoke)
    test_ds = CachedMRIDataset("test", image_size=args.image_size, smoke=args.smoke)

    if args.imbalance == "class_weight":
        train_loader = make_dataloader(train_ds, batch_size=args.batch_size, is_train=True)
        weights = compute_class_weights(train_ds.labels, config.NUM_CLASSES).to(device)
        criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=config.LABEL_SMOOTHING)
    elif args.imbalance == "sampler":
        train_loader = make_dataloader(
            train_ds, batch_size=args.batch_size, is_train=True, use_weighted_sampler=True, labels_for_sampler=train_ds.labels
        )
        criterion = nn.CrossEntropyLoss(label_smoothing=config.LABEL_SMOOTHING)
    else:
        train_loader = make_dataloader(train_ds, batch_size=args.batch_size, is_train=True)
        criterion = nn.CrossEntropyLoss(label_smoothing=config.LABEL_SMOOTHING)

    val_loader = make_dataloader(val_ds, batch_size=args.batch_size, is_train=False)
    test_loader = make_dataloader(test_ds, batch_size=args.batch_size, is_train=False)

    epochs = args.epochs or (1 if args.smoke else config.RESNET18_EPOCHS)
    model = build_resnet18(num_classes=config.NUM_CLASSES, pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=config.WEIGHT_DECAY)
    scheduler = make_warmup_cosine_scheduler(
        optimizer,
        total_steps=epochs * len(train_loader),
        warmup_steps=min(config.WARMUP_EPOCHS, max(0, epochs - 1)) * len(train_loader),
    )

    best_ckpt = config.OUTPUT_DIR / ("smoke_resnet18_best.pt" if args.smoke else "resnet18_best.pt")
    last_ckpt = config.OUTPUT_DIR / ("smoke_resnet18_last.pt" if args.smoke else "resnet18_last.pt")
    hist_csv = config.OUTPUT_DIR / ("smoke_resnet18_history.csv" if args.smoke else "resnet18_history.csv")
    curves_png = None if args.smoke else (config.OUTPUT_DIR / "resnet18_curves.png")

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
        runtime_cfg=config.get_runtime_config(
            model_name="resnet18", imbalance_strategy=args.imbalance, image_size=args.image_size, epochs=epochs, lr=args.lr
        ),
        logger=logger,
        image_size=args.image_size,
        resume=args.resume,
        patience=0 if args.smoke else args.patience,
        title="Baseline (ResNet-18)",
    )

    if not args.smoke:
        ckpt = load_checkpoint(best_ckpt, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        val_loss, val_metrics, _, _ = evaluate_loader(model, val_loader, nn.CrossEntropyLoss(), device, args.image_size)
        test_loss, test_metrics, _, _ = evaluate_loader(model, test_loader, nn.CrossEntropyLoss(), device, args.image_size)
        save_per_class_csv(val_metrics, config.OUTPUT_DIR / "resnet18_val_per_class.csv")
        save_per_class_csv(test_metrics, config.OUTPUT_DIR / "resnet18_test_per_class.csv")
        plot_confusion_matrix(
            test_metrics["confusion_matrix"], config.CLASS_NAMES, "ResNet-18 Test", config.OUTPUT_DIR / "resnet18_confusion.png"
        )
        save_json(
            {
                "imbalance_strategy": args.imbalance,
                "training": summary,
                "val": {"loss": round(val_loss, 5), **val_metrics},
                "test": {"loss": round(test_loss, 5), **test_metrics},
            },
            config.OUTPUT_DIR / "resnet18_metrics.json",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
