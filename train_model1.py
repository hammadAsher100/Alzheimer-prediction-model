"""train_model1.py - Train Model 1 (ConvNeXt V2) with --tag, --variant, LLRD, EMA, mixup, --val-only, and --resume."""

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
from common.models.convnextv2 import build_convnextv2, build_convnextv2_llrd_param_groups
from common.preprocess import BatchedTrainAugment, image_size_tag, parse_image_size, preprocess_uint8_tensor
from common.utils import ensure_dirs, load_checkpoint, save_json, seed_everything, setup_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Model 1 (ConvNeXt V2).")
    parser.add_argument("--tag", type=str, default="v1", help="Run tag ('v1' or 'v2').")
    parser.add_argument("--variant", choices=["atto", "femto", "pico", "nano"], default=config.CONVNEXT_VARIANT)
    parser.add_argument("--mode", choices=["finetune", "scratch"], default="finetune")
    parser.add_argument("--imbalance", choices=["plain", "class_weight", "sampler"], default=config.IMBALANCE_STRATEGY)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--head-lr", type=float, default=None, help="Optional higher LR for head when using --llrd.")
    parser.add_argument("--llrd", type=float, default=0.0, help="Layer-wise LR decay (e.g. 0.75; 0 disables).")
    parser.add_argument("--ema", type=float, default=0.0, help="EMA decay (e.g. 0.999; 0 disables).")
    parser.add_argument("--mixup", type=float, default=0.0, help="Mixup alpha (e.g. 0.2; 0 disables).")
    parser.add_argument("--erasing", type=float, default=0.0, help="Random erasing probability on train.")
    parser.add_argument("--strong-aug", action="store_true", help="Enable stronger affine jitter + erasing.")
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--warmup-epochs", type=float, default=None)
    parser.add_argument("--continue-from", type=Path, default=None)
    parser.add_argument("--min-best-f1", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--image-size", type=str, default=str(config.IMAGE_SIZE))
    parser.add_argument("--patience", type=int, default=config.EARLY_STOP_PATIENCE)
    parser.add_argument("--val-only", action="store_true", help="Evaluate val only (never touch test during sweeps).")
    parser.add_argument("--out-prefix", type=str, default=None, help="Optional custom output file prefix under outputs/.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--overfit-batches", type=int, default=0)
    parser.add_argument("--ablate-imbalance", action="store_true")
    return parser.parse_args()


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


def run_overfit_check(args: argparse.Namespace, logger) -> int:
    seed_everything(config.SEED)
    device = torch.device(config.DEVICE)
    img_hw = parse_image_size(args.image_size)
    train_ds = CachedMRIDataset("train", image_size=img_hw, smoke=False)
    n_samples = min(len(train_ds), args.overfit_batches * args.batch_size)
    rng = np.random.default_rng(config.SEED)
    idx = rng.choice(len(train_ds), size=n_samples, replace=False)
    loader = make_subset_dataloader(train_ds, idx.tolist(), batch_size=args.batch_size, is_train=True)

    tag_pretrained = f"convnextv2_{args.variant}.fcmae_ft_in1k"
    model = build_convnextv2(
        variant=args.variant,
        num_classes=config.NUM_CLASSES,
        drop_path_rate=0.0,
        pretrained=(args.mode == "finetune"),
        pretrained_tag=tag_pretrained,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.0)
    criterion = nn.CrossEntropyLoss()

    logger.info("Starting Model 1 (%s) %d-batch overfit check...", args.variant, args.overfit_batches)
    t_epoch_times = []
    first_loss = None
    last_loss = None
    last_acc = 0.0

    for ep in range(1, 26):
        t0 = time.perf_counter()
        model.train()
        loss_sum, correct, total = 0.0, 0, 0
        for xb_u8, yb in loader:
            xb = preprocess_uint8_tensor(xb_u8.to(device), image_size=img_hw)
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
        last_loss, last_acc = ep_loss, ep_acc
        if ep in (1, 5, 10, 15, 20, 25) or ep_acc >= 0.999:
            logger.info("  Overfit epoch %02d | %.2fs | loss=%.5f | acc=%.4f", ep, dt, ep_loss, ep_acc)
        if ep >= 8 and ep_acc >= 0.999:
            break

    sec_per_batch = float(np.mean(t_epoch_times)) / max(1, len(loader))
    est_full = sec_per_batch * (4570.0 / args.batch_size)
    logger.info("Model 1 overfit: loss %.5f -> %.5f | acc=%.4f | est epoch=%.1fs", first_loss, last_loss, last_acc, est_full)
    assert last_loss < first_loss and last_acc >= 0.95
    return 0


def run_imbalance_ablation(args: argparse.Namespace, logger) -> int:
    device = torch.device(config.DEVICE)
    img_hw = parse_image_size(args.image_size)
    train_ds = CachedMRIDataset("train", image_size=img_hw, smoke=False)
    val_ds = CachedMRIDataset("val", image_size=img_hw, smoke=False)
    val_loader = make_dataloader(val_ds, batch_size=args.batch_size, is_train=False)

    ablation_epochs = 4
    lr = args.lr or config.MODEL1_FINETUNE_LR
    strategies = [("a_plain_ce", "plain"), ("b_class_weight_ce", "class_weight"), ("c_weighted_sampler", "sampler")]
    results: list[dict] = []

    ablation_dir = config.OUTPUT_DIR / "imbalance_ablation"
    ablation_dir.mkdir(parents=True, exist_ok=True)

    for label_name, strategy in strategies:
        seed_everything(config.SEED)
        train_loader, criterion = build_criterion_and_loader(
            train_ds, strategy=strategy, batch_size=args.batch_size, label_smoothing=config.LABEL_SMOOTHING
        )
        criterion = criterion.to(device)
        model = build_convnextv2(
            variant=args.variant,
            num_classes=config.NUM_CLASSES,
            drop_path_rate=config.DROP_PATH_RATE,
            pretrained=True,
            pretrained_tag=f"convnextv2_{args.variant}.fcmae_ft_in1k",
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=config.WEIGHT_DECAY)
        scheduler = make_warmup_cosine_scheduler(
            optimizer, total_steps=ablation_epochs * len(train_loader), warmup_steps=len(train_loader)
        )
        best_ckpt = ablation_dir / f"{label_name}_best.pt"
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
            last_ckpt_path=ablation_dir / f"{label_name}_last.pt",
            history_csv_path=ablation_dir / f"{label_name}_history.csv",
            curves_png_path=None,
            runtime_cfg=config.get_runtime_config(imbalance_strategy=strategy, ablation=label_name),
            logger=logger,
            image_size=img_hw,
            patience=0,
            title=f"Ablation {label_name}",
        )
        ckpt = load_checkpoint(best_ckpt, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        val_loss, val_metrics, _, _ = evaluate_loader(model, val_loader, nn.CrossEntropyLoss(), device, image_size=img_hw)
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

    with open(config.OUTPUT_DIR / "imbalance_ablation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    save_json({"epochs": ablation_epochs, "seed": config.SEED, "results": results}, config.OUTPUT_DIR / "imbalance_ablation.json")
    return 0


def main() -> int:
    args = parse_args()
    ensure_dirs()
    seed_everything(config.SEED)

    img_hw = parse_image_size(args.image_size)
    sz_tag = image_size_tag(img_hw)
    tag_sfx = f"_{args.tag}" if args.tag != "v1" else ""
    prefix = args.out_prefix or (
        f"smoke_model1{tag_sfx}" if args.smoke else (f"model1{tag_sfx}" if args.mode == "finetune" else f"model1{tag_sfx}_scratch")
    )

    log_name = f"{Path(prefix).name}.log"
    logger = setup_logger("train_model1", config.LOG_DIR / log_name)
    logger.info(
        "PyTorch %s | Device=%s | Variant=%s | Size=%s | Tag=%s | LLRD=%.2f | EMA=%.4f | Mixup=%.2f",
        torch.__version__, config.DEVICE, args.variant, sz_tag, args.tag, args.llrd, args.ema, args.mixup,
    )

    if args.overfit_batches > 0:
        return run_overfit_check(args, logger)
    if args.ablate_imbalance:
        return run_imbalance_ablation(args, logger)

    device = torch.device(config.DEVICE)
    train_ds = CachedMRIDataset("train", image_size=img_hw, smoke=args.smoke)
    val_ds = CachedMRIDataset("val", image_size=img_hw, smoke=args.smoke)
    train_loader, criterion = build_criterion_and_loader(
        train_ds, strategy=args.imbalance, batch_size=args.batch_size, label_smoothing=config.LABEL_SMOOTHING
    )
    criterion = criterion.to(device)
    val_loader = make_dataloader(val_ds, batch_size=args.batch_size, is_train=False)

    is_finetune = args.mode == "finetune"
    epochs = args.epochs or (1 if args.smoke else (config.MODEL1_FINETUNE_EPOCHS if is_finetune else config.MODEL1_SCRATCH_EPOCHS))
    lr = args.lr or (config.MODEL1_FINETUNE_LR if is_finetune else config.MODEL1_SCRATCH_LR)
    pretrained_tag = f"convnextv2_{args.variant}.fcmae_ft_in1k"

    model = build_convnextv2(
        variant=args.variant,
        num_classes=config.NUM_CLASSES,
        drop_path_rate=config.DROP_PATH_RATE,
        pretrained=is_finetune,
        pretrained_tag=pretrained_tag,
    ).to(device)

    if args.llrd > 0.0:
        head_lr = args.head_lr or (lr * 3.0)
        param_groups = build_convnextv2_llrd_param_groups(
            model, base_lr=lr, head_lr=head_lr, layer_decay=args.llrd, weight_decay=config.WEIGHT_DECAY
        )
        optimizer = torch.optim.AdamW(param_groups)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=config.WEIGHT_DECAY)

    warmup_epochs = args.warmup_epochs if args.warmup_epochs is not None else float(min(config.WARMUP_EPOCHS, max(0, epochs - 1)))
    min_lr_ratio = max(1e-4, min(1.0, args.min_lr / lr))
    scheduler = make_warmup_cosine_scheduler(
        optimizer,
        total_steps=epochs * len(train_loader),
        warmup_steps=int(round(warmup_epochs * len(train_loader))),
        min_lr_ratio=min_lr_ratio,
    )

    if args.strong_aug:
        augmentor = BatchedTrainAugment(
            max_degrees=20.0,
            max_translate=0.10,
            scale_range=(0.80, 1.20),
            brightness_contrast=0.25,
            noise_std_max=0.04,
            hflip_prob=0.5,
            random_erasing_prob=args.erasing if args.erasing > 0 else 0.25,
        ).to(device)
    else:
        augmentor = BatchedTrainAugment(random_erasing_prob=args.erasing).to(device)

    best_ckpt = config.OUTPUT_DIR / f"{prefix}_best.pt"
    last_ckpt = config.OUTPUT_DIR / f"{prefix}_last.pt"
    hist_csv = config.OUTPUT_DIR / f"{prefix}_history.csv"
    curves_png = None if args.smoke else (config.OUTPUT_DIR / f"{prefix}_curves.png")
    best_ckpt.parent.mkdir(parents=True, exist_ok=True)

    runtime_cfg = config.get_runtime_config(
        model_name=f"convnextv2_{args.variant}",
        convnext_variant=args.variant,
        convnext_pretrained_tag=pretrained_tag,
        tag=args.tag,
        mode=args.mode,
        imbalance_strategy=args.imbalance,
        image_size=list(img_hw),
        epochs=epochs,
        lr=lr,
        llrd=args.llrd,
        ema=args.ema,
        mixup=args.mixup,
        strong_aug=args.strong_aug,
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
        image_size=img_hw,
        resume=args.resume,
        continue_from_ckpt=args.continue_from,
        min_best_val_f1=args.min_best_f1,
        patience=0 if args.smoke else args.patience,
        augmentor=augmentor,
        ema_decay=args.ema,
        mixup_alpha=args.mixup,
        title=f"Model 1 ({args.variant}, {sz_tag}, {args.tag})",
    )

    if not args.smoke:
        ckpt = load_checkpoint(best_ckpt, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        val_loss, val_metrics, _, _ = evaluate_loader(model, val_loader, nn.CrossEntropyLoss(), device, img_hw)
        save_per_class_csv(val_metrics, config.OUTPUT_DIR / f"{prefix}_val_per_class.csv")

        payload = {
            "tag": args.tag,
            "variant": args.variant,
            "mode": args.mode,
            "image_size": list(img_hw),
            "imbalance_strategy": args.imbalance,
            "training": summary,
            "val": {"loss": round(val_loss, 5), **val_metrics},
        }

        if not args.val_only:
            test_ds = CachedMRIDataset("test", image_size=img_hw, smoke=False)
            test_loader = make_dataloader(test_ds, batch_size=args.batch_size, is_train=False)
            test_loss, test_metrics, _, _ = evaluate_loader(model, test_loader, nn.CrossEntropyLoss(), device, img_hw)
            save_per_class_csv(test_metrics, config.OUTPUT_DIR / f"{prefix}_test_per_class.csv")
            plot_confusion_matrix(
                test_metrics["confusion_matrix"],
                config.CLASS_NAMES,
                f"Model 1 ({args.tag}) Test",
                config.OUTPUT_DIR / f"{prefix}_confusion.png",
            )
            payload["test"] = {"loss": round(test_loss, 5), **test_metrics}
            logger.info(
                "Model 1 (%s) DONE | val_f1=%.4f | test_acc=%.4f test_f1=%.4f test_bal=%.4f",
                args.tag, val_metrics["macro_f1"], test_metrics["accuracy"], test_metrics["macro_f1"], test_metrics["balanced_accuracy"],
            )
        else:
            logger.info(
                "Model 1 probe (%s) DONE (val-only) | val_f1=%.5f | val_bal=%.5f | val_acc=%.5f | %.1fs",
                prefix, val_metrics["macro_f1"], val_metrics["balanced_accuracy"], val_metrics["accuracy"], summary["total_sec"],
            )

        save_json(payload, config.OUTPUT_DIR / f"{prefix}_metrics.json")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
