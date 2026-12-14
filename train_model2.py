"""train_model2.py - Train Hybrid Model 2 (ConvNeXt V2-Femto + ResNet-18 SE-gated fusion) in 2 stages."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import config
from common.dataset import CachedMRIDataset, compute_class_weights, make_dataloader, make_subset_dataloader
from common.engine import evaluate_loader, make_warmup_cosine_scheduler, train_model
from common.metrics import plot_confusion_matrix, save_per_class_csv
from common.models.hybrid import build_hybrid
from common.preprocess import image_size_tag, parse_image_size, preprocess_uint8_tensor
from common.utils import ensure_dirs, load_checkpoint, save_json, seed_everything, setup_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Model 2 (Hybrid ConvNeXt V2-Femto + ResNet-18).")
    parser.add_argument("--tag", type=str, default="v1", help="Run tag ('v1' or 'v2').")
    parser.add_argument("--variant", choices=["atto", "femto", "pico", "nano"], default=config.CONVNEXT_VARIANT)
    parser.add_argument("--branch-b-name", type=str, default=config.ESTABLISHED_BACKBONE)
    parser.add_argument("--imbalance", choices=["plain", "class_weight", "sampler", "group_sampler"], default=config.IMBALANCE_STRATEGY)
    parser.add_argument("--stage1-epochs", type=int, default=config.HYBRID_STAGE1_EPOCHS)
    parser.add_argument("--stage2-epochs", type=int, default=config.HYBRID_STAGE2_EPOCHS)
    parser.add_argument("--ema", type=float, default=0.0, help="EMA decay during Stage 2 (e.g. 0.999).")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--image-size", type=str, default=str(config.IMAGE_SIZE))
    parser.add_argument("--aux-weight", type=float, default=0.3)
    parser.add_argument("--branch-a-ckpt", type=Path, default=None)
    parser.add_argument("--val-only", action="store_true", help="Evaluate val only (never touch test during sweeps).")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--overfit-batches", type=int, default=0)
    return parser.parse_args()


def run_overfit_check(args: argparse.Namespace, logger) -> int:
    seed_everything(config.SEED)
    device = torch.device(config.DEVICE)
    img_hw = parse_image_size(args.image_size)
    train_ds = CachedMRIDataset("train", image_size=img_hw, smoke=False)
    n_samples = min(len(train_ds), args.overfit_batches * args.batch_size)
    rng = np.random.default_rng(config.SEED)
    idx = rng.choice(len(train_ds), size=n_samples, replace=False)
    loader = make_subset_dataloader(train_ds, idx.tolist(), batch_size=args.batch_size, is_train=True)

    branch_a_ckpt = args.branch_a_ckpt if (args.branch_a_ckpt and args.branch_a_ckpt.exists()) else None
    model = build_hybrid(
        num_classes=config.NUM_CLASSES,
        convnext_variant=args.variant,
        branch_b_name=args.branch_b_name,
        drop_path_rate=0.0,
        dropout=0.0,
        use_aux_heads=True,
        pretrained_branches=True,
        branch_a_ckpt=branch_a_ckpt,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.0)
    criterion = nn.CrossEntropyLoss()

    logger.info("Starting Hybrid %d-batch overfit sanity check (%d samples)...", args.overfit_batches, n_samples)
    t_epoch_times = []
    first_loss, last_loss, last_acc = None, None, 0.0

    for ep in range(1, 26):
        t0 = time.perf_counter()
        model.train()
        loss_sum, correct, total = 0.0, 0, 0
        for xb_u8, yb in loader:
            xb = preprocess_uint8_tensor(xb_u8.to(device), image_size=img_hw)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, aux_a, aux_b = model.forward_with_aux(xb)
            loss = criterion(logits, yb)
            if aux_a is not None and aux_b is not None:
                loss = loss + args.aux_weight * 0.5 * (criterion(aux_a, yb) + criterion(aux_b, yb))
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
    logger.info("Hybrid overfit: loss %.5f -> %.5f | acc=%.4f | est epoch=%.1fs", first_loss, last_loss, last_acc, est_full)
    assert last_loss < first_loss and last_acc >= 0.95
    return 0


def make_aux_loss_fn(criterion: nn.Module, aux_weight: float):
    def loss_fn(model, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, aux_a, aux_b = model.forward_with_aux(x)
        loss = criterion(logits, y)
        if aux_a is not None and aux_b is not None and aux_weight > 0:
            loss = loss + aux_weight * 0.5 * (criterion(aux_a, y) + criterion(aux_b, y))
        return loss, logits
    return loss_fn


def group_weights(labels, groups):
    """Keep equal class mass, temper repeated slices inside each class."""
    counts = Counter(zip(labels, groups, strict=True))
    w = np.array([counts[c, g] ** -0.5 for c, g in zip(labels, groups)])
    return w / np.bincount(labels, weights=w)[labels]


def main() -> int:
    args = parse_args()
    ensure_dirs()
    seed_everything(config.SEED)

    img_hw = parse_image_size(args.image_size)
    sz_tag = image_size_tag(img_hw)
    tag_sfx = f"_{args.tag}" if args.tag != "v1" else ""
    prefix = f"smoke_model2{tag_sfx}" if args.smoke else f"model2{tag_sfx}"

    logger = setup_logger("train_model2", config.LOG_DIR / f"{prefix}.log")
    logger.info(
        "PyTorch %s | Device=%s | Variant=%s | BranchB=%s | Size=%s | Tag=%s | EMA=%.4f",
        torch.__version__, config.DEVICE, args.variant, args.branch_b_name, sz_tag, args.tag, args.ema,
    )

    if args.overfit_batches > 0:
        return run_overfit_check(args, logger)

    device = torch.device(config.DEVICE)
    train_ds = CachedMRIDataset("train", image_size=img_hw, smoke=args.smoke)
    val_ds = CachedMRIDataset("val", image_size=img_hw, smoke=args.smoke)

    if args.imbalance == "class_weight":
        train_loader = make_dataloader(train_ds, batch_size=args.batch_size, is_train=True)
        weights = compute_class_weights(train_ds.labels, config.NUM_CLASSES).to(device)
        criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=config.LABEL_SMOOTHING)
    elif args.imbalance in ("sampler", "group_sampler"):
        train_loader = make_dataloader(
            train_ds, batch_size=args.batch_size, is_train=True, use_weighted_sampler=True, labels_for_sampler=train_ds.labels
        )
        if args.imbalance == "group_sampler":
            with config.SPLITS_CSV.open(encoding="utf-8-sig") as f:
                rows = [r for r in csv.DictReader(f) if r["split"] == "train"]
            if args.smoke or not np.array_equal(train_ds.labels, [int(r["class_idx"]) for r in rows]):
                raise ValueError("Group sampling requires the full manifest-ordered training cache")
            weights = group_weights(train_ds.labels, [r["group_id"] for r in rows])
            train_loader.sampler.weights = torch.from_numpy(weights)
        criterion = nn.CrossEntropyLoss(label_smoothing=config.LABEL_SMOOTHING)
    else:
        train_loader = make_dataloader(train_ds, batch_size=args.batch_size, is_train=True)
        criterion = nn.CrossEntropyLoss(label_smoothing=config.LABEL_SMOOTHING)

    val_loader = make_dataloader(val_ds, batch_size=args.batch_size, is_train=False)

    default_a_ckpt = config.OUTPUT_DIR / f"model1{tag_sfx}_best.pt"
    branch_a_path = args.branch_a_ckpt or default_a_ckpt
    branch_a_ckpt = branch_a_path if (not args.smoke and branch_a_path.exists()) else None
    if not args.smoke and branch_a_ckpt is None:
        raise FileNotFoundError(f"Expected trained Model 1 checkpoint at {branch_a_path}")

    model = build_hybrid(
        num_classes=config.NUM_CLASSES,
        convnext_variant=args.variant,
        branch_b_name=args.branch_b_name,
        drop_path_rate=config.DROP_PATH_RATE,
        dropout=0.3,
        use_aux_heads=True,
        pretrained_branches=True,
        branch_a_ckpt=branch_a_ckpt,
    ).to(device)

    if device.type == "cpu" and args.imbalance == "group_sampler":
        model.to(memory_format=torch.channels_last)
    aux_fn = make_aux_loss_fn(criterion, args.aux_weight)
    s1_epochs = 1 if args.smoke else args.stage1_epochs
    s2_epochs = 1 if args.smoke else args.stage2_epochs

    stage1_best = config.OUTPUT_DIR / f"{prefix}_stage1_best.pt"
    stage1_last = config.OUTPUT_DIR / f"{prefix}_stage1_last.pt"
    stage1_csv = config.OUTPUT_DIR / f"{prefix}_stage1_history.csv"

    stage2_best = config.OUTPUT_DIR / f"{prefix}_best.pt"
    stage2_last = config.OUTPUT_DIR / f"{prefix}_last.pt"
    stage2_csv = config.OUTPUT_DIR / f"{prefix}_history.csv"
    curves_png = None if args.smoke else (config.OUTPUT_DIR / f"{prefix}_curves.png")

    skip_stage1 = args.resume and stage2_last.exists()
    if not skip_stage1:
        logger.info("=== Model 2 (%s) Stage 1 (%d epochs): Branch A frozen, Branch B BN eval ===", args.tag, s1_epochs)
        model.configure_stage(1)
        s1_params = [p for p in model.parameters() if p.requires_grad]
        opt_s1 = torch.optim.AdamW(s1_params, lr=config.HYBRID_STAGE1_LR, weight_decay=config.WEIGHT_DECAY)
        sched_s1 = make_warmup_cosine_scheduler(
            opt_s1, total_steps=s1_epochs * len(train_loader), warmup_steps=len(train_loader) if s1_epochs > 1 else 0
        )

        def on_s1_epoch_start(ep: int, m) -> None:
            m.branch_a.eval()
            m.freeze_branch_b_bn()

        train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=opt_s1,
            scheduler=sched_s1,
            criterion=criterion,
            epochs=s1_epochs,
            device=device,
            best_ckpt_path=stage1_best,
            last_ckpt_path=stage1_last,
            history_csv_path=stage1_csv,
            curves_png_path=None,
            runtime_cfg=config.get_runtime_config(
                model_name=f"hybrid_{args.tag}_stage1",
                convnext_variant=args.variant,
                branch_b_name=args.branch_b_name,
                tag=args.tag,
                imbalance_strategy=args.imbalance,
                image_size=list(img_hw),
            ),
            logger=logger,
            image_size=img_hw,
            resume=args.resume,
            patience=0,
            aux_loss_fn=aux_fn,
            on_epoch_start=on_s1_epoch_start,
            title=f"Model 2 ({args.tag}) Stage 1",
        )
        ckpt_s1 = load_checkpoint(stage1_best, map_location=device)
        model.load_state_dict(ckpt_s1["model_state_dict"], strict=True)

    logger.info("=== Model 2 (%s) Stage 2 (%d epochs): Unfreeze all with discriminative LRs ===", args.tag, s2_epochs)
    model.configure_stage(2)
    fusion_params = [
        p
        for n, p in model.named_parameters()
        if not n.startswith("branch_a.") and not n.startswith("branch_b.")
    ]
    opt_s2 = torch.optim.AdamW(
        [
            {"params": model.branch_a.parameters(), "lr": config.HYBRID_STAGE2_BRANCH_A_LR},
            {"params": model.branch_b.parameters(), "lr": config.HYBRID_STAGE2_BRANCH_B_LR},
            {"params": fusion_params, "lr": config.HYBRID_STAGE2_HEAD_LR},
        ],
        weight_decay=config.WEIGHT_DECAY,
    )
    sched_s2 = make_warmup_cosine_scheduler(
        opt_s2, total_steps=s2_epochs * len(train_loader), warmup_steps=len(train_loader) if s2_epochs > 1 else 0
    )

    summary = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=opt_s2,
        scheduler=sched_s2,
        criterion=criterion,
        epochs=s2_epochs,
        device=device,
        best_ckpt_path=stage2_best,
        last_ckpt_path=stage2_last,
        history_csv_path=stage2_csv,
        curves_png_path=curves_png,
        runtime_cfg=config.get_runtime_config(
            model_name=f"hybrid_{args.tag}",
            convnext_variant=args.variant,
            branch_b_name=args.branch_b_name,
            tag=args.tag,
            imbalance_strategy=args.imbalance,
            image_size=list(img_hw),
            ema=args.ema,
        ),
        logger=logger,
        image_size=img_hw,
        resume=args.resume and stage2_last.exists(),
        patience=0 if args.smoke else config.EARLY_STOP_PATIENCE,
        aux_loss_fn=aux_fn,
        ema_decay=args.ema,
        title=f"Model 2 (Hybrid {args.variant}+{args.branch_b_name}, {sz_tag}, {args.tag})",
    )

    if not args.smoke:
        ckpt = load_checkpoint(stage2_best, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        val_loss, val_metrics, _, _ = evaluate_loader(model, val_loader, nn.CrossEntropyLoss(), device, img_hw)
        save_per_class_csv(val_metrics, config.OUTPUT_DIR / f"{prefix}_val_per_class.csv")

        payload = {
            "tag": args.tag,
            "variant": args.variant,
            "branch_b_name": args.branch_b_name,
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
                f"Model 2 ({args.tag}) Test",
                config.OUTPUT_DIR / f"{prefix}_confusion.png",
            )
            payload["test"] = {"loss": round(test_loss, 5), **test_metrics}

        save_json(payload, config.OUTPUT_DIR / f"{prefix}_metrics.json")
        logger.info(
            "Model 2 (%s) DONE | val_f1=%.5f | val_bal=%.5f | %.1fs",
            args.tag, val_metrics["macro_f1"], val_metrics["balanced_accuracy"], summary["total_sec"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
