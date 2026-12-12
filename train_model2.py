"""train_model2.py - Train Hybrid Model 2 (ConvNeXt V2-Femto + ResNet-18 SE-gated fusion) in 2 stages."""

from __future__ import annotations

import argparse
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
from common.preprocess import preprocess_uint8_tensor
from common.utils import ensure_dirs, load_checkpoint, save_json, seed_everything, setup_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Model 2 (Hybrid ConvNeXt V2-Femto + ResNet-18).")
    parser.add_argument("--imbalance", choices=["plain", "class_weight", "sampler"], default=config.IMBALANCE_STRATEGY)
    parser.add_argument("--stage1-epochs", type=int, default=config.HYBRID_STAGE1_EPOCHS)
    parser.add_argument("--stage2-epochs", type=int, default=config.HYBRID_STAGE2_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--image-size", type=int, default=config.IMAGE_SIZE)
    parser.add_argument("--aux-weight", type=float, default=0.3)
    parser.add_argument("--branch-a-ckpt", type=Path, default=config.MODEL1_BEST_CKPT)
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

    branch_a_ckpt = args.branch_a_ckpt if args.branch_a_ckpt.exists() else None
    model = build_hybrid(
        num_classes=config.NUM_CLASSES,
        convnext_variant=config.CONVNEXT_VARIANT,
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
        last_loss = ep_loss
        last_acc = ep_acc
        if ep in (1, 5, 10, 15, 20, 25) or ep_acc >= 0.999:
            logger.info("  Overfit epoch %02d | %.2fs | loss=%.5f | acc=%.4f", ep, dt, ep_loss, ep_acc)
        if ep >= 8 and ep_acc >= 0.999:
            break

    sec_per_batch = float(np.mean(t_epoch_times)) / max(1, len(loader))
    est_full_epoch_sec = sec_per_batch * (4570.0 / args.batch_size)
    logger.info(
        "Hybrid overfit result: loss %.5f -> %.5f | acc=%.4f | est full train epoch=%.1fs",
        first_loss,
        last_loss,
        last_acc,
        est_full_epoch_sec,
    )
    assert last_loss < first_loss and last_acc >= 0.95, (
        f"Hybrid failed overfit sanity check: loss {first_loss} -> {last_loss}, acc={last_acc}"
    )
    return 0


def make_aux_loss_fn(criterion: nn.Module, aux_weight: float):
    def loss_fn(model, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, aux_a, aux_b = model.forward_with_aux(x)
        loss = criterion(logits, y)
        if aux_a is not None and aux_b is not None and aux_weight > 0:
            loss = loss + aux_weight * 0.5 * (criterion(aux_a, y) + criterion(aux_b, y))
        return loss, logits
    return loss_fn


def main() -> int:
    args = parse_args()
    ensure_dirs()
    seed_everything(config.SEED)
    logger = setup_logger(
        "train_model2",
        config.LOG_DIR / ("model2_smoke.log" if args.smoke else "model2.log"),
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

    branch_a_ckpt = args.branch_a_ckpt if (not args.smoke and args.branch_a_ckpt.exists()) else None
    if not args.smoke and branch_a_ckpt is None:
        raise FileNotFoundError(f"Expected trained Model 1 checkpoint at {args.branch_a_ckpt}")

    model = build_hybrid(
        num_classes=config.NUM_CLASSES,
        convnext_variant=config.CONVNEXT_VARIANT,
        drop_path_rate=config.DROP_PATH_RATE,
        dropout=0.3,
        use_aux_heads=True,
        pretrained_branches=True,
        branch_a_ckpt=branch_a_ckpt,
    ).to(device)

    aux_fn = make_aux_loss_fn(criterion, args.aux_weight)
    s1_epochs = 1 if args.smoke else args.stage1_epochs
    s2_epochs = 1 if args.smoke else args.stage2_epochs

    # Stage 1: freeze Branch A, keep Branch B BatchNorm in eval
    stage1_best = config.OUTPUT_DIR / ("smoke_model2_s1_best.pt" if args.smoke else "model2_stage1_best.pt")
    stage1_last = config.OUTPUT_DIR / ("smoke_model2_s1_last.pt" if args.smoke else "model2_stage1_last.pt")
    stage1_csv = config.OUTPUT_DIR / ("smoke_model2_s1_history.csv" if args.smoke else "model2_stage1_history.csv")

    stage2_best = config.OUTPUT_DIR / ("smoke_model2_best.pt" if args.smoke else "model2_best.pt")
    stage2_last = config.OUTPUT_DIR / ("smoke_model2_last.pt" if args.smoke else "model2_last.pt")
    stage2_csv = config.OUTPUT_DIR / ("smoke_model2_history.csv" if args.smoke else "model2_history.csv")
    curves_png = None if args.smoke else (config.OUTPUT_DIR / "model2_curves.png")

    skip_stage1 = args.resume and stage2_last.exists()
    if not skip_stage1:
        logger.info("=== Model 2 Stage 1 (%d epochs): Branch A frozen, Branch B BN eval ===", s1_epochs)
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
            runtime_cfg=config.get_runtime_config(model_name="hybrid_stage1", imbalance_strategy=args.imbalance, image_size=args.image_size),
            logger=logger,
            image_size=args.image_size,
            resume=args.resume,
            patience=0,
            aux_loss_fn=aux_fn,
            on_epoch_start=on_s1_epoch_start,
            title="Model 2 Stage 1",
        )
        ckpt_s1 = load_checkpoint(stage1_best, map_location=device)
        model.load_state_dict(ckpt_s1["model_state_dict"], strict=True)

    logger.info("=== Model 2 Stage 2 (%d epochs): Unfreeze all with discriminative LRs ===", s2_epochs)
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
        runtime_cfg=config.get_runtime_config(model_name="hybrid_stage2", imbalance_strategy=args.imbalance, image_size=args.image_size),
        logger=logger,
        image_size=args.image_size,
        resume=args.resume and stage2_last.exists(),
        patience=0 if args.smoke else config.EARLY_STOP_PATIENCE,
        aux_loss_fn=aux_fn,
        title="Model 2 (Hybrid ConvNeXtV2-Femto + ResNet-18)",
    )

    if not args.smoke:
        ckpt = load_checkpoint(stage2_best, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        val_loss, val_metrics, _, _ = evaluate_loader(model, val_loader, nn.CrossEntropyLoss(), device, args.image_size)
        test_loss, test_metrics, _, _ = evaluate_loader(model, test_loader, nn.CrossEntropyLoss(), device, args.image_size)
        save_per_class_csv(val_metrics, config.OUTPUT_DIR / "model2_val_per_class.csv")
        save_per_class_csv(test_metrics, config.OUTPUT_DIR / "model2_test_per_class.csv")
        plot_confusion_matrix(
            test_metrics["confusion_matrix"], config.CLASS_NAMES, "Model 2 (Hybrid) Test", config.OUTPUT_DIR / "model2_confusion.png"
        )
        save_json(
            {
                "imbalance_strategy": args.imbalance,
                "training": summary,
                "val": {"loss": round(val_loss, 5), **val_metrics},
                "test": {"loss": round(test_loss, 5), **test_metrics},
            },
            config.OUTPUT_DIR / "model2_metrics.json",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
