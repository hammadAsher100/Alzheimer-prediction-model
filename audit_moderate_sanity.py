"""audit_moderate_sanity.py - ModerateDemented group counts, probabilities, Grad-CAM, and trivial-feature shortcut baseline."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F

import config
from common.dataset import CachedMRIDataset
from common.models.convnextv2 import build_convnextv2
from common.preprocess import preprocess_uint8_tensor
from common.utils import assert_original_dataset_only, ensure_dirs, load_checkpoint, save_json, seed_everything, setup_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ModerateDemented sanity checks on splits and Model 1.")
    parser.add_argument("--ckpt", type=Path, default=config.MODEL1_BEST_CKPT)
    parser.add_argument("--image-size", type=int, default=config.IMAGE_SIZE)
    parser.add_argument("--smoke", action="store_true", help="Run quick check on 4 samples per split.")
    return parser.parse_args()


def compute_convnext_gradcam(
    model: torch.nn.Module,
    x_norm: torch.Tensor,
    target_class: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Grad-CAM over ConvNeXt V2 final stage output (B, 384, H/32, W/32)."""
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def fwd_hook(_mod, _inp, out):
        activations.append(out)

    def bwd_hook(_mod, _grad_in, grad_out):
        gradients.append(grad_out[0])

    h_fwd = model.stages[-1].register_forward_hook(fwd_hook)
    h_bwd = model.stages[-1].register_full_backward_hook(bwd_hook)

    model.eval()
    model.zero_grad(set_to_none=True)
    x_in = x_norm.clone().detach().requires_grad_(True)
    logits = model(x_in)
    probs = torch.softmax(logits, dim=1)
    score = logits[:, target_class].sum()
    score.backward()

    h_fwd.remove()
    h_bwd.remove()

    act = activations[0].detach()   # (B, C, h, w)
    grad = gradients[0].detach()    # (B, C, h, w)
    weights = grad.mean(dim=(-2, -1), keepdim=True)
    cam = F.relu((weights * act).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=x_norm.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)

    cams_np = cam.cpu().numpy()
    for i in range(len(cams_np)):
        mx = float(cams_np[i].max())
        if mx > 1e-8:
            cams_np[i] = cams_np[i] / mx
    return cams_np, probs.detach().cpu().numpy()


def extract_trivial_features(images_u8: np.ndarray) -> np.ndarray:
    """Extract mean, std, percentiles (5,25,50,75,95), and outer 10% border-band mean intensity."""
    # images_u8 shape: (N, 3, H, W) grayscale replicated -> take channel 0 in [0, 1]
    gray = images_u8[:, 0, :, :].astype(np.float32) / 255.0
    n, h, w = gray.shape
    bh = max(1, int(round(h * 0.10)))
    bw = max(1, int(round(w * 0.10)))
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:bh, :] = True
    border_mask[-bh:, :] = True
    border_mask[:, :bw] = True
    border_mask[:, -bw:] = True

    feats = np.zeros((n, 8), dtype=np.float32)
    feats[:, 0] = gray.mean(axis=(1, 2))
    feats[:, 1] = gray.std(axis=(1, 2))
    feats[:, 2:7] = np.percentile(gray, [5, 25, 50, 75, 95], axis=(1, 2)).T
    feats[:, 7] = gray[:, border_mask].mean(axis=1)
    return feats


def main() -> int:
    args = parse_args()
    seed_everything(config.SEED)
    ensure_dirs()
    logger = setup_logger("audit_moderate_sanity", config.LOG_DIR / "audit_moderate_sanity.log")

    if not config.SPLITS_CSV.exists():
        raise FileNotFoundError(f"Missing {config.SPLITS_CSV}")

    with open(config.SPLITS_CSV, "r", encoding="utf-8") as f:
        split_rows = list(csv.DictReader(f))
    for r in split_rows:
        assert_original_dataset_only(config.PROJECT_ROOT / r["filepath"])

    mod_idx = config.CLASS_TO_IDX["ModerateDemented"]

    # 1. Distinct pseudo-patient groups holding ModerateDemented in train/val/test
    by_split_rows: dict[str, list[dict]] = defaultdict(list)
    mod_groups_by_split: dict[str, set[int]] = defaultdict(set)
    mod_counts_by_split: dict[str, int] = defaultdict(int)
    for r in split_rows:
        sp = r["split"]
        by_split_rows[sp].append(r)
        if int(r["class_idx"]) == mod_idx:
            mod_counts_by_split[sp] += 1
            mod_groups_by_split[sp].add(int(r["group_id"]))

    group_summary = {}
    for sp in ("train", "val", "test"):
        group_summary[sp] = {
            "moderate_images": mod_counts_by_split[sp],
            "distinct_moderate_groups": len(mod_groups_by_split[sp]),
            "group_ids": sorted(mod_groups_by_split[sp]),
        }
        logger.info(
            "ModerateDemented %-5s: %2d images across %2d distinct pseudo-patient groups",
            sp,
            mod_counts_by_split[sp],
            len(mod_groups_by_split[sp]),
        )

    # Load Model 1 checkpoint
    device = torch.device(config.DEVICE)
    ckpt = load_checkpoint(args.ckpt, map_location=device)
    model = build_convnextv2(
        variant=config.CONVNEXT_VARIANT,
        num_classes=config.NUM_CLASSES,
        drop_path_rate=0.0,
        pretrained=False,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    # 2. Model 1 Moderate probabilities on val and test
    prob_stats = {}
    prob_rows: list[dict] = []
    gradcam_items: list[tuple[str, str, np.ndarray, np.ndarray, float]] = []

    for sp in ("val", "test"):
        ds = CachedMRIDataset(sp, image_size=args.image_size, smoke=False)
        rows = by_split_rows[sp]
        assert len(ds) == len(rows), f"Length mismatch between cache ({len(ds)}) and splits.csv ({len(rows)}) for {sp}"

        if args.smoke:
            # Pick up to 2 moderate + 2 non-moderate for quick smoke check
            mod_i = np.where(ds.labels == mod_idx)[0][:2]
            non_i = np.where(ds.labels != mod_idx)[0][:2]
            eval_indices = np.concatenate([mod_i, non_i])
        else:
            eval_indices = np.arange(len(ds))

        all_probs = np.zeros((len(eval_indices), config.NUM_CLASSES), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, len(eval_indices), 64):
                batch_idx = eval_indices[start : start + 64]
                xb_u8 = torch.from_numpy(ds.images[batch_idx].copy()).to(device)
                xb = preprocess_uint8_tensor(xb_u8, image_size=args.image_size)
                logits = model(xb)
                all_probs[start : start + len(batch_idx)] = torch.softmax(logits, dim=1).cpu().numpy()

        sub_labels = ds.labels[eval_indices]
        mod_mask = sub_labels == mod_idx
        non_mask = ~mod_mask

        mod_probs = all_probs[mod_mask, mod_idx]
        non_probs = all_probs[non_mask, mod_idx]
        max_non_pos = int(np.argmax(non_probs)) if len(non_probs) else 0
        max_non_global_idx = int(eval_indices[non_mask][max_non_pos]) if len(non_probs) else 0

        prob_stats[sp] = {
            "n_moderate": int(mod_mask.sum()),
            "moderate_p_min": round(float(mod_probs.min()), 5) if len(mod_probs) else None,
            "moderate_p_mean": round(float(mod_probs.mean()), 5) if len(mod_probs) else None,
            "moderate_p_max": round(float(mod_probs.max()), 5) if len(mod_probs) else None,
            "highest_non_moderate_p": round(float(non_probs.max()), 5) if len(non_probs) else None,
            "highest_non_moderate_file": rows[max_non_global_idx]["filepath"] if len(non_probs) else None,
            "highest_non_moderate_true_label": rows[max_non_global_idx]["label"] if len(non_probs) else None,
            "highest_non_moderate_pred_label": config.IDX_TO_CLASS[int(np.argmax(all_probs[non_mask][max_non_pos]))] if len(non_probs) else None,
        }
        logger.info(
            "Model 1 p(Moderate) %-4s | Moderate (n=%d): min=%.4f mean=%.4f max=%.4f | "
            "Max non-Moderate: %.4f (%s, true=%s, pred=%s)",
            sp,
            prob_stats[sp]["n_moderate"],
            prob_stats[sp]["moderate_p_min"] or 0.0,
            prob_stats[sp]["moderate_p_mean"] or 0.0,
            prob_stats[sp]["moderate_p_max"] or 0.0,
            prob_stats[sp]["highest_non_moderate_p"] or 0.0,
            Path(prob_stats[sp]["highest_non_moderate_file"] or "").name,
            prob_stats[sp]["highest_non_moderate_true_label"],
            prob_stats[sp]["highest_non_moderate_pred_label"],
        )

        # Record all Moderate images + top-5 highest non-Moderate images
        mod_local_positions = np.where(mod_mask)[0]
        mod_global_indices = eval_indices[mod_local_positions]
        for loc_pos, g_idx in zip(mod_local_positions.tolist(), mod_global_indices.tolist()):
            p_mod = float(all_probs[loc_pos, mod_idx])
            pred_lbl = config.IDX_TO_CLASS[int(np.argmax(all_probs[loc_pos]))]
            prob_rows.append(
                {
                    "split": sp,
                    "filepath": rows[g_idx]["filepath"],
                    "true_label": rows[g_idx]["label"],
                    "group_id": rows[g_idx]["group_id"],
                    "pred_label": pred_lbl,
                    "p_moderate": round(p_mod, 5),
                    "category": "moderate",
                }
            )

        # Top 5 non-moderate
        non_local_positions = np.where(non_mask)[0]
        top5_non = non_local_positions[np.argsort(-all_probs[non_local_positions, mod_idx])[:5]]
        for loc_pos in top5_non.tolist():
            g_idx = int(eval_indices[loc_pos])
            p_mod = float(all_probs[loc_pos, mod_idx])
            pred_lbl = config.IDX_TO_CLASS[int(np.argmax(all_probs[loc_pos]))]
            prob_rows.append(
                {
                    "split": sp,
                    "filepath": rows[g_idx]["filepath"],
                    "true_label": rows[g_idx]["label"],
                    "group_id": rows[g_idx]["group_id"],
                    "pred_label": pred_lbl,
                    "p_moderate": round(p_mod, 5),
                    "category": "top_non_moderate",
                }
            )

        # 3. Grad-CAM on all Moderate images in this split
        if len(mod_global_indices) > 0:
            xb_u8 = torch.from_numpy(ds.images[mod_global_indices].copy()).to(device)
            xb_norm = preprocess_uint8_tensor(xb_u8, image_size=args.image_size)
            cams, cam_probs = compute_convnext_gradcam(model, xb_norm, target_class=mod_idx)
            for k, g_idx in enumerate(mod_global_indices.tolist()):
                raw_gray = ds.images[g_idx, 0].astype(np.float32) / 255.0
                gradcam_items.append(
                    (
                        sp,
                        Path(rows[g_idx]["filepath"]).name,
                        raw_gray,
                        cams[k],
                        float(cam_probs[k, mod_idx]),
                    )
                )

    with open(config.AUDIT_DIR / "moderate_probabilities.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["split", "filepath", "true_label", "group_id", "pred_label", "p_moderate", "category"]
        )
        writer.writeheader()
        writer.writerows(prob_rows)

    # Save Grad-CAM grid + compute brain-interior vs border/background CAM energy ratio
    brain_energy_ratios: list[float] = []
    border_energy_ratios: list[float] = []
    n_cam = len(gradcam_items)
    cols = 5 if n_cam >= 5 else max(1, n_cam)
    rows_grid = int(np.ceil(n_cam / cols))
    fig, axes = plt.subplots(rows_grid, cols, figsize=(cols * 2.8, rows_grid * 2.9), dpi=150)
    axes = np.atleast_2d(axes)
    for ax in axes.flat:
        ax.axis("off")

    for idx_cam, (sp, fname, gray, cam, p_mod) in enumerate(gradcam_items):
        r, c = divmod(idx_cam, cols)
        ax = axes[r, c]
        ax.imshow(gray, cmap="gray")
        ax.imshow(cam, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
        ax.set_title(f"{sp} | {fname[:14]}\np(Mod)={p_mod:.3f}", fontsize=7.5)

        tot_cam = float(cam.sum()) + 1e-8
        brain_mask = gray > 0.05
        bh = max(1, int(round(gray.shape[0] * 0.10)))
        bw = max(1, int(round(gray.shape[1] * 0.10)))
        border_mask = np.zeros_like(brain_mask)
        border_mask[:bh, :] = True
        border_mask[-bh:, :] = True
        border_mask[:, :bw] = True
        border_mask[:, -bw:] = True

        brain_energy_ratios.append(float(cam[brain_mask].sum() / tot_cam))
        border_energy_ratios.append(float(cam[border_mask].sum() / tot_cam))

    fig.suptitle("Model 1 Grad-CAM on All ModerateDemented Scans (val + test)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(config.AUDIT_DIR / "moderate_gradcam.png")
    plt.close(fig)

    cam_focus_summary = {
        "n_images": n_cam,
        "mean_brain_interior_cam_fraction": round(float(np.mean(brain_energy_ratios)), 4) if brain_energy_ratios else None,
        "min_brain_interior_cam_fraction": round(float(np.min(brain_energy_ratios)), 4) if brain_energy_ratios else None,
        "mean_outer10pct_border_cam_fraction": round(float(np.mean(border_energy_ratios)), 4) if border_energy_ratios else None,
    }
    logger.info(
        "Grad-CAM spatial focus (n=%d): mean brain-tissue fraction=%.4f (min=%.4f), outer-10%% border fraction=%.4f",
        n_cam,
        cam_focus_summary["mean_brain_interior_cam_fraction"] or 0.0,
        cam_focus_summary["min_brain_interior_cam_fraction"] or 0.0,
        cam_focus_summary["mean_outer10pct_border_cam_fraction"] or 0.0,
    )

    # 4. Trivial-feature shortcut baseline (LogisticRegression, Moderate vs Rest)
    tr_ds = CachedMRIDataset("train", image_size=args.image_size, smoke=False)
    va_ds = CachedMRIDataset("val", image_size=args.image_size, smoke=False)
    te_ds = CachedMRIDataset("test", image_size=args.image_size, smoke=False)

    X_tr = extract_trivial_features(tr_ds.images)
    y_tr = (tr_ds.labels == mod_idx).astype(np.int64)
    X_va = extract_trivial_features(va_ds.images)
    y_va = (va_ds.labels == mod_idx).astype(np.int64)
    X_te = extract_trivial_features(te_ds.images)
    y_te = (te_ds.labels == mod_idx).astype(np.int64)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)
    X_te_s = scaler.transform(X_te)

    clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=config.SEED)
    clf.fit(X_tr_s, y_tr)

    shortcut_rows = []
    for sp_name, Xs, ys in [("val", X_va_s, y_va), ("test", X_te_s, y_te)]:
        yp = clf.predict(Xs)
        yprob = clf.predict_proba(Xs)[:, 1]
        prec, rec, f1, _ = precision_recall_fscore_support(ys, yp, average="binary", zero_division=0)
        auc_val = float(roc_auc_score(ys, yprob))
        row = {
            "split": sp_name,
            "n_total": int(len(ys)),
            "n_moderate": int(ys.sum()),
            "tp": int(((yp == 1) & (ys == 1)).sum()),
            "fp": int(((yp == 1) & (ys == 0)).sum()),
            "precision": round(float(prec), 5),
            "recall": round(float(rec), 5),
            "f1": round(float(f1), 5),
            "roc_auc": round(auc_val, 5),
        }
        shortcut_rows.append(row)
        logger.info(
            "Shortcut LogReg %-4s (Moderate vs Rest): recall=%.4f (%d/%d) | precision=%.4f (TP=%d, FP=%d) | AUC=%.4f",
            sp_name,
            row["recall"],
            row["tp"],
            row["n_moderate"],
            row["precision"],
            row["tp"],
            row["fp"],
            row["roc_auc"],
        )

    with open(config.AUDIT_DIR / "moderate_shortcut_baseline.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(shortcut_rows[0].keys()))
        writer.writeheader()
        writer.writerows(shortcut_rows)

    save_json(
        {
            "checkpoint": str(args.ckpt),
            "moderate_groups_by_split": group_summary,
            "model1_moderate_probabilities": prob_stats,
            "gradcam_spatial_focus": cam_focus_summary,
            "shortcut_baseline": shortcut_rows,
        },
        config.AUDIT_DIR / "moderate_sanity.json",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
