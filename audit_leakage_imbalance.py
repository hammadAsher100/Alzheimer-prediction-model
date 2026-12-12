"""audit_leakage_imbalance.py - Audit class imbalance, exact/near duplicates, pseudo-patient groups, and leakage."""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

import imagehash
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
import torch
import torch.nn as nn
import torchvision.models as tv_models

import config
from common.preprocess import preprocess_pil
from common.utils import (
    assert_original_dataset_only,
    ensure_dirs,
    load_json,
    save_json,
    seed_everything,
    sha256_file,
    setup_logger,
)

# Precompute 8-bit popcount lookup table for fast Hamming distance computation
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_NUM_PATTERN = re.compile(r"(\d+)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit class imbalance and data leakage.")
    parser.add_argument("--smoke", action="store_true", help="Sample up to 60 images per class.")
    parser.add_argument("--phash-max-hamming", type=int, default=config.PHASH_MAX_HAMMING,
                        help="pHash Hamming threshold when paired with --phash-min-cosine.")
    parser.add_argument("--phash-min-cosine", type=float, default=config.PHASH_MIN_COSINE,
                        help="Minimum cosine similarity required for pHash matches (avoids skull-shape chaining).")
    parser.add_argument("--phash-tight-hamming", type=int, default=config.PHASH_TIGHT_HAMMING,
                        help="Standalone pHash Hamming threshold regardless of cosine (-1 disables).")
    parser.add_argument("--embed-min-cosine", type=float, default=config.EMBED_MIN_COSINE)
    parser.add_argument("--reuse-cache", action="store_true",
                        help="Reuse outputs/audit/audit_features_cache.npz if present.")
    return parser.parse_args()


def load_valid_records(smoke: bool, logger) -> list[dict]:
    inspect_csv = config.AUDIT_DIR / "inspect_files.csv"
    if not inspect_csv.exists():
        raise FileNotFoundError("Run inspect_data.py first so inspect_files.csv exists.")

    records: list[dict] = []
    per_class: Counter[str] = Counter()
    with open(inspect_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            p = config.PROJECT_ROOT / row["filepath"]
            assert_original_dataset_only(p)
            if smoke and per_class[row["label"]] >= 60:
                continue
            per_class[row["label"]] += 1
            records.append(
                {
                    "filepath": row["filepath"],
                    "label": row["label"],
                    "class_idx": int(row["class_idx"]),
                }
            )
    logger.info("Loaded %d valid records for audit (smoke=%s).", len(records), smoke)
    return records


def deduplicate_exact(records: list[dict], logger) -> tuple[list[dict], list[dict]]:
    """Compute SHA-256 hashes, remove exact duplicates and cross-label collisions."""
    by_hash: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        abs_path = config.PROJECT_ROOT / rec["filepath"]
        rec["sha256"] = sha256_file(abs_path)
        by_hash[rec["sha256"]].append(rec)

    deduped: list[dict] = []
    exact_dup_rows: list[dict] = []
    exact_dup_groups = 0
    cross_label_collisions = 0
    dropped_exact = 0

    for digest, group in sorted(by_hash.items()):
        labels = sorted({r["label"] for r in group})
        if len(group) > 1:
            exact_dup_groups += 1
            for r in group:
                exact_dup_rows.append(
                    {
                        "sha256": digest,
                        "filepath": r["filepath"],
                        "label": r["label"],
                        "group_size": len(group),
                        "cross_label": len(labels) > 1,
                    }
                )
        if len(labels) > 1:
            # Conflicting labels for identical bytes -> drop all occurrences
            cross_label_collisions += 1
            dropped_exact += len(group)
            logger.warning("Cross-label exact duplicate dropped (%s): %s", digest[:12], [r["filepath"] for r in group])
            continue

        # Keep deterministic first path sorted alphabetically
        group_sorted = sorted(group, key=lambda x: x["filepath"])
        deduped.append(group_sorted[0])
        dropped_exact += len(group_sorted) - 1

    logger.info(
        "Exact dedup: %d input -> %d unique valid (%d duplicate groups, %d cross-label collisions, %d files dropped).",
        len(records),
        len(deduped),
        exact_dup_groups,
        cross_label_collisions,
        dropped_exact,
    )
    return deduped, exact_dup_rows


def compute_phash_and_embeddings(records: list[dict], logger) -> tuple[np.ndarray, np.ndarray]:
    """Compute 64-bit pHash (as 8 uint8 bytes) and L2-normalized ResNet-18 512-d embeddings."""
    device = torch.device(config.DEVICE)
    weights = tv_models.ResNet18_Weights.DEFAULT
    backbone = tv_models.resnet18(weights=weights)
    backbone.fc = nn.Identity()
    backbone.eval().to(device)

    n = len(records)
    phash_bytes = np.zeros((n, 8), dtype=np.uint8)
    embeddings = np.zeros((n, 512), dtype=np.float32)

    batch_tensors: list[torch.Tensor] = []
    batch_indices: list[int] = []
    batch_size = 64

    with torch.no_grad():
        for idx, rec in enumerate(records):
            abs_path = config.PROJECT_ROOT / rec["filepath"]
            with Image.open(abs_path) as img:
                img.load()
                gray = img.convert("L")
                ph = imagehash.phash(gray)
                ph_bits = ph.hash.flatten().astype(np.uint8)
                phash_bytes[idx] = np.packbits(ph_bits)

                rgb_gray = Image.merge("RGB", (gray, gray, gray))
                tensor = preprocess_pil(rgb_gray, image_size=config.IMAGE_SIZE)
                batch_tensors.append(tensor)
                batch_indices.append(idx)

            if len(batch_tensors) == batch_size or idx == n - 1:
                xb = torch.stack(batch_tensors, dim=0).to(device)
                feats = backbone(xb)
                feats = nn.functional.normalize(feats, p=2, dim=1)
                embeddings[batch_indices] = feats.cpu().numpy()
                batch_tensors.clear()
                batch_indices.clear()

    logger.info("Computed pHashes and ResNet-18 embeddings for %d images.", n)
    return phash_bytes, embeddings


def find_near_duplicate_pairs(
    phash_bytes: np.ndarray,
    embeddings: np.ndarray,
    max_hamming: int,
    phash_min_cosine: float,
    tight_hamming: int,
    min_cosine: float,
    logger,
) -> tuple[list[tuple[int, int, int, float]], np.ndarray]:
    """Find all pairs (i < j) matching tight pHash, (pHash & cosine), or high cosine."""
    n = len(phash_bytes)
    pairs: list[tuple[int, int, int, float]] = []
    rows_u: list[int] = []
    cols_v: list[int] = []

    chunk = 512
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        # Cosine similarity block (chunk x N)
        cos_block = embeddings[start:end] @ embeddings.T
        # Hamming distance block (chunk x N) via XOR + popcount LUT
        xor_block = np.bitwise_xor(phash_bytes[start:end, None, :], phash_bytes[None, :, :])
        ham_block = _POPCOUNT_LUT[xor_block].sum(axis=2, dtype=np.int16)

        match_mask = (
            (ham_block <= tight_hamming)
            | ((ham_block <= max_hamming) & (cos_block >= phash_min_cosine))
            | (cos_block >= min_cosine)
        )
        local_i, local_j = np.where(match_mask)
        for li, j in zip(local_i.tolist(), local_j.tolist()):
            i = start + li
            if i >= j:
                continue
            h_dist = int(ham_block[li, j])
            c_sim = float(cos_block[li, j])
            pairs.append((i, j, h_dist, c_sim))
            rows_u.extend([i, j])
            cols_v.extend([j, i])

    adj = csr_matrix((np.ones(len(rows_u), dtype=np.int8), (rows_u, cols_v)), shape=(n, n))
    logger.info(
        "Near-duplicate pairs found (H<=%d OR (H<=%d & cos>=%.3f) OR cos>=%.3f): %d",
        tight_hamming,
        max_hamming,
        phash_min_cosine,
        min_cosine,
        len(pairs),
    )
    return pairs, adj


def save_contact_sheet(
    records: list[dict],
    pairs: list[tuple[int, int, int, float]],
    out_path: Path,
    num_pairs: int = config.CONTACT_SHEET_PAIRS,
) -> None:
    """Save a visual contact sheet of 20 flagged near-duplicate pairs."""
    if not pairs:
        fig, ax = plt.subplots(figsize=(6, 2), dpi=120)
        ax.text(0.5, 0.5, "No near-duplicate pairs flagged.", ha="center", va="center")
        ax.axis("off")
        fig.savefig(out_path)
        plt.close(fig)
        return

    # Sample evenly across sorted similarity so threshold boundary & tightest matches are both visible
    sorted_pairs = sorted(pairs, key=lambda x: (-x[3], x[2]))
    if len(sorted_pairs) <= num_pairs:
        chosen = sorted_pairs
    else:
        idxs = np.linspace(0, len(sorted_pairs) - 1, num_pairs, dtype=int)
        chosen = [sorted_pairs[k] for k in idxs]

    cols = 4
    rows = int(np.ceil(len(chosen) / cols))
    fig, axes = plt.subplots(rows, cols * 2, figsize=(cols * 4.2, rows * 2.4), dpi=130)
    axes = np.atleast_2d(axes)
    for ax in axes.flat:
        ax.axis("off")

    for p_idx, (i, j, h_dist, c_sim) in enumerate(chosen):
        r = p_idx // cols
        c = (p_idx % cols) * 2
        img_i = Image.open(config.PROJECT_ROOT / records[i]["filepath"]).convert("L")
        img_j = Image.open(config.PROJECT_ROOT / records[j]["filepath"]).convert("L")

        ax_i = axes[r, c]
        ax_j = axes[r, c + 1]
        ax_i.imshow(img_i, cmap="gray")
        ax_j.imshow(img_j, cmap="gray")
        name_i = Path(records[i]["filepath"]).name
        name_j = Path(records[j]["filepath"]).name
        ax_i.set_title(f"{records[i]['label'][:8]}\n{name_i[:16]}", fontsize=6.5)
        ax_j.set_title(f"{records[j]['label'][:8]} (H={h_dist}, C={c_sim:.3f})\n{name_j[:16]}", fontsize=6.5)

    fig.suptitle(f"Flagged Near-Duplicate Pairs Contact Sheet (n={len(chosen)} of {len(pairs)})", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path)
    plt.close(fig)


def run_leakage_probe(
    records: list[dict],
    embeddings: np.ndarray,
    group_ids: np.ndarray,
) -> dict:
    """Compare 1-NN embedding similarity & 1-NN accuracy under naive vs group split."""
    y = np.array([r["class_idx"] for r in records], dtype=np.int64)
    idx_all = np.arange(len(records))

    # (a) Naive random stratified 85 / 15 split
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=config.SEED)
    naive_train_idx, naive_test_idx = next(sss.split(idx_all, y))

    # (b) Group-aware stratified split (~85 / 15) using StratifiedGroupKFold
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=config.SEED)
    group_train_idx, group_test_idx = next(sgkf.split(idx_all, y, groups=group_ids))

    def eval_1nn(tr_idx: np.ndarray, te_idx: np.ndarray) -> dict:
        sim = embeddings[te_idx] @ embeddings[tr_idx].T
        best_pos = np.argmax(sim, axis=1)
        best_sim = sim[np.arange(len(te_idx)), best_pos]
        pred_y = y[tr_idx][best_pos]
        acc_1nn = float((pred_y == y[te_idx]).mean())
        return {
            "n_train": int(len(tr_idx)),
            "n_test": int(len(te_idx)),
            "mean_1nn_cosine": round(float(best_sim.mean()), 5),
            "p95_1nn_cosine": round(float(np.percentile(best_sim, 95)), 5),
            "frac_ge_098": round(float((best_sim >= 0.98).mean()), 5),
            "acc_1nn": round(acc_1nn, 5),
        }

    return {
        "naive_stratified": eval_1nn(naive_train_idx, naive_test_idx),
        "group_stratified": eval_1nn(group_train_idx, group_test_idx),
    }


def check_filename_number_correlation(records: list[dict], embeddings: np.ndarray) -> dict:
    """Diagnostic check on whether sequential filename numbers correlate with similarity."""
    by_class: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for idx, rec in enumerate(records):
        m = _NUM_PATTERN.search(Path(rec["filepath"]).stem)
        if m:
            by_class[rec["label"]].append((int(m.group(1)), idx))

    adj_sims: list[float] = []
    rand_sims: list[float] = []
    rng = np.random.default_rng(config.SEED)

    for cls_name, items in by_class.items():
        items.sort(key=lambda x: x[0])
        if len(items) < 5:
            continue
        idxs = [it[1] for it in items]
        nums = [it[0] for it in items]
        for k in range(len(items) - 1):
            if nums[k + 1] - nums[k] == 1:
                adj_sims.append(float(embeddings[idxs[k]] @ embeddings[idxs[k + 1]]))
        for _ in range(min(200, len(items))):
            a, b = rng.choice(idxs, size=2, replace=False)
            rand_sims.append(float(embeddings[a] @ embeddings[b]))

    return {
        "n_adjacent_pairs": len(adj_sims),
        "adjacent_mean_cosine": round(float(np.mean(adj_sims)), 5) if adj_sims else None,
        "within_class_random_mean_cosine": round(float(np.mean(rand_sims)), 5) if rand_sims else None,
    }


def main() -> int:
    args = parse_args()
    seed_everything()
    ensure_dirs()
    logger = setup_logger("audit_leakage_imbalance", config.LOG_DIR / "audit_leakage_imbalance.log")

    records = load_valid_records(args.smoke, logger)
    deduped, exact_dup_rows = deduplicate_exact(records, logger)

    # Save exact duplicates report
    with open(config.AUDIT_DIR / "exact_duplicates.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["sha256", "filepath", "label", "group_size", "cross_label"])
        writer.writeheader()
        writer.writerows(exact_dup_rows)

    # Imbalance table on deduplicated data
    cls_counts = Counter(r["label"] for r in deduped)
    total = len(deduped)
    imbalance_rows = []
    for c in config.CLASS_NAMES:
        cnt = cls_counts[c]
        imbalance_rows.append(
            {
                "class": c,
                "count": cnt,
                "share_pct": round(100.0 * cnt / total, 3) if total else 0.0,
            }
        )
    counts_only = [cls_counts[c] for c in config.CLASS_NAMES]
    imbalance_ratio = round(max(counts_only) / max(1, min(counts_only)), 3)
    with open(config.AUDIT_DIR / "imbalance_table.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["class", "count", "share_pct"])
        writer.writeheader()
        writer.writerows(imbalance_rows)

    # Perceptual hashes + embeddings (cached on disk for fast threshold tuning)
    feat_cache = config.AUDIT_DIR / "audit_features_cache.npz"
    if not args.smoke and args.reuse_cache and feat_cache.exists():
        cached = np.load(feat_cache)
        if len(cached["phash_bytes"]) == len(deduped):
            phash_bytes = cached["phash_bytes"]
            embeddings = cached["embeddings"]
            logger.info("Loaded cached pHashes and embeddings from %s.", feat_cache)
        else:
            phash_bytes, embeddings = compute_phash_and_embeddings(deduped, logger)
            np.savez(feat_cache, phash_bytes=phash_bytes, embeddings=embeddings)
    else:
        phash_bytes, embeddings = compute_phash_and_embeddings(deduped, logger)
        if not args.smoke:
            np.savez(feat_cache, phash_bytes=phash_bytes, embeddings=embeddings)

    pairs, adj = find_near_duplicate_pairs(
        phash_bytes,
        embeddings,
        args.phash_max_hamming,
        args.phash_min_cosine,
        args.phash_tight_hamming,
        args.embed_min_cosine,
        logger,
    )

    # Save top near-duplicate pairs (sorted highest cosine first)
    pairs_sorted = sorted(pairs, key=lambda x: (-x[3], x[2]))
    with open(config.AUDIT_DIR / "near_duplicate_pairs.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["file_a", "label_a", "file_b", "label_b", "phash_hamming", "embed_cosine"],
        )
        writer.writeheader()
        for i, j, h_dist, c_sim in pairs_sorted:
            writer.writerow(
                {
                    "file_a": deduped[i]["filepath"],
                    "label_a": deduped[i]["label"],
                    "file_b": deduped[j]["filepath"],
                    "label_b": deduped[j]["label"],
                    "phash_hamming": h_dist,
                    "embed_cosine": round(c_sim, 5),
                }
            )

    save_contact_sheet(deduped, pairs, config.AUDIT_DIR / "near_dup_contact_sheet.png")

    # Connected components = pseudo-patient groups
    n_groups, group_ids = connected_components(adj, directed=False, return_labels=True)
    group_members: dict[int, list[int]] = defaultdict(list)
    for idx, gid in enumerate(group_ids.tolist()):
        group_members[gid].append(idx)

    group_sizes = sorted([len(m) for m in group_members.values()], reverse=True)
    multi_groups = [s for s in group_sizes if s > 1]
    cross_label_groups = sum(
        1 for members in group_members.values() if len({deduped[m]["label"] for m in members}) > 1
    )

    # Persist deduplicated metadata with group_id for clean_split.py
    with open(config.AUDIT_DIR / "dedup_metadata.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["filepath", "label", "class_idx", "sha256", "group_id"]
        )
        writer.writeheader()
        for rec, gid in zip(deduped, group_ids.tolist()):
            writer.writerow(
                {
                    "filepath": rec["filepath"],
                    "label": rec["label"],
                    "class_idx": rec["class_idx"],
                    "sha256": rec["sha256"],
                    "group_id": gid,
                }
            )

    # Save group summary CSV
    with open(config.AUDIT_DIR / "pseudo_patient_groups.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["group_id", "size", "n_labels", "labels"])
        writer.writeheader()
        for gid, members in sorted(group_members.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            lbls = sorted({deduped[m]["label"] for m in members})
            writer.writerow(
                {
                    "group_id": gid,
                    "size": len(members),
                    "n_labels": len(lbls),
                    "labels": ";".join(lbls),
                }
            )

    # Group size distribution plot
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    size_hist = Counter(group_sizes)
    xs = sorted(size_hist.keys())
    ys = [size_hist[x] for x in xs]
    ax.bar([str(x) for x in xs[:20]], ys[:20], color="#4c78a8")
    ax.set_title(f"Pseudo-Patient Group Size Distribution (total groups={n_groups})")
    ax.set_xlabel("Group Size (images per connected component; top 20 distinct sizes)")
    ax.set_ylabel("Number of Groups")
    ax.set_yscale("log")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(config.AUDIT_DIR / "group_sizes.png")
    plt.close(fig)

    # Leakage probe + sequential filename diagnostic
    probe = run_leakage_probe(deduped, embeddings, group_ids)
    seq_corr = check_filename_number_correlation(deduped, embeddings)

    with open(config.AUDIT_DIR / "leakage_probe.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["split_method", "n_train", "n_test", "mean_1nn_cosine", "p95_1nn_cosine", "frac_ge_098", "acc_1nn"],
        )
        writer.writeheader()
        for method_name, stats in probe.items():
            writer.writerow({"split_method": method_name, **stats})

    phash_only = sum(1 for _, _, h, c in pairs if h <= args.phash_max_hamming and c < args.embed_min_cosine)
    embed_only = sum(1 for _, _, h, c in pairs if h > args.phash_max_hamming and c >= args.embed_min_cosine)
    both_matched = sum(1 for _, _, h, c in pairs if h <= args.phash_max_hamming and c >= args.embed_min_cosine)

    audit_report = {
        "smoke": args.smoke,
        "input_valid_count": len(records),
        "deduped_unique_count": len(deduped),
        "exact_duplicate_files": len(exact_dup_rows),
        "imbalance_ratio": imbalance_ratio,
        "class_counts_after_dedup": {c: cls_counts[c] for c in config.CLASS_NAMES},
        "thresholds": {
            "phash_tight_hamming": args.phash_tight_hamming,
            "phash_max_hamming": args.phash_max_hamming,
            "phash_min_cosine": args.phash_min_cosine,
            "embed_min_cosine": args.embed_min_cosine,
        },
        "near_duplicate_pairs": {
            "total": len(pairs),
            "phash_only": phash_only,
            "embed_only": embed_only,
            "both": both_matched,
        },
        "pseudo_patient_groups": {
            "total_groups": int(n_groups),
            "singleton_groups": int(sum(1 for s in group_sizes if s == 1)),
            "multi_image_groups": len(multi_groups),
            "max_group_size": int(max(group_sizes)) if group_sizes else 0,
            "p90_group_size": float(np.percentile(group_sizes, 90)) if group_sizes else 0.0,
            "top_10_sizes": group_sizes[:10],
            "cross_label_groups": cross_label_groups,
        },
        "leakage_probe": probe,
        "sequential_filename_similarity": seq_corr,
    }
    save_json(audit_report, config.AUDIT_DIR / "audit_report.json")

    lines = [
        "=== AUDIT SUMMARY (audit_leakage_imbalance.py) ===",
        f"Input valid images: {len(records)} -> Deduplicated unique images: {len(deduped)}",
        f"Imbalance ratio (max/min): {imbalance_ratio}",
        "Class counts after exact dedup: " + ", ".join(f"{c}={cls_counts[c]}" for c in config.CLASS_NAMES),
        f"Near-dup pairs (H<={args.phash_tight_hamming} OR (H<={args.phash_max_hamming} & cos>={args.phash_min_cosine}) OR cos>={args.embed_min_cosine}): {len(pairs)} "
        f"(both={both_matched}, phash_only={phash_only}, embed_only={embed_only})",
        f"Pseudo-patient groups: {n_groups} total (singletons={audit_report['pseudo_patient_groups']['singleton_groups']}, "
        f"multi={len(multi_groups)}, max_size={audit_report['pseudo_patient_groups']['max_group_size']}, "
        f"cross_label_groups={cross_label_groups})",
        f"Leakage probe [naive_stratified]: mean_1nn_cos={probe['naive_stratified']['mean_1nn_cosine']}, "
        f"frac>=0.98={probe['naive_stratified']['frac_ge_098']}, 1nn_acc={probe['naive_stratified']['acc_1nn']}",
        f"Leakage probe [group_stratified]: mean_1nn_cos={probe['group_stratified']['mean_1nn_cosine']}, "
        f"frac>=0.98={probe['group_stratified']['frac_ge_098']}, 1nn_acc={probe['group_stratified']['acc_1nn']}",
        f"Sequential filename correlation: adj_cos={seq_corr['adjacent_mean_cosine']} vs "
        f"random_within_class_cos={seq_corr['within_class_random_mean_cosine']} (n={seq_corr['n_adjacent_pairs']})",
    ]
    summary_text = "\n".join(lines)
    (config.AUDIT_DIR / "audit_summary.txt").write_text(summary_text + "\n", encoding="utf-8")
    for line in lines:
        logger.info("%s", line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
