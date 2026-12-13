"""Frozen DINOv2-S/14 probe. Train and validation only, no test image reads."""

import csv
from hashlib import sha256
from pathlib import Path
from time import monotonic

import numpy as np
import timm
import torch
from huggingface_hub import hf_hub_download
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from threadpoolctl import threadpool_limits

import config
from common.preprocess import preprocess_path

MODEL = "vit_small_patch14_dinov2.lvd142m"
REV = "4610ca143709d58a633b6397a74412c2c3842454"
WEIGHT_SHA = "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081"
SPLIT_SHA = "e0886c7307cb648aac31e8441a9235689aac65ff71c8dfec16496e080fd98733"
OUT = Path("outputs/experiments/dinov2")


# Git can check out splits.csv with CRLF or LF. Both represent the same frozen rows.
SPLIT_LF_SHA = "8cfc59e88e0c8ab10f298bf20817a675a654204ee080a3750d8cf363c3fcd500"


def manifest():
    if sha256(config.SPLITS_CSV.read_bytes()).hexdigest() not in (
        SPLIT_SHA,
        SPLIT_LF_SHA,
    ):
        raise ValueError("Unexpected frozen manifest")
    with config.SPLITS_CSV.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    groups = {}
    used = []
    for r in rows:
        split = r["split"]
        if groups.setdefault(r["group_id"], split) != split:
            raise ValueError("Shared group")
        if split not in ("train", "val"):
            continue
        p = Path(r["filepath"])
        if p.parent != Path("Dataset/OriginalDataset", r["label"]):
            raise ValueError(p)
        if (
            config.CLASS_NAMES[int(r["class_idx"])] != r["label"]
            or sha256(p.read_bytes()).hexdigest() != r["sha256"]
        ):
            raise ValueError(f"Label or file mismatch at {p}")
        used.append(r)
    print(
        "Manifest verified:",
        len(groups),
        "isolated groups,",
        len(used),
        "train + val images",
    )
    return used


@torch.inference_mode()
def embeddings(rows, *, cached_only=False):
    cache = config.CACHE_DIR / f"dino224_cls_mean_v1_{REV[:8]}_{SPLIT_SHA[:8]}"
    cache.mkdir(parents=True, exist_ok=True)
    model = None
    start = monotonic()
    blocks = []
    for i in range(0, len(rows), 256):
        block = cache / f"{i}.npy"
        part = rows[i : i + 256]
        if not block.exists():
            if cached_only:
                raise FileNotFoundError(
                    "Run probe_dinov2.py first to populate the embedding cache"
                )
            if model is None:
                weights = Path(
                    hf_hub_download(
                        "timm/" + MODEL, "model.safetensors", revision=REV, token=False
                    )
                )
                if sha256(weights.read_bytes()).hexdigest() != WEIGHT_SHA:
                    raise ValueError("Unexpected pretrained weights")
                model = timm.create_model(
                    MODEL,
                    pretrained=True,
                    img_size=224,
                    num_classes=0,
                    pretrained_cfg_overlay={"file": str(weights)},
                ).eval()
            batches = []
            for j in range(0, len(part), 12):
                x = torch.stack(
                    [preprocess_path(r["filepath"], 224) for r in part[j : j + 12]]
                )
                z = model.forward_features(x)
                batches.append(
                    torch.cat(
                        (z[:, 0], z[:, model.num_prefix_tokens :].mean(1)), 1
                    ).numpy()
                )
            tmp = block.with_suffix(".tmp.npy")
            np.save(tmp, np.concatenate(batches))
            tmp.replace(block)
        a = np.load(block, allow_pickle=False)
        if a.shape != (len(part), 768) or not np.isfinite(a).all():
            raise ValueError(block)
        blocks.append(a)
        print(f"{i + len(part)}/{len(rows)} {monotonic() - start:.1f}s")
    return np.concatenate(blocks)


def probe(rows, features):
    train = np.array([r["split"] == "train" for r in rows])
    y = np.array([int(r["class_idx"]) for r in rows])
    OUT.mkdir(exist_ok=True, parents=True)
    results = []
    for name, x in (("CLS", features[:, :384]), ("CLS+mean", features)):
        for head, estimator in (
            ("logistic", LogisticRegression(C=0.1, max_iter=2000)),
            ("linear_svm", LinearSVC(C=0.01, max_iter=10000, random_state=42)),
            ("rbf_svm", SVC(C=10, gamma="scale")),
        ):
            model = make_pipeline(StandardScaler(), estimator)
            model.fit(x[train], y[train])
            pred = model.predict(x[~train])
            truth = y[~train]
            cm = confusion_matrix(truth, pred)
            result = dict(
                features=name,
                head=head,
                split="val",
                n=len(pred),
                accuracy=accuracy_score(truth, pred),
                macro_f1=f1_score(truth, pred, average="macro"),
                balanced_accuracy=balanced_accuracy_score(truth, pred),
                moderate_recall=cm[-1, -1] / cm[-1].sum(),
                confusion=cm.tolist(),
            )
            print(result)
            results.append(result)
    with (OUT / "validation.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(sorted(results, key=lambda r: -r["macro_f1"]))


if __name__ == "__main__":
    torch.set_num_threads(6)
    torch.manual_seed(42)
    rows = manifest()
    features = embeddings(rows)
    with threadpool_limits(limits=2):
        probe(rows, features)
