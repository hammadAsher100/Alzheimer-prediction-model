"""Validation-only experiments. Run after probe_dinov2.py, sequentially on CPU."""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path
from time import monotonic

import numpy as np
from PIL import Image, ImageEnhance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
import torch.nn.functional as F

import config
import inference
from app.scan import Scan
from common.dataset import CachedMRIDataset
from common.preprocess import (
    BatchedTrainAugment,
    build_tta_views,
    preprocess_pil,
    preprocess_uint8_tensor,
)
from probe_dinov2 import manifest, embeddings

OUT = config.OUTPUT_DIR / "experiments" / "originals"
START = monotonic()


def log(*args):
    print(round(monotonic() - START), "s", *args, flush=True)


def save(name, rows):
    path = OUT / (name + ".csv")
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def published(rows, key):
    path = config.OUTPUT_DIR / "metrics" / f"predictions_{key}_v2_val.csv"
    with path.open(encoding="utf-8-sig") as f:
        records = list(csv.DictReader(f))
    if [(r["path"], r["true_label"]) for r in records] != [
        (r["filepath"], r["label"]) for r in rows
    ]:
        raise ValueError("Prediction order mismatch")
    return np.array([[float(r["p_" + c]) for c in config.CLASS_NAMES] for r in records])


def metrics(name, y, p):
    if p.shape != (len(y), 4) or not np.allclose(p.sum(1), 1, atol=1e-5):
        raise ValueError(name)
    pred = p.argmax(1)
    cm = confusion_matrix(y, pred, labels=range(4))
    result = dict(
        candidate=name,
        split="val",
        n=len(y),
        accuracy=accuracy_score(y, pred),
        macro_f1=f1_score(y, pred, average="macro"),
        balanced_accuracy=balanced_accuracy_score(y, pred),
        moderate_recall=cm[3, 3] / cm[3].sum(),
        confusion=cm.tolist(),
    )
    log(name, "accuracy %.4f F1 %.4f" % (result["accuracy"], result["macro_f1"]))
    return result


@torch.no_grad()
def predict(model, images):
    probs = []
    for batch in images.split(24):
        x = batch.contiguous(memory_format=torch.channels_last)
        probs.append(
            torch.stack([model(v).softmax(1) for v in build_tta_views(x)]).mean(0)
        )
    return torch.cat(probs).numpy()


def stress(rows, val, base):
    # Deterministic proportional sample. Each scan is its own control.
    rng = np.random.default_rng(42)
    idx = np.concatenate(
        [
            rng.choice(np.flatnonzero(val.labels == k), n, replace=False)
            for k, n in enumerate((64, 45, 17, 2))
        ]
    )
    images = []
    for i in idx:
        contents = Path(rows[i]["filepath"]).read_bytes()
        image = Scan(
            label="upload", token=sha256(contents).hexdigest(), contents=contents
        ).image()
        if not torch.equal(
            preprocess_pil(image, 160),
            preprocess_uint8_tensor(torch.from_numpy(val.images[i]), 160),
        ):
            raise ValueError("Upload and cache differ")
        images.append(image)
    log("Upload/cache parity", len(images))
    checks = {
        "unchanged": lambda im: im,
        "rotation_7deg": lambda im: im.rotate(7, resample=Image.Resampling.BILINEAR),
        "shift_right_8px": lambda im: im.transform(
            im.size, Image.Transform.AFFINE, (1, 0, -8, 0, 1, 0)
        ),
        "brightness_80pct": lambda im: ImageEnhance.Brightness(im).enhance(0.8),
        "zoom_out_10pct": lambda im: im.transform(
            im.size,
            Image.Transform.AFFINE,
            (1 / 0.9, 0, -im.width / 18, 0, 1 / 0.9, -im.height / 18),
            Image.Resampling.BILINEAR,
        ),
    }
    report = []
    for key, loader in (("A", inference.load_model1), ("B", inference.load_model2)):
        model, _ = loader(tag="v2", device="cpu")
        model.to(memory_format=torch.channels_last)
        ref = base[key][idx].argmax(1)
        for name, change in checks.items():
            p = predict(
                model, torch.stack([preprocess_pil(change(im), 160) for im in images])
            )
            flips = int((p.argmax(1) != ref).sum())
            if name == "unchanged" and flips:
                raise ValueError("v2 prediction parity failed")
            report.append(
                {
                    **metrics(key + "_" + name, val.labels[idx], p),
                    "changed_predictions": flips,
                }
            )
            save("stress_sample", report)
        del model


def objective(logits, targets, ordinal):
    loss = F.cross_entropy(logits, targets)
    if ordinal:
        # Ranked probability score penalizes errors across more stage boundaries.
        delta = logits.softmax(1).cumsum(1)[:, :-1] - targets.cumsum(1)[:, :-1]
        loss = loss + delta.square().sum(1).mean()
    return loss


def fine_tune(train, val, ordinal, record):
    name = "mixup_ordinal" if ordinal else "mixup"
    model, _ = inference.load_model1(tag="v2", device="cpu")
    model.requires_grad_(False)
    model.stages[-1].requires_grad_(True)
    model.head.requires_grad_(True)
    model.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(
        [
            {"params": model.stages[-1].parameters(), "lr": 2e-5},
            {"params": model.head.parameters(), "lr": 8e-5},
        ],
        weight_decay=0.08,
    )
    augment = BatchedTrainAugment(
        max_degrees=7,
        max_translate=0.04,
        scale_range=(0.92, 1.08),
        brightness_contrast=0.15,
        noise_std_max=0.015,
    )
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    for epoch in range(1, 3):
        model.train()
        for ids in torch.randperm(len(train)).split(32):
            x = augment(torch.from_numpy(train.images[ids.numpy()]))
            targets = F.one_hot(torch.from_numpy(train.labels[ids.numpy()]), 4).float()
            perm = torch.randperm(len(ids))
            lam = float(rng.beta(0.2, 0.2))
            mixed = lam * x + (1 - lam) * x[perm]
            soft = lam * targets + (1 - lam) * targets[perm]
            opt.zero_grad(set_to_none=True)
            features = model.forward_pre_logits(
                mixed.contiguous(memory_format=torch.channels_last)
            )
            logits = model.head.fc(F.dropout(features, p=0.15, training=True))
            loss = objective(logits, soft, ordinal)
            loss.backward()
            opt.step()
        model.eval()
        log(name, epoch, "validating with six views")
        p = predict(model, preprocess_uint8_tensor(torch.from_numpy(val.images), 160))
        key = f"{name}_epoch{epoch}"
        torch.save(model.state_dict(), OUT / (key + ".pt"))
        record(key, p)
    del model


@torch.no_grad()
def hybrid_features(ds):
    file = config.CACHE_DIR / f"experiment_B_665121d1_{ds.split}.npy"
    if file.exists():
        return np.load(file)
    model, _ = inference.load_model2(tag="v2", device="cpu")
    model.to(memory_format=torch.channels_last)
    chunks = []
    for batch in torch.from_numpy(ds.images).split(24):
        x = preprocess_uint8_tensor(batch, 160).contiguous(
            memory_format=torch.channels_last
        )
        _, a, b = model.forward_features(x)
        chunks.append(torch.cat((a.mean((-2, -1)), b.mean((-2, -1))), 1))
    result = torch.cat(chunks).numpy()
    tmp = file.with_suffix(".tmp.npy")
    np.save(tmp, result)
    tmp.replace(file)
    return result


def fusion(rows, train, val, record):
    log("Extracting frozen Model B branch features")
    cnn = np.concatenate([hybrid_features(ds) for ds in (train, val)])
    dino = embeddings(rows, cached_only=True)
    dino = np.concatenate(
        [dino[[r["split"] == split for r in rows]] for split in ("train", "val")]
    )
    with threadpool_limits(limits=2):
        combined = np.column_stack([cnn, dino])
        for name, x in (
            ("B_linear", cnn),
            ("B_DINO_linear", combined),
        ):
            pipe = make_pipeline(
                StandardScaler(), LogisticRegression(C=0.1, max_iter=1500)
            )
            pipe.fit(x[: len(train)], train.labels)
            record(name, pipe.predict_proba(x[len(train) :]))
        # Reproduce the earlier class-balanced extra head, then add DINO features.
        for name, matrix in (("B_balanced", cnn), ("B_DINO_balanced", combined)):
            balanced = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=1.0, class_weight="balanced", max_iter=1000, random_state=42
                ),
            )
            balanced.fit(matrix[: len(train)], train.labels)
            np.savez(
                config.CACHE_DIR / f"{name}_head.npz",
                mean=balanced[0].mean_,
                scale=balanced[0].scale_,
                coef=balanced[1].coef_,
                intercept=balanced[1].intercept_,
                classes=balanced[1].classes_,
            )
            record(name, balanced.predict_proba(matrix[len(train) :]))
        # Dropout fusion head on the same three frozen branches.
        torch.manual_seed(42)
        scaler = StandardScaler().fit(combined[: len(train)])
        features = torch.from_numpy(scaler.transform(combined))
        labels = torch.from_numpy(train.labels)
        head = torch.nn.Sequential(
            torch.nn.Dropout(0.3), torch.nn.Linear(features.shape[1], 4)
        )
        opt = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.05)
        for _ in range(8):
            for idx in torch.randperm(len(train)).split(64):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(
                    head(features[idx]), labels[idx], label_smoothing=0.05
                )
                loss.backward()
                opt.step()
        head.eval()
        with torch.no_grad():
            record("B_DINO_dropout", head(features[len(train) :]).softmax(1).numpy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed experiments in the local cache",
    )
    args = parser.parse_args()
    torch.set_num_threads(6)
    OUT.mkdir(exist_ok=True, parents=True)
    refs = json.loads((config.OUTPUT_DIR / "metrics/summary.json").read_text())[
        "models"
    ]
    for ref in refs.values():
        if sha256(Path(ref["checkpoint"]).read_bytes()).hexdigest() != ref["sha256"]:
            raise ValueError("Unexpected v2 weights")
    rows = manifest()
    vr = [r for r in rows if r["split"] == "val"]
    train, val = (CachedMRIDataset(s, 160) for s in ("train", "val"))
    for ds in (train, val):
        if not np.array_equal(
            ds.labels, [int(r["class_idx"]) for r in rows if r["split"] == ds.split]
        ):
            raise ValueError("Cache order mismatch")
    base = {"A": published(vr, "model1"), "B": published(vr, "model2")}
    scores = {}
    probs = {}
    cache = config.CACHE_DIR / "originals_val_v1"
    cache.mkdir(exist_ok=True)

    def record(key, p):
        scores[key] = metrics(key, val.labels, p)
        probs[key] = p
        np.save(cache / f"{key}.npy", p)
        save("validation", sorted(scores.values(), key=lambda r: -r["macro_f1"]))

    def reuse(keys):
        if not args.resume or not all((cache / f"{k}.npy").is_file() for k in keys):
            return False
        for k in keys:
            record(k, np.load(cache / f"{k}.npy"))
        return True

    for name, p in base.items():
        record(name, p)
    if not (
        args.resume
        and (cache / "stress.done").exists()
        and (OUT / "stress_sample.csv").exists()
    ):
        stress(vr, val, base)
        (cache / "stress.done").touch()
    for ordinal in (False, True):
        prefix = "mixup_ordinal" if ordinal else "mixup"
        if not reuse([prefix + "_epoch1", prefix + "_epoch2"]):
            log("Starting", prefix)
            fine_tune(train, val, ordinal, record)
    if not (config.CACHE_DIR / "B_DINO_balanced_head.npz").exists() or not reuse(
        ["B_linear", "B_DINO_linear", "B_balanced", "B_DINO_balanced", "B_DINO_dropout"]
    ):
        fusion(rows, train, val, record)
    best = max(
        (k for k in scores if k not in base), key=lambda k: scores[k]["macro_f1"]
    )
    for other in dict.fromkeys(("A", "B_linear", best)):
        for percent in (25, 50, 75):
            weight = percent / 100
            record(
                f"B_{percent}pct_plus_{other}",
                weight * base["B"] + (1 - weight) * probs[other],
            )
    # Paired group bootstrap, descriptive only after selecting on this same split.
    _, group = np.unique([r["group_id"] for r in vr], return_inverse=True)
    sizes = np.bincount(group)
    rng = np.random.default_rng(42)
    draws = rng.integers(len(sizes), size=(2000, len(sizes)))
    comparisons = []
    for ref in ("B", "B_balanced"):
        wins = (probs[best].argmax(1) == val.labels).astype(int)
        diff = wins - (probs[ref].argmax(1) == val.labels)
        delta = np.bincount(group, weights=diff)[draws].sum(1) / sizes[draws].sum(1)
        low, high = np.quantile(delta, [0.025, 0.975])
        comparisons.append(
            dict(
                split="val",
                candidate=best,
                reference=ref,
                groups=len(sizes),
                gained=int((diff > 0).sum()),
                lost=int((diff < 0).sum()),
                accuracy_delta=diff.mean(),
                ci95_low=low,
                ci95_high=high,
            )
        )
    save("group_bootstrap", comparisons)
    log("Finished validation only")


if __name__ == "__main__":
    main()
