"""Train-only outline template, foreground normalization and validation robustness probes."""

import csv

import numpy as np
from PIL import Image, ImageEnhance
from scipy import ndimage
from scipy.special import softmax
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

import config
from probe_dinov2 import manifest
from probe_originals import log, metrics

OUT = config.OUTPUT_DIR / "experiments" / "spatial"
CACHE = config.CACHE_DIR / "spatial_v1"
SIZE = 160
ANGLES = np.arange(-12, 13, 2)
CHECKS = ("rotation_7deg", "shift_right_8px", "brightness_80pct", "zoom_out_10pct")


def save(name, rows):
    path = OUT / (name + ".csv")
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def transformed(im):
    yield im.rotate(7, resample=Image.Resampling.BILINEAR)
    yield im.transform(im.size, Image.Transform.AFFINE, (1, 0, -8, 0, 1, 0))
    yield ImageEnhance.Brightness(im).enhance(0.8)
    yield im.transform(
        im.size,
        Image.Transform.AFFINE,
        (1 / 0.9, 0, -im.width / 18, 0, 1 / 0.9, -im.height / 18),
        Image.Resampling.BILINEAR,
    )


def resized(im):
    return np.asarray(im.convert("L").resize((SIZE, SIZE), Image.Resampling.BILINEAR))


def inputs():
    rows = manifest()
    rows.sort(key=lambda r: r["split"] == "val")
    n = sum(r["split"] == "train" for r in rows)
    y = np.array([int(r["class_idx"]) for r in rows])
    rng = np.random.default_rng(42)
    idx = np.concatenate(
        [
            rng.choice(np.flatnonzero(y[n:] == k), count, replace=False)
            for k, count in enumerate((64, 45, 17, 2))
        ]
    )
    extra = np.empty((len(CHECKS), len(idx), SIZE, SIZE), np.uint8)
    raster = np.empty((len(rows) + len(CHECKS) * len(idx), SIZE, SIZE), np.uint8)
    selected = {n + i: j for j, i in enumerate(idx)}
    for i, r in enumerate(rows):
        with Image.open(r["filepath"]) as im:
            raster[i] = resized(im)
            if i in selected:
                extra[:, selected[i]] = [resized(t) for t in transformed(im)]
    raster[len(rows) :] = extra.reshape(-1, SIZE, SIZE)
    return rows, n, y, idx, raster


def foreground(a):
    # Fill the outline so dark internal structures retain their original intensities.
    threshold = max(8, int(np.percentile(a, 95) * 0.08))
    labels, _ = ndimage.label(a > threshold)
    counts = np.bincount(labels.ravel())
    if len(counts) < 2 or counts[1:].max() < a.size * 0.1:
        raise ValueError("Insufficient foreground for outline alignment")
    mask = ndimage.binary_fill_holes(labels == 1 + counts[1:].argmax())
    y, x = np.nonzero(mask)
    return mask, np.array(
        [x.mean(), y.mean(), np.sqrt(len(x)), np.percentile(a[mask], 95)]
    )


def affine(image, source, target, angle, scale):
    # PIL samples source coordinates. Account for the 176x208 to square resize.
    c = np.cos(np.deg2rad(angle)) * scale
    s = np.sin(np.deg2rad(angle)) * scale
    m = np.array([[c, -s * 208 / 176], [s * 176 / 208, c]])
    offset = source[:2] + 0.5 - m @ (target[:2] + 0.5)
    coeff = np.column_stack((m, offset)).ravel()
    return image.transform(
        image.size, Image.Transform.AFFINE, coeff, Image.Resampling.BILINEAR
    )


def fit_reference(train):
    total = np.zeros((SIZE, SIZE), np.float32)
    stats = []
    for a in train:
        mask, info = foreground(a)
        total += mask
        stats.append(info)
    target = np.median(stats, axis=0)
    template = Image.fromarray(total / len(train))
    bank = np.stack(
        [
            np.asarray(
                affine(template, target, target, -angle, 1).resize(
                    (64, 64), Image.Resampling.BILINEAR
                )
            )
            for angle in ANGLES
        ]
    )
    return target, bank


def variants(a, target, bank):
    mask, info = foreground(a)
    cleaned = np.where(mask, a, 0).astype(np.uint8)
    norm = (
        np.clip(
            cleaned.astype(np.float32) * np.clip(target[3] / info[3], 0.7, 1.5), 0, 255
        )
        .round()
        .astype(np.uint8)
    )
    # Avoid interpolating well-centered, near-native scans unnecessarily.
    src = info.copy()
    src[:2] = np.where(abs(src[:2] - target[:2]) < 2, target[:2], src[:2])
    scale = np.clip(info[2] / target[2], 0.78, 1.2)
    if abs(scale - 1) < 0.04:
        scale = 1.0
    centered = affine(Image.fromarray(mask.astype(np.float32)), src, target, 0, scale)
    small = np.asarray(centered.resize((64, 64), Image.Resampling.BILINEAR))
    distance = ((bank - small) ** 2).mean(axis=(1, 2))
    angle = ANGLES[distance.argmin()]
    if distance.min() > 0.92 * distance[len(ANGLES) // 2]:
        angle = 0
    aligned = np.asarray(affine(Image.fromarray(norm), src, target, angle, scale))
    return cleaned, norm, aligned


def report(name, y, idx, probs, scores, stress):
    p = probs[: len(y)]
    scores.append(metrics(name, y, p))
    ref = p[idx].argmax(1)
    altered = probs[len(y) :].reshape(len(CHECKS), len(idx), 4)
    for key, q in zip(("unchanged", *CHECKS), [p[idx], *altered]):
        pred = q.argmax(1)
        stress.append(
            dict(
                candidate=name,
                condition=key,
                n=len(idx),
                accuracy=(pred == y[idx]).mean(),
                changed_predictions=int((pred != ref).sum()),
            )
        )
    prefix = "pixels_" if name.startswith("pixels_") else ""
    save(prefix + "validation", sorted(scores, key=lambda r: -r["macro_f1"]))
    save(prefix + "stress_sample", stress)
    np.save(CACHE / f"{name}_prob.npy", probs)


def build(rows, n, images):
    # A matched low-resolution pixel SVM isolates preprocessing effects.
    target, bank = fit_reference(images[:n])
    np.savez(CACHE / "reference.npz", target=target, bank=bank)
    log("Train-only template", target)
    aligned = np.lib.format.open_memmap(
        CACHE / "aligned.npy", mode="w+", dtype=np.uint8, shape=images.shape
    )
    x = np.empty((4, len(images), 32 * 32), np.float32)
    for i, a in enumerate(images):
        clean, norm, aligned[i] = variants(a, target, bank)
        for j, view in enumerate((a, clean, norm, aligned[i])):
            x[j, i] = np.asarray(
                Image.fromarray(view).resize((32, 32), Image.Resampling.BILINEAR)
            ).ravel()
        if (i + 1) % 1500 == 0:
            log("Prepared", i + 1)
    aligned.flush()
    np.save(CACHE / "raw.npy", images)
    np.save(CACHE / "pixels.npy", x)
    (CACHE / "ready").write_text(str(len(rows)))


def pixel_probe(x, n, y):
    x = x / 255
    d = (x * x).sum(1)
    distances = np.maximum(d[:, None] + d[:n] - 2 * (x @ x[:n].T), 0)
    bandwidth = np.median(distances[:n:8, :n:8])
    kernel = np.exp(-distances / bandwidth)
    clf = SVC(C=10, kernel="precomputed", class_weight="balanced")
    clf.fit(kernel[:n], y[:n])
    # Decision function ranks classes, its softmax is only a score for argmax.
    return softmax(clf.decision_function(kernel[n:]), axis=1)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    rows, n, y, idx, images = inputs()
    log(
        "Loaded train, validation and diagnostic copies",
        n,
        len(y) - n,
        len(images) - len(y),
    )
    build(rows, n, images)
    del images
    scores, stress = [], []
    x = np.load(CACHE / "pixels.npy", mmap_mode="r")
    with threadpool_limits(limits=4):
        for i, name in enumerate(("raw", "masked", "normalized", "aligned")):
            p = pixel_probe(x[i], n, y)
            report("pixels_" + name, y[n:], idx, p, scores, stress)


if __name__ == "__main__":
    main()
