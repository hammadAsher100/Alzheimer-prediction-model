"""Cached uint8 dataset & DataLoader helpers (num_workers=0, train-only sampler/weights)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler

import config
from common.preprocess import ImageSizeType, image_size_tag, parse_image_size


class CachedMRIDataset(Dataset):
    """Dataset backed by pre-resized uint8 .npy tensors created by cache_dataset.py."""

    def __init__(
        self,
        split: str,
        image_size: ImageSizeType = config.IMAGE_SIZE,
        smoke: bool = False,
        cache_dir: Path = config.CACHE_DIR,
    ) -> None:
        tag = image_size_tag(image_size)
        suffix = "_smoke" if smoke else ""
        img_path = cache_dir / f"{split}_images_{tag}{suffix}.npy"
        lbl_path = cache_dir / f"{split}_labels_{tag}{suffix}.npy"
        if not img_path.exists() or not lbl_path.exists():
            raise FileNotFoundError(
                f"Missing cache files {img_path} / {lbl_path}. Run cache_dataset.py --image-size {tag} first."
            )
        self.images = np.load(img_path)  # (N, 3, H, W) uint8
        self.labels = np.load(lbl_path)  # (N,) int64
        self.split = split
        self.image_size = parse_image_size(image_size)

    def __len__(self) -> int:
        return int(len(self.labels))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = torch.from_numpy(self.images[idx].copy())
        lbl = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return img, lbl


def compute_class_weights(
    labels: Sequence[int] | np.ndarray,
    num_classes: int = config.NUM_CLASSES,
) -> torch.Tensor:
    """Compute class weights proportional to 1 / sqrt(freq), normalized to mean 1.0."""
    arr = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(arr, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    weights = 1.0 / np.sqrt(counts)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def make_dataloader(
    dataset: Dataset,
    batch_size: int = config.BATCH_SIZE,
    is_train: bool = False,
    use_weighted_sampler: bool = False,
    labels_for_sampler: Sequence[int] | np.ndarray | None = None,
    seed: int = config.SEED,
) -> DataLoader:
    """Create deterministic DataLoader with num_workers=0."""
    gen = torch.Generator()
    gen.manual_seed(seed)

    sampler = None
    shuffle = is_train
    if is_train and use_weighted_sampler:
        if labels_for_sampler is None:
            raise ValueError("labels_for_sampler required when use_weighted_sampler=True")
        lbl_arr = np.asarray(labels_for_sampler, dtype=np.int64)
        counts = np.maximum(np.bincount(lbl_arr, minlength=config.NUM_CLASSES).astype(np.float64), 1.0)
        sample_weights = 1.0 / counts[lbl_arr]
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(lbl_arr),
            replacement=True,
            generator=gen,
        )
        shuffle = False

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
        generator=gen if shuffle else None,
        drop_last=False,
    )


def make_subset_dataloader(
    dataset: CachedMRIDataset,
    indices: Sequence[int],
    batch_size: int = config.BATCH_SIZE,
    is_train: bool = False,
    use_weighted_sampler: bool = False,
    seed: int = config.SEED,
) -> DataLoader:
    """Create a DataLoader over a subset (e.g., for 5-fold CV or 8-batch overfit check)."""
    sub = Subset(dataset, list(indices))
    sub_labels = dataset.labels[list(indices)]
    return make_dataloader(
        sub,
        batch_size=batch_size,
        is_train=is_train,
        use_weighted_sampler=use_weighted_sampler,
        labels_for_sampler=sub_labels,
        seed=seed,
    )
