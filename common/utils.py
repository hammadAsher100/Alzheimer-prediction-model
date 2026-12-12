"""Shared utilities: seeding, hashing, atomic checkpoints, logging, JSON I/O."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

import config


def ensure_dirs() -> None:
    """Create all standard working and output directories."""
    for d in (
        config.DATA_WORK_DIR,
        config.CACHE_DIR,
        config.OUTPUT_DIR,
        config.AUDIT_DIR,
        config.LOG_DIR,
        config.DEMO_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def seed_everything(seed: int = config.SEED) -> None:
    """Fix RNG seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sha256_file(path: Path, chunk_size: int = 65536) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def save_json(data: Any, path: Path) -> None:
    """Write JSON formatted with indentation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)


def load_json(path: Path) -> Any:
    """Read JSON from disk."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_checkpoint(state: dict[str, Any], path: Path) -> None:
    """Atomically save a PyTorch checkpoint so interrupted runs remain resumable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp_path)
    os.replace(tmp_path, path)


def load_checkpoint(path: Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Load a PyTorch checkpoint safely."""
    return torch.load(path, map_location=map_location, weights_only=False)


def setup_logger(name: str, log_file: Path | None = None) -> logging.Logger:
    """Configure a console (+ optional file) logger."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    return logger


def assert_original_dataset_only(path: Path) -> None:
    """Guardrail ensuring no augmented dataset files are ever read."""
    resolved = path.resolve()
    aug_resolved = config.AUGMENTED_DIR.resolve()
    if resolved == aug_resolved or aug_resolved in resolved.parents:
        raise ValueError(f"Refusing to access forbidden augmented dataset path: {resolved}")
