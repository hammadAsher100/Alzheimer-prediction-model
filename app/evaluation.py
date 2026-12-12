"""Read the evaluation bundle without importing or invoking inference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.settings import METRICS_DIR, STAGES

HEADLINES = {
    "accuracy": "Accuracy",
    "macro_f1": "Macro F1",
    "balanced_accuracy": "Balanced accuracy",
    "macro_ovr_auc": "Macro AUC",
}
TABLE_METRICS = {
    **HEADLINES,
    "weighted_f1": "Weighted F1",
    "macro_precision": "Macro precision",
    "macro_recall": "Macro recall",
    "ece": "Calibration error",
    "log_loss": "Log loss",
    "params": "Parameters",
    "model_size_mb": "Weights (MiB)",
    "cpu_latency_p50_ms": "CPU latency p50 (ms)",
    "cpu_latency_p95_ms": "CPU latency p95 (ms)",
}
LOWER_IS_BETTER = {"ece", "log_loss", "params", "model_size_mb", "cpu_latency_p50_ms", "cpu_latency_p95_ms"}


def number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None


def difference(first: Any, second: Any) -> float | None:
    a, b = number(first), number(second)
    return b - a if a is not None and b is not None else None


def percent(value: Any, decimals: int = 1) -> str:
    value = number(value)
    return f"{value:.{decimals}%}" if value is not None else "—"


def points(value: Any) -> str | None:
    value = number(value)
    return f"{100 * value:+.1f} pp" if value is not None else None


class Evaluation:
    """Resolve artifacts using the summary's version and split membership."""

    def __init__(self, directory: Path | None = None) -> None:
        directory = METRICS_DIR if directory is None else directory
        self.directory = directory
        try:
            summary = json.loads((directory / "summary.json").read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeError, ValueError):
            summary = {}
        self.summary = summary if isinstance(summary, dict) else {}
        self.models = self.summary.get("models") or {}
        self.results = self.summary.get("results") or {}

    @property
    def available(self) -> bool:
        return bool(self.results) and bool(self.models)

    def metadata(self, model: str) -> dict:
        return self.models.get(model, {})

    def tag(self, model: str) -> str:
        return str(self.metadata(model).get("tag") or self.summary.get("tag") or "v1")

    def split(self, model: str, split: str) -> dict:
        return self.results.get(split, {}).get(model, {})

    def metrics_path(self, kind: str, model: str, split: str | None = None) -> Path:
        tag = self.tag(model)
        suffix = f"_{tag}" if tag != "v1" else ""
        split_suffix = f"_{split}" if split else ""
        return self.directory / f"{kind}_{model}{suffix}{split_suffix}.csv"

    def read_csv(self, path: Path, columns: tuple[str, ...] = ()) -> pd.DataFrame:
        try:
            if not path.resolve().is_relative_to(self.directory.resolve()):
                return pd.DataFrame()
            table = pd.read_csv(path)
        except (OSError, RuntimeError, UnicodeError, ValueError):
            return pd.DataFrame()
        return table if set(columns).issubset(table.columns) else pd.DataFrame()

    def csv(self, kind: str, model: str, split: str | None = None, columns: tuple[str, ...] = ()) -> pd.DataFrame:
        if model not in self.models or (split and not self.split(model, split)):
            return pd.DataFrame()
        return self.read_csv(self.metrics_path(kind, model, split), columns)

    def per_class(self, model: str, split: str) -> pd.DataFrame:
        required = ("class", "support", "precision", "recall", "recall_ci95_low", "recall_ci95_high", "f1")
        table = self.csv("per_class", model, split, required)
        if table.empty:
            table = pd.DataFrame.from_dict(self.split(model, split).get("per_class", {}), orient="index")
            if table.empty:
                return table
            table = table.rename_axis("class").reset_index()
        return table if set(required).issubset(table.columns) else pd.DataFrame()

    def confusion(self, model: str, split: str, normalised: bool = False) -> pd.DataFrame:
        kind = "normalized" if normalised else "counts"
        table = self.csv("confusion", model, split, ("type", "true_class", *STAGES))
        if not table.empty:
            selected = table.loc[table["type"] == kind].set_index("true_class")
            if set(STAGES).issubset(selected.index) and selected.index.is_unique:
                return selected.loc[list(STAGES), list(STAGES)].apply(pd.to_numeric, errors="coerce")
        key = "confusion_matrix_normalized" if normalised else "confusion_matrix"
        values = self.split(model, split).get(key)
        try:
            return pd.DataFrame(values, index=STAGES, columns=STAGES, dtype=float) if values is not None else pd.DataFrame()
        except (TypeError, ValueError):
            return pd.DataFrame()

    def gallery(self) -> pd.DataFrame:
        """Find only the test thumbnails recorded by this evaluation."""
        if not self.summary.get("misclassified_thumbs_count") or not self.results.get("test"):
            return pd.DataFrame()
        return self.read_csv(self.directory / "thumbs" / "thumbs_manifest.csv", ("thumb", "true_label"))

    def thumbnail(self, name: str) -> Path | None:
        directory = self.directory / "thumbs"
        path = directory / name
        if Path(name).name == name and path.is_file() and path.resolve().is_relative_to(directory.resolve()):
            return path
        return None


