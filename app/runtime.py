"""Coordinate interactive runs while keeping all model work in inference.py."""

from __future__ import annotations

import logging
import hashlib
import json
from threading import Lock
from typing import Any

from PIL import Image
import streamlit as st

from app.settings import MODEL_NAMES, METRICS_DIR, ROOT, STAGES

LOGGER = logging.getLogger(__name__)


@st.cache_resource(show_spinner=False)
def _load_model(key: str) -> tuple[Any, dict, Lock]:
    import torch

    import inference

    torch.set_num_threads(2)
    loader = {"model1": inference.load_model1, "model2": inference.load_model2}[key]
    summary = json.loads((METRICS_DIR / "summary.json").read_text(encoding="utf-8"))
    record = summary["models"][key]
    path = ROOT / "models" / f"{key}_{record['tag']}.pt"
    if path != ROOT / record["checkpoint"] or hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError("Checkpoint does not match the evaluated release")
    model, metadata = loader(path, device="cpu")
    if (list(metadata["image_size"]) != record["image_size"] or tuple(metadata["class_names"]) != STAGES
            or metadata["tag"] != record["tag"] or summary["tta"] is not True):
        raise ValueError("Inference configuration does not match the evaluated release")
    return model, metadata, Lock()


def results_ready(keys: tuple[str, ...]) -> bool:
    cache = st.session_state.get("scan_results", {})
    return all(key in cache for key in keys)


def run_models(image: Image.Image, keys: tuple[str, ...]) -> dict:
    results = st.session_state.setdefault("scan_results", {})
    for key in keys:
        if key in results:
            continue
        try:
            model, meta, lock = _load_model(key)
            import inference
        except Exception as exc:
            LOGGER.warning("Could not load %s (%s)", key, type(exc).__name__)
            st.cache_resource.clear()
            st.error(
                f"{MODEL_NAMES[key]} could not be loaded. Check that its checkpoint is installed and try selecting the scan again.",
                icon=":material/error:",
            )
            st.stop()
        options = {"image_size": meta["image_size"], "class_names": meta["class_names"]}
        try:
            with lock:
                prediction = inference.predict_single(model, image, tta=True, **options)
        except Exception as exc:
            LOGGER.warning("Prediction failed for %s (%s)", key, type(exc).__name__)
            st.error(f"{MODEL_NAMES[key]} could not process this scan. Try a different image.", icon=":material/error:")
            st.stop()
        results[key] = {"prediction": prediction, "meta": meta}
    return {key: results[key] for key in keys}

