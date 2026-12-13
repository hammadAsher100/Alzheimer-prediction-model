"""Local, interactive severity and Grad-CAM components."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from html import escape
import json
import string

import numpy as np
from PIL import Image
import streamlit as st
import streamlit.components.v1 as components

from app.layout import image_uri
from app.settings import ACCENT, APP_DIR, MODEL_COLORS, MODEL_NAMES, STAGE_COLORS, stage_name


def severity_scale(classes: Sequence[str], predictions: Mapping[str, str]) -> None:
    classes = list(classes)
    markers = []
    legend = []
    for position, (model, stage) in enumerate(predictions.items()):
        if stage not in classes:
            continue
        offset = (classes.index(stage) + 0.5) * 100 / len(classes)
        color = ACCENT if len(predictions) == 1 else MODEL_COLORS[model]
        label = f"{MODEL_NAMES[model]} predicts {stage_name(stage)}"
        markers.append(
            f'<span class="severity-needle needle-{position}" style="--stage-left:{offset:.2f}%;--needle-color:{color}" '
            f'title="{escape(label)}"></span>'
        )
        if len(predictions) > 1:
            legend.append(f'<span><i style="--needle-color:{color}"></i>{escape(label)}</span>')
    segments = "".join(
        f'<span style="--stage-color:{STAGE_COLORS.get(stage, ACCENT)}">{escape(stage_name(stage))}</span>'
        for stage in classes
    )
    aria = "; ".join(f"{MODEL_NAMES[key]} predicts {stage_name(stage)}" for key, stage in predictions.items())
    st.html(
        f'<div class="severity-gauge" role="img" aria-label="{escape(aria)}">'
        f'<div class="severity-rail">{"".join(markers)}</div>'
        f'<div class="severity-labels" style="--stage-count:{len(classes)}">{segments}</div>'
        f'<div class="severity-legend">{"".join(legend)}</div></div>'
    )


def confidence_meters(result: dict) -> None:
    meters = (
        ("Confidence", result["confidence"], "Probability assigned to the predicted stage"),
        ("Uncertainty", result["normalized_entropy"], "Normalised Shannon entropy"),
        ("Top-2 margin", result["top2_margin"], "Difference between the two highest probabilities"),
    )
    rows = "".join(
        f'<div class="confidence-row"><div><span>{label}</span><strong>{score:.1%}</strong></div>'
        f'<meter aria-label="{label}" min="0" max="1" value="{max(0.0, min(1.0, score)):.6f}"></meter>'
        f'<small>{explanation}</small></div>'
        for label, score, explanation in meters
    )
    st.html(f'<div class="confidence-meters">{rows}</div>')


def scan_sweep(image: Image.Image) -> str:
    preview = image.convert("RGB")
    preview.thumbnail((350, 270))
    return (
        '<div class="pending-scan" role="status" aria-live="polite">'
        f'<img src="{image_uri(preview, "JPEG")}" alt="">'
        '<p>Running prediction and Grad-CAM…</p></div>'
    )


def gradcam_view(cam: dict | None) -> None:
    if cam is None:
        st.info("Grad-CAM is unavailable for this run.", icon=":material/info:")
        return
    gray = Image.fromarray(np.round(np.clip(cam["gray_image"], 0, 1) * 255).astype(np.uint8))
    heat = Image.fromarray(cam["overlay_rgb"])
    assets = {"base": image_uri(gray), "heat": image_uri(heat)}
    template = string.Template((APP_DIR / "gradcam.html").read_text(encoding="utf-8"))
    components.html(template.substitute(assets=json.dumps(assets)), height=389, scrolling=False)


def cam_difference(first: dict | None, second: dict | None) -> None:
    if first is None or second is None:
        st.info("The difference map needs a Grad-CAM from each model.", icon=":material/info:")
        return
    a, b = (Image.fromarray(np.asarray(cam["heatmap"], dtype=np.float32)) for cam in (first, second))
    size = (max(a.width, b.width), max(a.height, b.height))
    if a.size != size:
        a = a.resize(size, Image.Resampling.BILINEAR)
    if b.size != size:
        b = b.resize(size, Image.Resampling.BILINEAR)
    difference = np.clip(np.abs(np.asarray(b) - np.asarray(a)), 0, 1)
    low = np.array([9, 11, 14])
    high = np.array([245, 166, 35])
    shade = np.round(low + difference[..., None] * (high - low)).astype(np.uint8)
    st.html(
        '<figure class="cam-change">'
        f'<img src="{image_uri(Image.fromarray(shade))}" alt="Absolute difference between the two Grad-CAM maps">'
        '<div class="cam-change-ramp" aria-hidden="true"></div><figcaption><span>0 · same</span><span>1 · largest difference</span></figcaption></figure>'
    )
