"""Local, interactive severity and confidence components."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from html import escape
from PIL import Image
import streamlit as st

from app.layout import image_uri
from app.settings import ACCENT, MODEL_COLORS, MODEL_NAMES, STAGE_COLORS, stage_name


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
        '<p>Running prediction…</p></div>'
    )
