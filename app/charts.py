"""Plotly chart styling and visualisations shared by the lightbox pages."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.settings import (
    ACCENT, INK, LINE, MODEL_COLORS, MODEL_KEYS, MODEL_NAMES, MUTED, STAGE_COLORS,
    STAGE_SHORT, SURFACE, stage_name,
)

FONT = "Inter, system-ui, sans-serif"
MONO = "IBM Plex Mono, Consolas, monospace"
PROBABILITY_AXIS = {"range": [0, 1.02], "tickformat": ".0%", "dtick": 0.25}


def figure(height: int = 285, **layout) -> go.Figure:
    chart = go.Figure()
    chart.update_layout(
        template="none",
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font={"family": FONT, "color": MUTED, "size": 12},
        colorway=list(MODEL_COLORS.values()),
        margin={"l": 8, "r": 12, "t": 14, "b": 32},
        height=height,
        showlegend=False,
        hoverlabel={"bgcolor": "#1B2129", "bordercolor": "#40505C", "font": {"family": MONO, "color": INK}},
        legend={"orientation": "h", "y": -0.22, "x": 0, "yanchor": "top", "font": {"size": 10}},
        **layout,
    )
    axes(chart)
    return chart


def axes(chart: go.Figure) -> None:
    axis = {"gridcolor": LINE, "linecolor": LINE, "zerolinecolor": "#47515D", "tickfont": {"size": 10}, "automargin": True}
    chart.update_xaxes(**axis)
    chart.update_yaxes(**axis)


def plot(chart: go.Figure, key: str) -> None:
    st.plotly_chart(
        chart, theme=None, width="stretch", key=key,
        config={"displaylogo": False, "responsive": True, "displayModeBar": "hover", "modeBarButtonsToRemove": ["select2d", "lasso2d"]},
    )


def probabilities(values: Mapping[str, float], classes: Sequence[str]) -> go.Figure:
    labels = [stage_name(stage) for stage in classes]
    ordered = [values[stage] for stage in classes]
    chart = figure(235, bargap=0.5)
    chart.add_bar(
        y=labels, x=ordered, orientation="h", marker={"color": [STAGE_COLORS.get(stage, INK) for stage in classes], "cornerradius": 2},
        text=[f"{value:.1%}" for value in ordered], textposition="auto", textfont={"family": MONO, "size": 11},
        insidetextfont={"color": "#090B0E"}, outsidetextfont={"color": INK},
        hovertemplate="%{y}<br>Probability %{x:.2%}<extra></extra>", cliponaxis=False,
    )
    chart.update_xaxes(**PROBABILITY_AXIS, ticks="outside")
    chart.update_yaxes(autorange="reversed", showgrid=False)
    return chart


def grouped_probabilities(series: Mapping[str, Mapping[str, float]], stages: Sequence[str], *, branches: bool = False) -> go.Figure:
    chart = figure(275, barmode="group", bargap=0.26, bargroupgap=0.09)
    for index, (label, values) in enumerate(series.items()):
        chart.add_bar(
            name=label, x=[stage_name(stage) for stage in stages], y=[values.get(stage) for stage in stages],
            marker={"color": list(MODEL_COLORS.values())[index], "cornerradius": 2},
            hovertemplate="%{x}<br>Probability %{y:.2%}<extra>%{fullData.name}</extra>",
        )
    chart.update_yaxes(**PROBABILITY_AXIS, title_text="Probability")
    chart.update_xaxes(tickangle=-15 if branches else 0)
    chart.update_layout(showlegend=True, legend={"y": -0.21}, margin={"b": 58})
    return chart


def probability_shift(first: Mapping[str, float], second: Mapping[str, float], stages: Sequence[str]) -> go.Figure:
    chart = figure(263, bargap=0.5)
    classes = [stage for stage in stages if stage in first and stage in second]
    shift = [second[stage] - first[stage] for stage in classes]
    chart.add_bar(
        y=[stage_name(stage) for stage in classes], x=shift, orientation="h",
        marker={"color": [MODEL_COLORS["model2"] if value >= 0 else MODEL_COLORS["model1"] for value in shift], "cornerradius": 2},
        hovertemplate="%{y}<br>Model 2 − Model 1 %{x:+.2%}<extra></extra>",
    )
    limit = min(1.05, max(max(map(abs, shift), default=0) * 1.24, 0.02))
    chart.update_xaxes(range=[-limit, limit], tickformat="+.0%", zeroline=True, title_text="Probability shift")
    chart.update_yaxes(autorange="reversed", showgrid=False)
    return chart


def prediction_comparison(values: Mapping[str, float], value_format: str, label: str) -> go.Figure:
    chart = figure(205, bargap=0.5)
    chart.add_bar(
        x=[values[key] for key in MODEL_KEYS], y=[MODEL_NAMES[key] for key in MODEL_KEYS], orientation="h",
        marker={"color": [MODEL_COLORS[key] for key in MODEL_KEYS], "cornerradius": 2},
        hovertemplate=f"%{{y}}<br>{label} %{{x:{value_format}}}<extra></extra>",
    )
    if value_format.endswith("%"):
        chart.update_xaxes(**PROBABILITY_AXIS)
    else:
        chart.update_xaxes(rangemode="tozero", ticksuffix=" ms")
    chart.update_yaxes(autorange="reversed", showgrid=False)
    return chart


def confusion_chart(
    data: pd.DataFrame, normalised: bool, *, change: bool = False, limit: float | None = None,
    height: int = 300, colorbar: bool = True,
) -> go.Figure:
    chart = figure(height)
    values = data.to_numpy()
    limit = limit if limit is not None else max(1, float(np.nanmax(np.abs(values))))
    fmt = ("+" if change else "") + (".0%" if normalised else ".0f")
    chart.add_trace(go.Heatmap(
        z=values.tolist(), x=[STAGE_SHORT.get(key, key) for key in data.columns],
        y=[STAGE_SHORT.get(key, key) for key in data.index],
        text=[[format(value, fmt) if np.isfinite(value) else "—" for value in row] for row in values],
        texttemplate="%{text}", textfont={"family": MONO, "size": 12, "color": INK},
        zmin=-limit if change else 0, zmax=limit, showscale=colorbar, xgap=2, ygap=2,
        colorscale=((0, "#345B62"), (0.5, "#191D23"), (1, "#744911")) if change else ((0, "#171B23"), (0.55, "#573C19"), (1, "#81530D")),
        colorbar={"len": 0.84, "thickness": 9, "outlinewidth": 0, "tickformat": ".0%" if normalised else "d"},
        hovertemplate="True %{y}<br>Predicted %{x}<br>%{text}<extra></extra>",
    ))
    chart.update_xaxes(title_text="Predicted", ticks="", showgrid=False, zeroline=False)
    chart.update_yaxes(title_text="True", autorange="reversed", ticks="", showgrid=False, zeroline=False)
    return chart
