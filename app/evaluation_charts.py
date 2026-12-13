"""Plotly charts for exported evaluation data."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from app.charts import PROBABILITY_AXIS, figure
from app.evaluation import HEADLINES, Evaluation, number, percent
from app.settings import INK, MODEL_COLORS, MODEL_KEYS, MODEL_NAMES, MUTED, SPLIT_NAMES, SPLITS, STAGE_COLORS, STAGES, stage_name


def headline_bars(evaluation: Evaluation, split: str) -> go.Figure:
    chart = figure(288, barmode="group")
    for model in MODEL_KEYS:
        data = evaluation.split(model, split)
        if data:
            chart.add_bar(
                name=MODEL_NAMES[model], x=list(HEADLINES.values()), y=[number(data.get(key)) for key in HEADLINES],
                marker_color=MODEL_COLORS[model], hovertemplate="%{x}<br>%{y:.2%}<extra>%{fullData.name}</extra>",
            )
    chart.update_xaxes(tickangle=-15)
    chart.update_yaxes(**PROBABILITY_AXIS)
    chart.update_layout(showlegend=True, margin={"b": 65})
    return chart


def metric_radar(evaluation: Evaluation, split: str, stage: str) -> go.Figure:
    spokes = ["Precision", "Recall", "F1", "Precision"]
    chart = figure(333, margin_autoexpand=True)
    for model in MODEL_KEYS:
        table = evaluation.per_class(model, split)
        if table.empty:
            continue
        row = table.loc[table["class"] == stage]
        if row.empty:
            continue
        values = [number(row.iloc[0][key]) for key in ("precision", "recall", "f1", "precision")]
        chart.add_trace(go.Scatterpolar(
            r=values, theta=spokes, mode="lines+markers", name=MODEL_NAMES[model],
            line={"color": MODEL_COLORS[model], "width": 2, "dash": "solid" if model == "model1" else "dash"},
            marker={"color": MODEL_COLORS[model], "size": 7},
            hovertemplate="%{theta}<br>%{r:.2%}<extra>%{fullData.name}</extra>",
        ))
    chart.update_layout(
        showlegend=True, margin={"l": 64, "r": 57, "b": 69, "t": 23}, legend={"y": -0.17},
        polar={"bgcolor": "#0D1015", "radialaxis": {"range": [0, 1], "tickformat": ".0%", "dtick": 0.5, "gridcolor": "#33404C", "tickfont": {"size": 9}},
               "angularaxis": {"gridcolor": "#33404C", "linecolor": "#33404C"}},
    )
    return chart


def recall_intervals(evaluation: Evaluation, split: str, stages: Sequence[str]) -> go.Figure:
    chart = figure(122 + 46 * len(stages))
    ticks = []
    ticktext = []
    labels = []
    for model in MODEL_KEYS:
        data = evaluation.per_class(model, split)
        labels.append(data.set_index("class") if not data.empty else data)
    for index, stage in enumerate(reversed(stages)):
        supports = []
        for offset, (model, table) in enumerate(zip(MODEL_KEYS, labels)):
            if stage not in table.index:
                continue
            record = table.loc[stage]
            values = [number(record.get(key)) for key in ("support", "recall", "recall_ci95_low", "recall_ci95_high")]
            support, recall, low, high = values
            if any(value is None for value in values):
                continue
            supports.append(int(support))
            chart.add_scatter(
                x=[recall], y=[index + 0.13 - 0.26 * offset], mode="markers", name=MODEL_NAMES[model],
                legendgroup=model, showlegend=not any(trace.name == MODEL_NAMES[model] for trace in chart.data),
                marker={"color": MODEL_COLORS[model], "size": 9, "symbol": "circle" if offset == 0 else "diamond"},
                error_x={"type": "data", "symmetric": False, "array": [max(0, high - recall)], "arrayminus": [max(0, recall - low)], "color": MODEL_COLORS[model], "thickness": 1.6, "width": 5},
                hovertemplate=f"{stage_name(stage)} · n={int(support)}<br>Recall {recall:.2%}<br>Wilson 95% CI {low:.2%}–{high:.2%}<extra>{MODEL_NAMES[model]}</extra>",
            )
        if supports:
            ticks.append(index)
            support_text = "/".join(map(str, dict.fromkeys(supports)))
            ticktext.append(f"{stage_name(stage)} (n={support_text})")
    chart.update_yaxes(tickmode="array", tickvals=ticks, ticktext=ticktext, range=[-0.4, len(stages) - 0.6], showgrid=False, zeroline=False)
    chart.update_xaxes(**PROBABILITY_AXIS, title_text="Recall")
    chart.update_layout(showlegend=True, margin={"b": 66}, legend={"y": -0.25, "groupclick": "togglegroup"})
    return chart


def _macro_pr(table: pd.DataFrame, stages: Sequence[str]) -> pd.DataFrame:
    curves = []
    grid = np.linspace(0, 1, 251)
    for stage in stages:
        curve = table.loc[table["class"] == stage, ["recall", "precision"]].dropna()
        if not curve.empty:
            grouped = curve.groupby("recall", sort=True)["precision"].mean()
            curves.append(np.interp(grid, grouped.index, grouped.to_numpy()))
    return pd.DataFrame({"recall": grid, "precision": np.mean(curves, axis=0)}) if curves else pd.DataFrame()


def curve_comparison(evaluation: Evaluation, split: str, stages: Sequence[str], kind: str = "roc") -> go.Figure:
    x, y, x_title, y_title = (
        ("fpr", "tpr", "False positive rate", "True positive rate") if kind == "roc" else ("recall", "precision", "Recall", "Precision")
    )
    chart = figure(390 if len(stages) == 1 else 470)
    classes = [*stages, "macro"]
    for model in MODEL_KEYS:
        table = evaluation.csv(kind, model, split, ("class", x, y, "threshold"))
        if table.empty:
            continue
        per_class = evaluation.per_class(model, split)
        for stage in classes:
            curve = table.loc[table["class"] == stage]
            if stage == "macro" and kind == "pr":
                curve = _macro_pr(table, STAGES)
            if curve.empty:
                continue
            label = "Macro average" if stage == "macro" else stage_name(stage)
            auc = None
            if kind == "roc":
                if stage == "macro":
                    auc = number(evaluation.split(model, split).get("macro_ovr_auc"))
                elif "ovr_auc" in per_class:
                    values = per_class.loc[per_class["class"] == stage, "ovr_auc"]
                    auc = number(values.iloc[0]) if not values.empty else None
            if auc is None and len(curve) > 1:
                auc = number(abs(np.trapezoid(curve[y], curve[x])))
            thresholds = [f"{value:.5g}" if (value := number(raw)) is not None else ("∞" if str(raw) == "inf" else "—") for raw in curve.get("threshold", [None] * len(curve))]
            area = f" · AUC {auc:.3f}" if auc is not None else ""
            chart.add_scatter(
                x=curve[x].tolist(), y=curve[y].tolist(), mode="lines", customdata=thresholds,
                name=f"{MODEL_NAMES[model]} · {label}{area}",
                line={"color": MODEL_COLORS[model] if stage == "macro" else STAGE_COLORS[stage], "dash": "solid" if model == "model1" else "dash", "width": 3 if stage == "macro" else 1.6},
                opacity=1 if stage in ("macro", *stages[:1]) else 0.8,
                hovertemplate=f"{x_title} %{{x:.1%}}<br>{y_title} %{{y:.1%}}<br>Threshold %{{customdata}}<extra>%{{fullData.name}}</extra>",
            )
    if kind == "roc" and chart.data:
        chart.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line={"color": "#64696F", "width": 1, "dash": "dot"}, layer="below")
    chart.update_xaxes(**PROBABILITY_AXIS, title_text=x_title)
    chart.update_yaxes(**PROBABILITY_AXIS, title_text=y_title)
    chart.update_layout(showlegend=True, legend={"y": -0.26}, margin={"b": 130 if len(stages) > 1 else 94})
    return chart


def per_class_comparison(evaluation: Evaluation, split: str, field: str) -> go.Figure:
    chart = figure(274, barmode="group")
    for model in MODEL_KEYS:
        table = evaluation.per_class(model, split)
        if table.empty:
            continue
        values = table.set_index("class")[field].reindex(STAGES)
        chart.add_bar(
            name=MODEL_NAMES[model], x=[stage_name(stage) for stage in STAGES], y=values.tolist(),
            marker_color=MODEL_COLORS[model], hovertemplate="%{x}<br>%{y:.2%}<extra>%{fullData.name}</extra>",
        )
    chart.update_xaxes(tickangle=-15)
    chart.update_yaxes(**PROBABILITY_AXIS, title_text="F1" if field == "f1" else "Recall")
    chart.update_layout(showlegend=True, margin={"b": 65})
    return chart


def split_performance(evaluation: Evaluation, metric: str) -> go.Figure:
    chart = figure(325, barmode="group")
    for model in MODEL_KEYS:
        data = {SPLIT_NAMES[split]: number(evaluation.split(model, split).get(metric)) for split in SPLITS}
        if any(value is not None for value in data.values()):
            chart.add_bar(
                x=list(data), y=list(data.values()), name=MODEL_NAMES[model], marker_color=MODEL_COLORS[model],
                hovertemplate="%{x}<br>%{y:.2%}<extra>%{fullData.name}</extra>",
            )
    chart.update_yaxes(**PROBABILITY_AXIS, title_text=HEADLINES[metric])
    chart.update_layout(showlegend=True, margin={"b": 56})
    return chart


def training_history(evaluation: Evaluation, metric: str) -> go.Figure:
    chart = figure(325)
    for model in MODEL_KEYS:
        table = evaluation.csv("history", model, columns=("epoch",))
        histories = {"Loss": ("train_loss", "val_loss"), "Accuracy": ("train_acc", "val_acc"), "Macro F1": ("train_macro_f1", "val_macro_f1")}
        for field in histories[metric]:
            if field not in table:
                continue
            split = "Train" if field.startswith("train_") else "Val"
            chart.add_scatter(
                x=table["epoch"].tolist(), y=table[field].tolist(), mode="lines+markers", name=f"{MODEL_NAMES[model]} · {split}",
                line={"color": MODEL_COLORS[model], "dash": "dot" if split == "Train" else "solid"},
                marker={"size": 4},
                hovertemplate=f"Epoch %{{x}}<br>{metric} %{{y:{'.3f' if metric == 'Loss' else '.2%'}}}<extra>%{{fullData.name}}</extra>",
            )
    chart.update_xaxes(title_text="Epoch", dtick=5)
    chart.update_yaxes(title_text=metric, tickformat=".0%" if metric != "Loss" else None, rangemode="tozero")
    chart.update_layout(showlegend=True, margin={"b": 73}, legend={"y": -0.25})
    return chart


def reliability(evaluation: Evaluation, split: str) -> go.Figure:
    chart = figure(320)
    for model in MODEL_KEYS:
        bins = evaluation.csv("calibration", model, split, ("count", "mean_conf", "empirical_acc", "ece_total"))
        if bins.empty:
            continue
        bins = bins.loc[bins["count"] > 0]
        if bins.empty:
            continue
        label = f"{MODEL_NAMES[model]} · ECE {percent(bins['ece_total'].iloc[0], 2)}"
        chart.add_scatter(
            x=bins["mean_conf"].tolist(), y=bins["empirical_acc"].tolist(), customdata=bins["count"].tolist(),
            mode="lines+markers", name=label, line={"color": MODEL_COLORS[model], "width": 2},
            marker={"symbol": "circle" if model == "model1" else "diamond", "size": 7},
            hovertemplate="Confidence %{x:.2%}<br>Accuracy %{y:.2%}<br>n=%{customdata}<extra>%{fullData.name}</extra>",
        )
    if chart.data:
        chart.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line={"color": "#6E7277", "width": 1, "dash": "dot"}, layer="below")
    chart.update_xaxes(**PROBABILITY_AXIS, title_text="Mean confidence")
    chart.update_yaxes(**PROBABILITY_AXIS, title_text="Observed accuracy")
    chart.update_layout(showlegend=True, margin={"b": 62})
    return chart


def confidence_histogram(evaluation: Evaluation, split: str, model: str) -> go.Figure:
    chart = figure(305, barmode="overlay")
    fields = ("true_label", "pred_label", *(f"p_{stage}" for stage in STAGES))
    predictions = evaluation.csv("predictions", model, split, fields)
    if not predictions.empty:
        confidence = predictions.loc[:, list(fields[2:])].max(axis=1)
        matched = predictions["pred_label"] == predictions["true_label"]
        for subset, color, name in ((matched, "#87B6AA", "Correct"), (~matched, "#D5917E", "Wrong")):
            counts, edges = np.histogram(confidence[subset].dropna(), bins=np.linspace(0, 1, 11))
            chart.add_bar(
                x=((edges[:-1] + edges[1:]) / 2).tolist(), y=counts.tolist(), width=0.088, opacity=0.76,
                marker_color=color, name=name, customdata=np.column_stack((edges[:-1], edges[1:])).tolist(),
                hovertemplate="Confidence %{customdata[0]:.0%}–%{customdata[1]:.0%}<br>Scans %{y}<extra>%{fullData.name}</extra>",
            )
    chart.update_xaxes(**PROBABILITY_AXIS, title_text="Confidence")
    chart.update_yaxes(title_text="Scans", rangemode="tozero")
    chart.update_layout(showlegend=True, margin={"b": 62})
    return chart


def agreement_chart(data: dict) -> go.Figure:
    chart = figure(225, bargap=0.5)
    chart.add_bar(
        x=[data.get(key) for key in ("both_right", "only_model1_right", "only_model2_right", "both_wrong")],
        y=["Both right", "Only Model 1 right", "Only Model 2 right", "Both wrong"], orientation="h",
        marker_color=["#87B6AA", MODEL_COLORS["model1"], MODEL_COLORS["model2"], "#D5917E"],
        hovertemplate="%{y}<br>%{x:,} scans<extra></extra>",
    )
    chart.update_xaxes(title_text="Scans", rangemode="tozero")
    chart.update_yaxes(autorange="reversed", showgrid=False)
    return chart


def efficiency(evaluation: Evaluation, split: str) -> go.Figure:
    chart = figure(315)
    for model, name in MODEL_NAMES.items():
        metadata, metrics = evaluation.metadata(model), evaluation.split(model, split)
        accuracy = number(metrics.get("accuracy"))
        latency = number(metadata.get("cpu_latency_p50_ms"))
        params = number(metadata.get("params"))
        if accuracy is None or latency is None or params is None:
            continue
        chart.add_scatter(
            x=[latency], y=[accuracy], mode="markers", name=name,
            marker={"color": MODEL_COLORS[model], "size": [params / 1e6], "sizemode": "area", "sizeref": 0.045, "sizemin": 8, "line": {"width": 1, "color": INK}},
            hovertemplate=f"Accuracy %{{y:.2%}}<br>CPU p50 %{{x:.2f}} ms<br>{int(params):,} parameters<extra>{name}</extra>",
        )
    chart.update_xaxes(title_text="CPU latency p50 (ms)", rangemode="tozero")
    chart.update_yaxes(title_text="Accuracy", tickformat=".0%")
    chart.update_layout(showlegend=True, margin={"b": 70})
    return chart
