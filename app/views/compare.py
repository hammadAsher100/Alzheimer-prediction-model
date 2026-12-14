"""Offline evaluation dashboard. This view never imports inference."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from app.charts import confusion_chart, plot
from app.evaluation import HEADLINES, LOWER_IS_BETTER, TABLE_METRICS, Evaluation, difference, number, percent, points
from app.evaluation_charts import (
    agreement_chart, confidence_histogram, curve_comparison, efficiency, headline_bars, metric_radar,
    recall_intervals, reliability, split_performance, training_history,
)
from app.layout import card_heading, hero, section
from app.settings import APP_DIR, MODEL_KEYS, MODEL_NAMES, SPLITS, SPLIT_NAMES, STAGES, stage_name


MISSING = "This item is unavailable in the current evaluation export."


def show_chart(chart, key: str) -> None:
    if chart.data:
        plot(chart, key)
    else:
        st.info(MISSING, icon=":material/info:")


def kpis(evaluation: Evaluation) -> None:
    model1, model2 = (evaluation.split(model, "test") for model in MODEL_KEYS)
    section("Test-set performance", "Model B results and percentage-point changes from Model A.")
    with st.container(key="compare-kpis"):
        for column, (key, label) in zip(st.columns(4), HEADLINES.items()):
            with column, st.container(border=True, key=f"panel-kpi-{key}", height="stretch"):
                baseline, result = model1.get(key), model2.get(key)
                st.metric(label, percent(result), delta=points(difference(baseline, result)), delta_color="off")
                st.caption(f"Model A  {percent(baseline)}")
    if model2:
        components.html((APP_DIR / "countup.html").read_text(encoding="utf-8"), height=0, scrolling=False)
    else:
        st.info("Model B test metrics are unavailable in this export.", icon=":material/info:")


def controls(evaluation: Evaluation) -> tuple[str, list[str], bool]:
    default = next((split for split in ("test", "val", "train") if evaluation.results.get(split)), "test")
    with st.container(border=True, key="compare-controls"):
        a, b, c = st.columns((1, 1, 1))
        split = a.pills("Evaluation split", SPLITS, format_func=SPLIT_NAMES.__getitem__, default=default, key="compare_split") or default
        stage = b.selectbox("Class filter", ["All stages", *STAGES], format_func=stage_name, key="compare_stage")
        matrix = c.pills("Confusion values", ("Counts", "Normalised"), default="Counts", key="compare_matrix")
    return split, list(STAGES) if stage == "All stages" else [stage], matrix == "Normalised"


def comparison_table(evaluation: Evaluation, split: str) -> None:
    section("Metric comparison")
    with st.container(border=True, key="evaluation-table"):
        models = {key: evaluation.split(key, split) for key in MODEL_NAMES}
        models = {key: data for key, data in models.items() if data}
        columns = ["Metric", *(MODEL_NAMES[key] for key in models)]
        rows = []
        styled_best = {}
        for code, label in TABLE_METRICS.items():
            values = [number(data.get(code)) for data in models.values()]
            actual = [value for value in values if value is not None]
            if not actual:
                continue
            row = len(rows)
            best = min(actual) if code in LOWER_IS_BETTER else max(actual)
            styled_best[row] = {name for name, value in zip(columns[1:], values) if value == best} if len(actual) > 1 else set()
            if code in (*HEADLINES, "weighted_f1", "macro_precision", "macro_recall", "ece"):
                values = [None if value is None else value * 100 for value in values]
                label += " (%)"
            rows.append([label, *values])
        if rows:
            table = pd.DataFrame(rows, columns=columns)
            table[columns[1:]] = table[columns[1:]].astype(float)
            style = pd.DataFrame("", index=table.index, columns=table.columns)
            for row, leading_models in styled_best.items():
                for name in leading_models:
                    style.at[row, name] = "background-color: #352A19; color: #F5D596; font-weight: 600"
            st.dataframe(
                table.style.apply(lambda _: style, axis=None).format(na_rep="—", precision=2, thousands=","),
                hide_index=True, width="stretch", height=414,
            )
            st.download_button("Download metrics CSV", table.to_csv(index=False), f"model_comparison_{split}.csv", mime="text/csv", icon=":material/download:")
        else:
            st.info(f"No metrics were exported for the {SPLIT_NAMES[split]} split.")



def class_metrics(evaluation: Evaluation, split: str, stages: Sequence[str]) -> None:
    section("Performance by stage")
    headline, radar = st.columns([1.2, 1])
    with headline, st.container(border=True, key="panel-compare-headline", height="stretch"):
        card_heading("Headline metrics", f"{SPLIT_NAMES[split]} split")
        show_chart(headline_bars(evaluation, split), "compare_headline")
    with radar, st.container(border=True, key="panel-compare-radar", height="stretch"):
        card_heading("Precision, recall and F1")
        stage = stages[0]
        if len(stages) > 1:
            stage = st.selectbox("Radar stage", stages, format_func=stage_name, key="compare_radar_stage")
        else:
            st.caption(stage_name(stage))
        show_chart(metric_radar(evaluation, split, stage), "compare_radar")
    with st.container(border=True, key="panel-compare-recall"):
        card_heading("Recall uncertainty", "Dots show observed recall. Whiskers mark the Wilson 95% confidence interval. Each label includes the number of scans.")
        show_chart(recall_intervals(evaluation, split, stages), "compare_recall")


def confusion_matrices(evaluation: Evaluation, split: str, normalised: bool, stages: Sequence[str]) -> None:
    description = "Percent of scans in each true stage." if normalised else "Number of scans in each cell."
    section("Confusion matrices", f"{SPLIT_NAMES[split]} split. {description}")
    matrices = {key: evaluation.confusion(key, split, normalised) for key in MODEL_KEYS}
    limit = 1 if normalised else max([1, *(float(data.max().max()) for data in matrices.values() if not data.empty)])
    first, second = (matrices[key] for key in MODEL_KEYS)
    change = second.subtract(first) if not first.empty and not second.empty else pd.DataFrame()
    diff_limit = max(float(change.abs().max().max()), 0.01 if normalised else 1) if not change.empty else None
    for column, (key, data, title) in zip(st.columns(3), (
        ("model1", first, MODEL_NAMES["model1"]), ("model2", second, MODEL_NAMES["model2"]),
        ("delta", change, "Model B minus Model A"),
    )):
        with column, st.container(border=True, key=f"panel-compare-confusion-{key}", height="stretch"):
            card_heading(title)
            if data.empty:
                st.info(MISSING)
            else:
                chart = confusion_chart(data.loc[list(stages)], normalised, change=key == "delta", limit=diff_limit if key == "delta" else limit, height=284)
                plot(chart, f"compare_confusion_{key}")

    with st.expander("Confusion matrices across Train, Val and Test"):
        model = st.pills("Model", MODEL_KEYS, default="model1", format_func=MODEL_NAMES.__getitem__, key="small_multiples_model") or "model1"
        small = {name: evaluation.confusion(model, name, normalised) for name in SPLITS}
        scale = 1 if normalised else max([1, *(float(data.max().max()) for data in small.values() if not data.empty)])
        for column, (name, data) in zip(st.columns(3), small.items()):
            with column:
                st.subheader(SPLIT_NAMES[name])
                if data.empty:
                    st.info(MISSING)
                else:
                    plot(confusion_chart(data.loc[list(stages)], normalised, limit=scale, height=245, colorbar=False), f"compare_small_confusion_{name}")


def curves(evaluation: Evaluation, split: str, stages: Sequence[str]) -> None:
    section("ROC and precision–recall", "Solid lines show Model A. Dashed lines show Model B. Hover over a per-stage curve for the classification threshold.")
    with st.container(border=True, key="panel-compare-curves"):
        choice = st.pills("Curve type", ("ROC", "Precision–recall"), default="ROC", key="compare_curve_kind")
        kind = "pr" if choice == "Precision–recall" else "roc"
        show_chart(curve_comparison(evaluation, split, stages, kind), "compare_curves")
        if kind == "pr":
            st.caption("The macro curve averages precision from interpolated per-stage curves at common recall values.")


def fit_and_history(evaluation: Evaluation) -> None:
    section("Overfitting and training history")
    performance, history = st.columns(2)
    with performance, st.container(border=True, key="panel-compare-splits", height="stretch"):
        card_heading("Train, validation and test")
        metric = st.selectbox("Split metric", list(HEADLINES), format_func=HEADLINES.__getitem__, key="compare_split_metric")
        show_chart(split_performance(evaluation, metric), "compare_splits")
    with history, st.container(border=True, key="panel-compare-history", height="stretch"):
        card_heading("Training history")
        metric = st.pills("Epoch metric", ("Loss", "Accuracy", "Macro F1"), default="Loss", key="compare_history_metric") or "Loss"
        show_chart(training_history(evaluation, metric), "compare_history")
        if metric == "Macro F1" and all("train_macro_f1" not in evaluation.csv("history", key) for key in MODEL_KEYS):
            st.caption("The training logs record macro F1 on validation scans only.")


def calibration(evaluation: Evaluation, split: str) -> None:
    section("Calibration", "Compare model confidence with observed accuracy and inspect confidence in errors.")
    reliability_panel, histogram_panel = st.columns(2)
    with reliability_panel, st.container(border=True, key="panel-compare-reliability", height="stretch"):
        card_heading("Reliability diagram", "ECE is expected calibration error.")
        show_chart(reliability(evaluation, split), "compare_calibration")
    with histogram_panel, st.container(border=True, key="panel-compare-histogram", height="stretch"):
        card_heading("Confidence histogram")
        model = st.pills("Histogram model", MODEL_KEYS, format_func=MODEL_NAMES.__getitem__, default="model1", key="compare_calibration_model") or "model1"
        show_chart(confidence_histogram(evaluation, split, model), "compare_confidence")


def agreement_statistics(evaluation: Evaluation) -> None:
    section("Agreement and statistical significance", "Held-out test set")
    stats = evaluation.summary.get("test_statistics") or {}
    mcnemar = stats.get("agreement_mcnemar") or {}
    bootstrap = stats.get("group_bootstrap_macro_f1_diff") or {}
    if not mcnemar and not bootstrap:
        st.info("Paired test statistics are unavailable in the current export.", icon=":material/info:")
        return
    left, right = st.columns(2)
    with left, st.container(border=True, key="panel-compare-agreement", height="stretch"):
        card_heading("Correct predictions by model")
        if mcnemar:
            same = number(mcnemar.get("same_prediction_pct"))
            if same is not None:
                st.metric("Same predicted stage", f"{same:.2f}%")
            plot(agreement_chart(mcnemar), "compare_paired_agreement")
        else:
            st.info(MISSING)
    with right, st.container(border=True, key="panel-compare-statistics", height="stretch"):
        card_heading("Paired tests")
        p_value = number(mcnemar.get("mcnemar_p_value"))
        if p_value is not None:
            st.metric("McNemar p-value", f"{p_value:.4g}" if p_value else "<0.000001")
            conclusion = "shows a difference" if p_value < 0.05 else "is inconclusive about a difference"
            st.caption(f"At the 5% threshold, McNemar’s test {conclusion} in how often the two models were correct.")
        low, high = number(bootstrap.get("ci95_low")), number(bootstrap.get("ci95_high"))
        if low is not None and high is not None:
            st.metric("Macro F1 change", points(bootstrap.get("observed_diff")) or "—")
            st.caption(f"Resampling pseudo-patient groups puts the 95% interval for Model B minus Model A macro F1 at {points(low)} to {points(high)}.")


def gallery(evaluation: Evaluation) -> None:
    section("Misclassified scans", "Thumbnails of exported test-set errors.")
    table = evaluation.gallery()
    if table.empty:
        st.info("Misclassified test thumbnails are unavailable.", icon=":material/info:")
        return
    available = [model for model in MODEL_KEYS if f"{model}_pred" in table]
    if not available:
        st.info("The thumbnail manifest is missing model predictions.", icon=":material/info:")
        return
    with st.container(border=True, key="panel-compare-gallery"):
        a, b, c = st.columns(3)
        model = a.selectbox("Gallery model", available, format_func=MODEL_NAMES.__getitem__, key="compare_gallery_model")
        true = b.selectbox("True stage", ("All stages", *STAGES), format_func=stage_name, key="compare_gallery_true")
        pred = c.selectbox("Predicted stage", ("All stages", *STAGES), format_func=stage_name, key="compare_gallery_pred")
        field = f"{model}_pred"
        matches = table.loc[table[field].isin(STAGES) & (table[field] != table["true_label"])]
        if true != "All stages":
            matches = matches.loc[matches["true_label"] == true]
        if pred != "All stages":
            matches = matches.loc[matches[field] == pred]
        thumbnails = [(path, row) for _, row in matches.iterrows() if (path := evaluation.thumbnail(str(row["thumb"])))]
        if not thumbnails:
            st.info("No exported errors match these filters.")
            return
        size = 8
        pages = (len(thumbnails) + size - 1) // size
        page = st.slider("Gallery page", 1, pages, 1, key="compare_gallery_page") if pages > 1 else 1
        st.caption(f"{len(thumbnails)} matching scans")
        for start in range((page - 1) * size, min(page * size, len(thumbnails)), 4):
            for column, (path, row) in zip(st.columns(4), thumbnails[start : start + 4]):
                caption = f"{stage_name(row['true_label'])} → {stage_name(row[field])}"
                column.image(str(path), caption=caption, width="stretch")


def compare() -> None:
    evaluation = Evaluation()
    hero("Compare Models", "Review how the models performed across the evaluation splits.", "Offline evaluation")
    if not evaluation.available:
        st.info("Run python evaluate.py first")
        return
    kpis(evaluation)
    if all(evaluation.metadata(key).get("sha256") for key in MODEL_KEYS):
        st.caption(" · ".join(
            f"{MODEL_NAMES[key]} {evaluation.tag(key)} · SHA-256 {evaluation.metadata(key)['sha256'][:12]}"
            for key in MODEL_KEYS
        ))
    split, stages, normalised = controls(evaluation)
    comparison_table(evaluation, split)
    class_metrics(evaluation, split, stages)
    confusion_matrices(evaluation, split, normalised, stages)
    curves(evaluation, split, stages)
    fit_and_history(evaluation)
    calibration(evaluation, split)
    agreement_statistics(evaluation)
    gallery(evaluation)
    section("Efficiency frontier")
    with st.container(border=True, key="panel-compare-efficiency"):
        card_heading("Accuracy and CPU latency", "Bubble area represents parameter count. CPU latency is the median from the evaluation export.")
        show_chart(efficiency(evaluation, split), "compare_efficiency")
    with st.container(border=True, key="caveat"):
        card_heading("Evaluation caveats")
        st.write("Groups are estimated from image similarity because patient identifiers are unavailable. Related slices may still cross splits.")
        moderate = evaluation.split("model1", "test").get("per_class", {}).get("ModerateDemented", {})
        if moderate:
            st.write(f"The Moderate class has only {moderate['support']} test scans. Model A’s recall of {percent(moderate['recall'])} has a Wilson 95% interval of {percent(moderate['recall_ci95_low'])} to {percent(moderate['recall_ci95_high'])}. The interval treats scans as independent, even though several may come from the same group.")


compare()
