"""Reusable report cards for the inference views."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.charts import confusion_chart, plot
from app.evaluation import Evaluation, difference, number, percent, points
from app.layout import section
from app.settings import MODEL_NAMES, STAGES, stage_name


def report_recall_table(table: pd.DataFrame) -> None:
    rows = []
    for stage in STAGES:
        match = table.loc[table["class"] == stage]
        if match.empty:
            continue
        row = match.iloc[0]
        support = number(row["support"])
        low, high = percent(row["recall_ci95_low"]), percent(row["recall_ci95_high"])
        rows.append({
            "Stage": stage_name(stage), "Support": int(support) if support is not None else None,
            "Recall": percent(row["recall"]), "Wilson 95% CI": f"{low} – {high}",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")



def model_report(evaluation: Evaluation, model: str) -> None:
    metrics = evaluation.split(model, "test")
    metadata = evaluation.metadata(model)
    section("Test-set report", f"{MODEL_NAMES[model]} · {evaluation.tag(model)}" if metadata else "")
    if not metrics:
        st.info("Test results for this model are unavailable in the current evaluation export.", icon=":material/info:")
        return
    with st.container(border=True, key="panel-model-report"):
        val = evaluation.split(model, "val")
        metrics_columns = st.columns(4)
        for column, (label, key) in zip(metrics_columns, (
            ("Test accuracy", "accuracy"), ("Macro F1", "macro_f1"), ("Balanced accuracy", "balanced_accuracy"),
        )):
            change = points(difference(val.get(key), metrics.get(key)))
            column.metric(label, percent(metrics.get(key)), change, delta_color="off", help="Delta compares test and validation results.")
        params = number(metadata.get("params"))
        metrics_columns[-1].metric("Parameters", f"{params / 1e6:.2f}M" if params is not None else "—")
    left, right = st.columns(2)
    with left, st.container(border=True, key="panel-model-recall", height="stretch"):
        st.subheader("Per-class recall")
        class_metrics = evaluation.per_class(model, "test")
        if class_metrics.empty:
            st.info("Recall intervals are unavailable for this test split.")
        else:
            report_recall_table(class_metrics)
    with right, st.container(border=True, key="panel-model-confusion", height="stretch"):
        st.subheader("Confusion matrix")
        matrix = evaluation.confusion(model, "test")
        if matrix.empty:
            st.info("The test confusion matrix is unavailable.")
        else:
            plot(confusion_chart(matrix, False, height=258, colorbar=False), f"{model}_mini_confusion")


def runtime_table(evaluation: Evaluation) -> None:
    def display(value, template: str) -> str:
        numeric = number(value)
        return template.format(numeric) if numeric is not None else "—"

    rows = []
    for model, name in MODEL_NAMES.items():
        meta = evaluation.metadata(model)
        description = f"{name} Hybrid" if model == "model2" else name
        rows.append({
            "Model": description,
            "Evaluation export": evaluation.tag(model) if meta else "Unavailable",
            "Parameters": display(meta.get("params"), "{:,.0f}"),
            "CPU p50 (ms)": display(meta.get("cpu_latency_p50_ms"), "{:.1f}"),
            "CPU p95 (ms)": display(meta.get("cpu_latency_p95_ms"), "{:.1f}"),
            "Weights (MiB)": display(meta.get("model_size_mb"), "{:.2f}"),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if any(row["Evaluation export"] == "Unavailable" for row in rows):
        st.caption("The v2 run measured only Model 1 and Model 2. The standalone ResNet-18 and logit average have no comparable v2 timings.")
