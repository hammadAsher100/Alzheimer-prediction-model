"""Side-by-side live predictions and exported test-set comparison."""

from html import escape

import streamlit as st

from app.charts import confusion_chart, grouped_probabilities, plot, prediction_comparison, probability_shift
from app.components import cam_difference, gradcam_view, severity_scale
from app.evaluation import Evaluation
from app.evaluation_charts import curve_comparison, per_class_comparison
from app.layout import card_heading, hero, section
from app.prediction import prediction_metrics, scan_workspace
from app.reports import runtime_table
from app.settings import MODEL_ARCHITECTURES, MODEL_KEYS, MODEL_NAMES, STAGES, stage_name


def _agreement(first: str, second: str) -> None:
    agree = first == second
    label = "Models agree" if agree else "Models disagree"
    description = f"Model 1 predicts {stage_name(first)}. Model 2 predicts {stage_name(second)}."
    st.html(
        f'<div class="agreement-banner {"agreement-match" if agree else "agreement-diverge"}">'
        '<span class="agreement-mark" aria-hidden="true"></span>'
        f'<div><strong>{label}</strong><p>{escape(description)}</p></div></div>'
    )


def _live_comparison(results: dict, result_area) -> None:
    predictions = {key: entry["prediction"] for key, entry in results.items()}
    first, second = (predictions[key] for key in MODEL_KEYS)
    classes = list(dict.fromkeys(stage for entry in results.values() for stage in entry["meta"]["class_names"]))
    with result_area:
        _agreement(first["predicted_class"], second["predicted_class"])
        for column, key in zip(st.columns(2), MODEL_KEYS):
            with column, st.container(border=True, key=f"result-{key}", height="stretch"):
                card_heading(MODEL_NAMES[key], MODEL_ARCHITECTURES[key])
                prediction_metrics(predictions[key], paired=True)
        with st.container(border=True, key="panel-dual-severity"):
            card_heading("Severity scale")
            severity_scale(classes, {key: item["predicted_class"] for key, item in predictions.items()})

    section("Prediction comparison")
    chart_left, chart_right = st.columns([1.1, 1])
    with chart_left, st.container(border=True, key="panel-both-probabilities", height="stretch"):
        card_heading("Stage probabilities")
        series = {MODEL_NAMES[key]: item["probabilities"] for key, item in predictions.items()}
        plot(grouped_probabilities(series, classes), "both_probabilities")
    with chart_right, st.container(border=True, key="panel-probability-shift", height="stretch"):
        card_heading("Probability shift", "Model 2 minus Model 1")
        plot(probability_shift(first["probabilities"], second["probabilities"], classes), "both_shift")
    for column, (field, display, title) in zip(st.columns(2), (
        ("confidence", ".2%", "Confidence"), ("latency_ms", ".1f", "Inference latency"),
    )):
        with column, st.container(border=True, key=f"panel-both-{field}", height="stretch"):
            card_heading(title)
            chart = prediction_comparison({key: item[field] for key, item in predictions.items()}, display, title)
            plot(chart, f"both_{field}")

    section("Grad-CAM comparison", "The overlays use each model’s predicted stage. The difference map compares their activations pixel by pixel.")
    left, middle, right = st.columns(3)
    for column, key in zip((left, middle), MODEL_KEYS):
        cam = results[key]["cam"]
        with column, st.container(border=True, key=f"panel-both-cam-{key}", height="stretch"):
            card_heading(MODEL_NAMES[key], stage_name(cam["target_class"]) if cam else "")
            gradcam_view(cam)
    with right, st.container(border=True, key="panel-both-cam-difference", height="stretch"):
        card_heading("Activation difference", "Absolute difference |CAM₂ − CAM₁|")
        cam_difference(results["model1"]["cam"], results["model2"]["cam"])


def _test_comparison(evaluation: Evaluation) -> None:
    section("Test-set comparison", "Held-out evaluation results from the project’s exported metrics.")
    if not any(evaluation.split(key, "test") for key in MODEL_KEYS):
        st.info("Test comparison is unavailable in the current evaluation export.", icon=":material/info:")
        return
    with st.container(border=True, key="panel-both-roc"):
        card_heading("One-vs-rest ROC", "Solid lines show Model 1. Dashed lines show Model 2.")
        roc = curve_comparison(evaluation, "test", STAGES)
        if roc.data:
            plot(roc, "both_roc")
        else:
            st.info("Test ROC curves are unavailable.")
    matrices = {key: evaluation.confusion(key, "test") for key in MODEL_KEYS}
    limit = max((float(data.max().max()) for data in matrices.values() if not data.empty), default=1)
    for column, (key, matrix) in zip(st.columns(2), matrices.items()):
        with column, st.container(border=True, key=f"panel-both-confusion-{key}"):
            card_heading(f"{MODEL_NAMES[key]} confusion matrix")
            if matrix.empty:
                st.info("Test confusion matrix unavailable.")
            else:
                plot(confusion_chart(matrix, False, limit=limit), f"both_confusion_{key}")
    for column, (field, title) in zip(st.columns(2), (("f1", "Per-class F1"), ("recall", "Per-class recall"))):
        with column, st.container(border=True, key=f"panel-both-class-{field}"):
            card_heading(title)
            chart = per_class_comparison(evaluation, "test", field)
            if chart.data:
                plot(chart, f"both_class_{field}")
            else:
                st.info("Per-class test results are unavailable.")
    with st.container(border=True, key="panel-both-compute"):
        card_heading("Parameters and CPU latency")
        runtime_table(evaluation)


def both_prediction() -> None:
    hero("Predict with Both", "Compare the two models on the same MRI slice, from stage probabilities to image activations.")
    result_area, results = scan_workspace("both", MODEL_KEYS)
    if results:
        _live_comparison(results, result_area)
    _test_comparison(Evaluation())


both_prediction()
