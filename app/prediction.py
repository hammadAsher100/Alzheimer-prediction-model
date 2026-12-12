"""Prediction workspace shared by the model views."""

from __future__ import annotations

from PIL import Image
import streamlit as st

from app.charts import grouped_probabilities, plot, probabilities
from app.components import confidence_meters, gradcam_view, scan_sweep, severity_scale
from app.evaluation import Evaluation, percent, points
from app.layout import card_heading, empty_lightbox, hero, scan_preview, section
from app.reports import model_report
from app.runtime import results_ready, run_models
from app.scan import scan_controls
from app.settings import MODEL_ARCHITECTURES, MODEL_NAMES, stage_name


def scan_workspace(page_key: str, models: tuple[str, ...]):
    """Lay out the shared input panel and return the right column and any results."""
    left, right = st.columns([1, 3], gap="medium", vertical_alignment="top")
    image = None
    with left, st.container(border=True, key="scan-controls", gap="small"):
        card_heading("Scan selection")
        scan = scan_controls(page_key)
        if scan:
            try:
                image = scan.image()
            except (OSError, ValueError, Image.DecompressionBombError):
                st.error("This scan is unavailable. Choose another demo or upload a new image.", icon=":material/error:")
            if image:
                scan_preview(scan, image)
    with right:
        if image is None:
            empty_lightbox()
            return right, {}
        loading = st.empty()
        if not results_ready(models):
            loading.html(scan_sweep(image))
        try:
            results = run_models(image, models)
        finally:
            loading.empty()
    return right, results


def prediction_metrics(result: dict, *, paired: bool = False) -> None:
    if paired:
        st.metric("Predicted stage", stage_name(result["predicted_class"]))
        confidence, margin, latency = st.columns(3)
        confidence.metric("Confidence", percent(result["confidence"]))
        margin.metric("Top-2 margin", points(result["top2_margin"])[1:])
    else:
        stage, confidence, latency = st.columns([1.3, 0.9, 0.9])
        stage.metric("Predicted stage", stage_name(result["predicted_class"]))
        confidence.metric("Confidence", percent(result["confidence"]), points(result["top2_margin"]), delta_color="off", help="Delta is the margin over the next-highest stage probability.")
    latency.metric("Inference latency", f"{result['latency_ms']:.1f} ms", help="Prediction time from inference.py with test-time augmentation enabled.")


def single_prediction(model: str) -> None:
    evaluation = Evaluation()
    title = f"Predict with {MODEL_NAMES[model]}"
    hero(title, "Explore how a single MRI slice is classified across four dementia stages.", MODEL_ARCHITECTURES[model])
    right, results = scan_workspace(model, (model,))
    if not results:
        model_report(evaluation, model)
        return
    item = results[model]
    prediction, cam, classes = item["prediction"], item["cam"], item["meta"]["class_names"]
    with right:
        with st.container(border=True, key="result-metrics"):
            prediction_metrics(prediction)
        chart_area, scale_area = st.columns([1.2, 1], gap="medium")
        with chart_area, st.container(border=True, key="panel-probability", height="stretch"):
            card_heading("Stage probabilities")
            plot(probabilities(prediction["probabilities"], classes), f"{model}_probability")
        with scale_area, st.container(border=True, key="panel-certainty", height="stretch"):
            card_heading("Severity scale")
            severity_scale(classes, {model: prediction["predicted_class"]})
            confidence_meters(prediction)

    section("Grad-CAM", "Inspect the relative activations for the predicted stage on this scan.")
    cam_panel, detail_panel = st.columns([1.2, 1], gap="medium")
    with cam_panel, st.container(border=True, key="panel-cam", height="stretch"):
        card_heading("Activation overlay", stage_name(cam["target_class"]) if cam else "")
        gradcam_view(cam)
    with detail_panel:
        if model == "model2":
            branches = prediction.get("branch_contributions") or {}
            with st.container(border=True, key="panel-branches", height="stretch"):
                card_heading("Branch contributions", "Stage probabilities from the two auxiliary heads before fusion.")
                series = {
                    label: branches[key] for key, label in (
                        ("convnextv2", "ConvNeXt V2-Femto"), ("established_branch", "ResNet-18")
                    ) if key in branches
                }
                if series:
                    plot(grouped_probabilities(series, classes, branches=True), "hybrid_branches")
                else:
                    st.info("This checkpoint does not contain auxiliary branch heads.", icon=":material/info:")
        else:
            with st.container(border=True, key="panel-cam-detail"):
                card_heading("Reading the overlay")
                st.write("Brighter areas indicate larger activations for the predicted stage. The overlay uses the relative activation scale for this scan.")
    model_report(evaluation, model)


