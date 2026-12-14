"""Regression coverage for the lightbox's offline data and model interface."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

from app import evaluation, runtime
from app.evaluation import Evaluation
from app.settings import STAGES

ROOT = Path(__file__).resolve().parents[1]


def write_summary(directory, *, models, results, tag="v2", **fields):
    (directory / "summary.json").write_text(
        json.dumps({"tag": tag, "models": models, "results": results, **fields}), encoding="utf-8"
    )


def test_metrics_resolve_per_model_tags_and_ignore_stale_splits(tmp_path):
    write_summary(
        tmp_path,
        models={"model1": {}, "model2": {"tag": "v1"}},
        results={"test": {"model1": {"accuracy": 0.8}, "model2": {"accuracy": 0.9}}},
    )
    (tmp_path / "roc_model1_v2_test.csv").write_text("value\n2\n", encoding="utf-8")
    (tmp_path / "roc_model1_test.csv").write_text("value\n1\n", encoding="utf-8")
    (tmp_path / "roc_model1_v2_val.csv").write_text("value\n2\n", encoding="utf-8")
    (tmp_path / "roc_model2_test.csv").write_text("value\n3\n", encoding="utf-8")
    data = Evaluation(tmp_path)
    assert data.csv("roc", "model1", "test")["value"].to_list() == [2]
    assert data.csv("roc", "model2", "test")["value"].to_list() == [3]
    assert data.csv("roc", "model1", "val").empty
    assert data.csv("roc", "resnet18", "test").empty


def test_confusion_fallback_preserves_stage_order(tmp_path):
    counts = np.arange(16).reshape(4, 4)
    normalised = counts / counts.sum(axis=1, keepdims=True)
    write_summary(
        tmp_path, models={"model1": {}},
        results={"test": {"model1": {"confusion_matrix": counts.tolist(), "confusion_matrix_normalized": normalised.tolist()}}},
    )
    data = Evaluation(tmp_path)
    confusion = data.confusion("model1", "test")
    assert list(confusion.index) == list(STAGES)
    assert list(confusion.columns) == list(STAGES)
    np.testing.assert_allclose(confusion, counts)
    np.testing.assert_allclose(data.confusion("model1", "test", normalised=True), normalised)


def test_compare_runs_without_the_model_module(monkeypatch, tmp_path):
    monkeypatch.setattr(evaluation, "METRICS_DIR", tmp_path)
    monkeypatch.setitem(sys.modules, "inference", None)
    app = AppTest.from_file(str(ROOT / "app" / "views" / "compare.py")).run()
    assert not app.exception
    assert app.info[0].value == "Run python evaluate.py first"

    write_summary(
        tmp_path, models={"model1": {}, "model2": {}},
        results={"test": {"model1": {"accuracy": 0.73}, "model2": {"accuracy": 0.79}}},
    )
    app.run(timeout=20)
    assert not app.exception
    assert app.metric[0].value == "79.0%"
    assert app.metric[0].delta == "+6.0 pp"
    html = "\n".join(element.proto.body for element in app.get("html"))
    assert "Efficiency frontier" in html
    assert "Evaluation caveats" not in html
    assert "Misclassified scans" not in html


def test_tta_uses_checkpoint_metadata_and_cache_scan(monkeypatch):
    calls = []
    metadata = {"image_size": (144, 160), "class_names": list(reversed(STAGES))}
    picture = Image.new("L", (12, 10))

    def predict(model, image, **kwargs):
        calls.append(("predict", model, image, kwargs))
        return {"predicted_idx": 2}

    monkeypatch.setitem(sys.modules, "inference", SimpleNamespace(predict_single=predict))
    monkeypatch.setattr(runtime, "_load_model", lambda _: ("model", metadata, runtime.Lock()))
    monkeypatch.setattr(runtime, "st", SimpleNamespace(session_state={}))
    item = runtime.run_models(picture, ("model1",))["model1"]
    again = runtime.run_models(picture, ("model1",))["model1"]
    assert set(item) == {"prediction", "meta"}
    assert item is again
    assert calls == [
        ("predict", "model", picture, {**metadata, "tta": True}),
    ]

