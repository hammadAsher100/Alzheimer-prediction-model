"""Check FP16 export with small synthetic training checkpoints."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import torch
import torch.nn as nn

import config
import export_weights
import inference


class TinyModel(nn.Module):
    def __init__(self, use_aux_heads: bool = False) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([0.123456, -0.654321]))
        self.register_buffer("num_batches_tracked", torch.tensor(9_876_543_210, dtype=torch.int64))
        if use_aux_heads:
            self.aux_head_a = nn.Linear(2, 1, bias=False)


class ExportWeightsTest(TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.outputs = self.root / "outputs"
        self.outputs.mkdir()
        self.models = self.root / "models"
        self.enterContext(mock.patch.object(config, "PROJECT_ROOT", self.root))
        self.enterContext(mock.patch.object(config, "OUTPUT_DIR", self.outputs))
        self.build_model1 = self.enterContext(
            mock.patch.object(inference, "build_convnextv2", side_effect=lambda **_: TinyModel())
        )
        self.build_model2 = self.enterContext(
            mock.patch.object(
                inference,
                "build_hybrid",
                side_effect=lambda use_aux_heads, **_: TinyModel(use_aux_heads),
            )
        )

    def _checkpoint(self, name: str, *, tag: str | None = "v2") -> dict:
        hybrid = name.startswith("model2")
        state = TinyModel(use_aux_heads=hybrid).state_dict()
        model_name = "hybrid" if hybrid else "convnextv2_atto"
        cfg = config.get_runtime_config(model_name=model_name, convnext_variant="atto", image_size=[208, 176])
        if tag is not None:
            cfg["tag"] = tag
        if hybrid:
            cfg["branch_b_name"] = "resnet34"
        payload = {
            "model_state_dict": state,
            "raw_model_state_dict": {"weight": torch.zeros(2)},
            "ema_state_dict": {"updates": 17},
            "optimizer_state_dict": {"state": {}},
            "epoch": 2,
            "config": cfg,
        }
        torch.save(payload, self.outputs / name)
        return payload

    def test_default_cli_exports_evaluated_weights(self) -> None:
        model1 = self._checkpoint("model1_v2_best.pt")
        model2 = self._checkpoint("model2_v2_best.pt")
        self.models.mkdir()
        (self.models / "model1_v2.pt").write_bytes(b"previous version")

        with redirect_stdout(io.StringIO()) as stdout:
            export_weights.main([])

        for model_key, original in (("model1", model1), ("model2", model2)):
            with self.subTest(model_key=model_key):
                path = self.models / f"{model_key}_v2.pt"
                self.assertIn(str(path), stdout.getvalue())
                exported = torch.load(path, weights_only=True)
                self.assertEqual(set(exported), {"config", "class_names", "state_dict"})
                self.assertEqual(exported["class_names"], config.CLASS_NAMES)
                expected_cfg = {
                    "tag": "v2",
                    "tta": True,
                    "model_name": original["config"]["model_name"],
                    "convnext_variant": "atto",
                    "image_size": (208, 176),
                    "class_names": config.CLASS_NAMES,
                    "source_checkpoint": f"{model_key}_v2_best.pt",
                }
                if model_key == "model2":
                    expected_cfg["branch_b_name"] = "resnet34"
                self.assertEqual(exported["config"], expected_cfg)
                for key, value in original["model_state_dict"].items():
                    expected = value.half() if value.is_floating_point() else value
                    torch.testing.assert_close(exported["state_dict"][key], expected, atol=0, rtol=0)

        self.build_model1.assert_called_once_with(
            variant="atto", num_classes=len(config.CLASS_NAMES), drop_path_rate=0.0, pretrained=False
        )
        self.build_model2.assert_called_once_with(
            num_classes=len(config.CLASS_NAMES),
            convnext_variant="atto",
            branch_b_name="resnet34",
            drop_path_rate=0.0,
            dropout=0.0,
            use_aux_heads=True,
            pretrained_branches=False,
        )

    def test_tags_and_model2_stage1_select_their_sources(self) -> None:
        self._checkpoint("model1_best.pt", tag=None)
        self._checkpoint("model2_v2_stage1_best.pt")

        with redirect_stdout(io.StringIO()):
            export_weights.main(["--model1-tag", "v1", "--model2-tag", "v2", "--model2-stage1"])

        self.assertEqual({p.name for p in self.models.iterdir()}, {"model1.pt", "model2_v2.pt"})
        for target, tag, source in (
            ("model1.pt", "v1", "model1_best.pt"),
            ("model2_v2.pt", "v2", "model2_v2_stage1_best.pt"),
        ):
            cfg = torch.load(self.models / target, weights_only=True)["config"]
            self.assertEqual(cfg["tag"], tag)
            self.assertEqual(cfg["source_checkpoint"], source)

        with redirect_stdout(io.StringIO()), mock.patch("sys.stderr", new_callable=io.StringIO):
            with self.assertRaises(SystemExit) as error:
                export_weights.main(["--model2-tag", "other"])
        self.assertEqual(error.exception.code, 2)

    def test_validation_failure_preserves_existing_exports(self) -> None:
        self._checkpoint("model1_v2_best.pt")
        model2_name = "model2_v2_best.pt"
        self.models.mkdir()
        for name in ("model1_v2.pt", "model2_v2.pt"):
            (self.models / name).write_bytes(b"previous version")

        for mistake, expected_error in (
            ("class order", "unexpected class order"),
            ("tag", "has tag"),
            ("nan", "non-finite in FP16"),
            ("overflow", "non-finite in FP16"),
        ):
            with self.subTest(mistake=mistake):
                payload = self._checkpoint(model2_name)
                if mistake == "class order":
                    payload["config"]["class_names"] = list(reversed(config.CLASS_NAMES))
                elif mistake == "tag":
                    payload["config"]["tag"] = "v1"
                else:
                    payload["model_state_dict"]["weight"][0] = float("nan") if mistake == "nan" else 70_000
                torch.save(payload, self.outputs / model2_name)

                with self.assertRaisesRegex(ValueError, expected_error):
                    export_weights.export_weights()

                self.assertEqual(
                    {p.name: p.read_bytes() for p in self.models.iterdir()},
                    {"model1_v2.pt": b"previous version", "model2_v2.pt": b"previous version"},
                )

    def test_strict_reload_rejects_missing_weights(self) -> None:
        self._checkpoint("model1_v2_best.pt")
        model2_name = "model2_v2_best.pt"
        payload = self._checkpoint(model2_name)
        del payload["model_state_dict"]["weight"]
        torch.save(payload, self.outputs / model2_name)

        with self.assertRaisesRegex(RuntimeError, "Missing key"):
            export_weights.export_weights()

        self.assertEqual(list(self.models.iterdir()), [])

    def test_reload_rejects_different_tensor_values(self) -> None:
        self._checkpoint("model1_v2_best.pt")
        self._checkpoint("model2_v2_best.pt")
        load_model2 = inference.load_model2

        def load_changed_model2(*args, **kwargs):
            model, meta = load_model2(*args, **kwargs)
            model.num_batches_tracked.zero_()
            return model, meta

        with mock.patch.object(inference, "load_model2", side_effect=load_changed_model2):
            with self.assertRaisesRegex(RuntimeError, "Reloaded tensor differs.*num_batches_tracked"):
                export_weights.export_weights()

        self.assertEqual(list(self.models.iterdir()), [])
