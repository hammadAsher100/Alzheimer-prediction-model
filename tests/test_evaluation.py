"""Small synthetic regression tests for evaluation summaries and export checks."""

from __future__ import annotations

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

import config
import evaluate


class EvaluationHelpersTest(TestCase):
    def test_quartile_rows_assigns_examples_and_accuracy(self) -> None:
        similarities = {"val": np.array([0.0, 0.1, 0.2, 0.3])}
        targets = {"val": np.array([0, 1, 2, 3])}
        probabilities = {
            "val": {"model1": np.eye(4, dtype=float)}
        }

        rows = evaluate.quartile_rows(similarities, targets, probabilities)

        self.assertEqual([row["quartile"] for row in rows], ["Q1", "Q2", "Q3", "Q4"])
        self.assertEqual([row["n"] for row in rows], [1, 1, 1, 1])
        self.assertEqual([row["accuracy"] for row in rows], [1.0] * 4)
        self.assertEqual(rows[0]["lower"], 0.0)
        self.assertEqual(rows[-1]["upper"], 0.3)

    def test_group_bootstrap_macro_f1_diff_is_deterministic_and_bounded(self) -> None:
        y_true = np.array([0, 1, 2, 3] * 2)
        p1 = np.eye(4)[np.array([0, 1, 2, 2, 0, 1, 2, 2])]
        p2 = np.eye(4)[y_true]
        groups = np.array(["a", "a", "b", "b", "c", "c", "d", "d"])

        first = evaluate.group_bootstrap_macro_f1_diff(y_true, p1, p2, groups, n_boot=64, seed=9)
        second = evaluate.group_bootstrap_macro_f1_diff(y_true, p1, p2, groups, n_boot=64, seed=9)

        self.assertEqual(first, second)
        self.assertEqual(first["n_groups"], 4)
        self.assertEqual(first["n_resamples"], 64)
        self.assertAlmostEqual(first["observed_diff"], 0.33333, places=5)
        self.assertLessEqual(first["ci95_low"], first["ci95_high"])
        self.assertTrue(-1.0 <= first["ci95_low"] <= 1.0)
        self.assertTrue(-1.0 <= first["ci95_high"] <= 1.0)

    def test_compute_mcnemar_reports_discordance_and_empty_case(self) -> None:
        y_true = np.array([0, 1, 2, 3])
        p1 = np.eye(4)[np.array([0, 0, 2, 0])]
        p2 = np.eye(4)[np.array([1, 1, 2, 0])]

        result = evaluate.compute_mcnemar(y_true, p1, p2)

        self.assertEqual(result["both_right"], 1)
        self.assertEqual(result["only_model1_right"], 1)
        self.assertEqual(result["only_model2_right"], 1)
        self.assertEqual(result["both_wrong"], 1)
        self.assertEqual(result["mcnemar_method"], "exact_binomial")
        self.assertEqual(result["mcnemar_p_value"], 1.0)

        identical = evaluate.compute_mcnemar(y_true, p1, p1)
        self.assertEqual(identical["mcnemar_method"], "exact_empty")
        self.assertEqual(identical["mcnemar_p_value"], 1.0)

    def test_export_references_matches_selected_exports_and_rejects_bad_order(self) -> None:
        with TemporaryDirectory() as temp_dir:
            metrics_dir = Path(temp_dir)
            selection = metrics_dir / "selection_val.csv"
            rows = [
                {"model_key": key, "selected": "True", "checkpoint": f"{key}_v2_best.pt",
                 "tag": "v2", "macro_f1": "0.75" if key == "model1" else "0.80"}
                for key in ("model1", "model2")
            ]
            with selection.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)

            models = {
                key: (object(), {
                    "checkpoint": str(config.PROJECT_ROOT / "models" / f"{key}_v2.pt"),
                    "source_checkpoint": f"{key}_v2_best.pt",
                    "tag": "v2",
                })
                for key in ("model1", "model2")
            }
            args = SimpleNamespace(smoke=False, tta=True, splits=["val", "test"])
            with patch.object(config, "PROJECT_ROOT", Path(temp_dir)):
                # Point the synthetic export metadata at the patched project root.
                for key, (_, meta) in models.items():
                    meta["checkpoint"] = str(Path(temp_dir) / "models" / f"{key}_v2.pt")
                self.assertEqual(evaluate.export_references(metrics_dir, args, models), {
                    "model1": 0.75, "model2": 0.8,
                })

                args.splits = ["test", "val"]
                with self.assertRaisesRegex(ValueError, "Validation must precede test"):
                    evaluate.export_references(metrics_dir, args, models)


if __name__ == "__main__":
    main()
