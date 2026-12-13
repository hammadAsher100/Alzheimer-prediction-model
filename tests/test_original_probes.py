"""Synthetic regression checks for the validation-only original probes."""

from __future__ import annotations

import csv
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

import config
import probe_dinov2
import probe_originals


class OriginalProbeTest(TestCase):
    def test_ordinal_objective_adds_ranked_penalty_for_distant_errors(self) -> None:
        # Same base CE; assigning mass two stages away costs more than an
        # adjacent-stage error under the cumulative ordinal term.
        target = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        probabilities = torch.tensor([[0.1, 0.3, 0.5, 0.1]])

        logits = probabilities.log()
        adjacent = torch.tensor([[0.1, 0.5, 0.3, 0.1]]).log()
        self.assertGreater(
            probe_originals.objective(logits, target, True).item(),
            probe_originals.objective(adjacent, target, True).item(),
        )
        penalty = (
            (probabilities.cumsum(1)[:, :-1] - target.cumsum(1)[:, :-1])
            .square()
            .sum(1)
            .mean()
        )
        ce = F.cross_entropy(logits, target)
        self.assertAlmostEqual(
            float(probe_originals.objective(logits, target, False)), float(ce), places=6
        )
        self.assertAlmostEqual(
            float(probe_originals.objective(logits, target, True)),
            float(ce + penalty),
            places=6,
        )
        self.assertGreater(float(penalty), 0.0)

    def test_metrics_uses_fixed_four_class_order_and_reports_moderate_recall(
        self,
    ) -> None:
        y = np.array([0, 1, 2, 3, 3])
        p = np.eye(4)[np.array([0, 1, 3, 2, 3])]

        with patch.object(probe_originals, "log"):
            result = probe_originals.metrics("synthetic", y, p)

        self.assertEqual(result["candidate"], "synthetic")
        self.assertEqual(result["split"], "val")
        self.assertEqual(result["n"], 5)
        self.assertEqual(
            result["confusion"],
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 1]],
        )
        self.assertAlmostEqual(result["accuracy"], 0.6)
        self.assertAlmostEqual(result["moderate_recall"], 0.5)

    def test_frozen_manifest_accepts_only_train_val_with_valid_files_and_groups(
        self,
    ) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            file_contents = {}
            for label, idx, split, group, name in (
                ("NonDemented", 0, "train", "g1", "a.jpg"),
                ("ModerateDemented", 3, "val", "g2", "b.jpg"),
                ("MildDemented", 2, "test", "g3", "c.jpg"),
            ):
                path = Path("Dataset") / "OriginalDataset" / label / name
                contents = name.encode("ascii")
                file_contents[str(path)] = contents
                rows.append(
                    {
                        "split": split,
                        "group_id": group,
                        "filepath": str(path),
                        "label": label,
                        "class_idx": str(idx),
                        "sha256": sha256(contents).hexdigest(),
                    }
                )
            manifest_path = root / "splits.csv"
            with manifest_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)

            original_read_bytes = Path.read_bytes

            def read_bytes(path):
                if str(path) == rows[2]["filepath"]:
                    raise AssertionError("test image access")
                if str(path) in file_contents:
                    return file_contents[str(path)]
                return original_read_bytes(path)

            with (
                patch.object(Path, "read_bytes", read_bytes),
                patch.object(config, "SPLITS_CSV", manifest_path),
                patch.object(
                    probe_dinov2,
                    "SPLIT_SHA",
                    sha256(manifest_path.read_bytes()).hexdigest(),
                ),
                patch.object(
                    config,
                    "CLASS_NAMES",
                    [
                        "NonDemented",
                        "VeryMildDemented",
                        "MildDemented",
                        "ModerateDemented",
                    ],
                ),
            ):
                accepted = probe_dinov2.manifest()
            self.assertEqual(
                [row["filepath"] for row in accepted],
                [rows[0]["filepath"], rows[1]["filepath"]],
            )

    def test_frozen_manifest_rejects_changed_manifest_hash(self) -> None:
        with TemporaryDirectory() as tmp:
            manifest_path = Path(tmp) / "splits.csv"
            manifest_path.write_text(
                "split,group_id,filepath,label,class_idx,sha256\n", encoding="utf-8"
            )
            with (
                patch.object(config, "SPLITS_CSV", manifest_path),
                patch.object(probe_dinov2, "SPLIT_SHA", "0" * 64),
            ):
                with self.assertRaisesRegex(ValueError, "Unexpected frozen manifest"):
                    probe_dinov2.manifest()

    def test_frozen_manifest_rejects_group_split_leakage(self) -> None:
        with TemporaryDirectory() as tmp:
            manifest_path = Path(tmp) / "splits.csv"
            rows = [
                {
                    "split": "train",
                    "group_id": "shared",
                    "filepath": "x",
                    "label": "NonDemented",
                    "class_idx": "0",
                    "sha256": "x",
                },
                {
                    "split": "test",
                    "group_id": "shared",
                    "filepath": "y",
                    "label": "NonDemented",
                    "class_idx": "0",
                    "sha256": "y",
                },
            ]
            with manifest_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(reversed(rows))
            with (
                patch.object(config, "SPLITS_CSV", manifest_path),
                patch.object(
                    probe_dinov2,
                    "SPLIT_SHA",
                    sha256(manifest_path.read_bytes()).hexdigest(),
                ),
            ):
                with self.assertRaisesRegex(ValueError, "Shared group"):
                    probe_dinov2.manifest()


if __name__ == "__main__":
    from unittest import main

    main()
