"""Cross-check published tables, model identity and figures without running inference."""
import csv
import hashlib
import json
from pathlib import Path
from unittest import TestCase

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "outputs" / "metrics"


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class PublishedBundleTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = json.loads((METRICS / "summary.json").read_text(encoding="utf-8"))
        cls.frozen = rows(ROOT / "data" / "splits.csv")

    def test_frozen_split(self):
        self.assertEqual(len(self.frozen), 6400)
        self.assertEqual(len({row["sha256"] for row in self.frozen}), len(self.frozen))
        self.assertTrue(all(row["filepath"].startswith("Dataset/OriginalDataset/") for row in self.frozen))
        self.assertEqual(len({row["group_id"] for row in self.frozen}),
                         len({(row["group_id"], row["split"]) for row in self.frozen}))

    def test_selected_weights(self):
        self.assertTrue(self.summary["tta"])
        self.assertEqual(self.summary["tag"], "v2")
        for key in ("model1", "model2"):
            meta = self.summary["models"][key]
            self.assertEqual(meta["image_size"], [160, 160])
            self.assertEqual(meta["checkpoint"], f"models/{key}_v2.pt")
            self.assertEqual(digest(ROOT / meta["checkpoint"]), meta["sha256"])
            check = self.summary["export_validation"][key]
            self.assertLessEqual(abs(check["source_macro_f1"] - check["export_macro_f1"]), .001)
            self.assertEqual(check["export_macro_f1"], self.summary["results"]["val"][key]["macro_f1"])

    def test_tables_and_figures(self):
        table = rows(METRICS / "comparison_table.csv")
        self.assertEqual(len(table), 6)
        for split, n in (("train", 4570), ("val", 917), ("test", 913)):
            expected = [(r["filepath"], r["label"], r["group_id"]) for r in self.frozen if r["split"] == split]
            self.assertEqual(len(expected), n)
            for key in ("model1", "model2"):
                with self.subTest(split=split, model=key):
                    stats = self.summary["results"][split][key]
                    self.assertEqual(stats["n_samples"], n)
                    csv_row, = [r for r in table if r["split"] == split and r["model_key"] == key]
                    for metric in ("accuracy", "balanced_accuracy", "macro_f1", "macro_ovr_auc", "ece"):
                        self.assertEqual(float(csv_row[metric]), stats[metric])
                    pred = rows(METRICS / f"predictions_{key}_v2_{split}.csv")
                    self.assertEqual([(r["path"], r["true_label"], r["group_id"]) for r in pred], expected)
                    cm = stats["confusion_matrix"]
                    self.assertEqual([sum(r) for r in cm], [c["support"] for c in stats["per_class"].values()])
                    self.assertEqual(sum(map(sum, cm)), n)
                    if split != "train":
                        groups = [r for r in self.summary["similarity_quartiles"]
                                  if r["model"] == key and r["split"] == split]
                        self.assertEqual(len(groups), 4)
                        self.assertEqual(sum(r["n"] for r in groups), n)
            for name in ("comparison_bars", "roc_curves", "confusion_model1", "confusion_model2"):
                with Image.open(ROOT / "outputs" / "figures" / f"{name}_v2_{split}.png") as figure:
                    figure.verify()

    def test_paired_statistics_and_gallery(self):
        stats = self.summary["test_statistics"]
        agreement = stats["agreement_mcnemar"]
        self.assertEqual(sum(agreement[k] for k in ("both_right", "both_wrong", "only_model1_right",
                                                   "only_model2_right")), 913)
        self.assertEqual(stats["group_bootstrap_macro_f1_diff"]["n_groups"], 251)
        gallery = rows(METRICS / "thumbs" / "thumbs_manifest.csv")
        self.assertEqual(len(gallery), self.summary["misclassified_thumbs_count"])
        for row in gallery:
            self.assertTrue((METRICS / "thumbs" / row["thumb"]).is_file())
            self.assertTrue(any(row[k] != row["true_label"] for k in ("model1_pred", "model2_pred")))
