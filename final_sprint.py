"""Resume the 224px sprint, then compare validation predictions. No test loader."""
import csv
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from common.dataset import CachedMRIDataset, make_dataloader
from common.metrics import compute_classification_metrics
from common.utils import load_checkpoint, save_json, sha256_file
from evaluate import predict_loader
from export_weights import _prepare_export
from inference import load_model1, load_model2

ROOT = Path("outputs/outputs/experiments/final_sprint")
A = ROOT / "modela_best.pt"
B = Path("outputs/model2_sprint_b_best.pt")


def train():
    last = ROOT / "modela_last.pt"
    state = load_checkpoint(last) if last.exists() else {}
    if state.get("epoch", 0) < 25 and state.get("epochs_no_improve", 0) < 7:
        subprocess.run([sys.executable, "train_model1.py", "--tag", "sprint_dino_a",
                        "--mode", "finetune", "--imbalance", "sampler", "--epochs", "25",
                        "--llrd", "0.75", "--ema", "0.999", "--image-size", "224",
                        "--batch-size", "16", "--patience", "7", "--out-prefix",
                        "outputs/experiments/final_sprint/modela", "--val-only", "--resume"], check=True)
    state = load_checkpoint(last)
    best = load_checkpoint(A)
    assert state["best_epoch"] == best["epoch"] and best["config"]["tag"] == "sprint_dino_a"
    assert state["epoch"] == 25 or state["epochs_no_improve"] >= 7
    marker = ROOT / "branch_a.sha256"
    if marker.exists():
        assert marker.read_text() == sha256_file(A)
    else:
        assert not B.exists()
        marker.write_text(sha256_file(A))
    del state, best
    if not Path("outputs/model2_sprint_b_metrics.json").exists():
        subprocess.run([sys.executable, "train_model2.py", "--tag", "sprint_b",
                        "--variant", "femto", "--branch-b-name", "resnet18",
                        "--image-size", "224", "--batch-size", "16", "--imbalance", "group_sampler",
                        "--stage1-epochs", "3", "--stage2-epochs", "6", "--ema", "0.99",
                        "--branch-a-ckpt", str(A), "--val-only", "--resume"], check=True)


@torch.inference_mode()
def validate():
    rows = [r for r in csv.DictReader(open("data/splits.csv", encoding="utf-8-sig")) if r["split"] == "val"]
    data = CachedMRIDataset("val", image_size=224)
    assert np.array_equal(data.labels, [int(r["class_idx"]) for r in rows])
    loader = make_dataloader(data, batch_size=16)
    for key, path, tag, load in (("model1", A, "sprint_dino_a", load_model1),
                                 ("model2", B, "sprint_b", load_model2)):
        export = ROOT / (key + ".pt")
        _prepare_export(path, export, key, tag)
        model, meta = load(export, device="cpu")
        assert tuple(meta["image_size"]) == (224, 224)
        for tta in (False, True):
            dest = ROOT / f"{key}_tta{int(tta)}.npz"
            digest = sha256_file(export)
            if dest.exists() and np.load(dest)["sha"].item() == digest:
                z = np.load(dest)
                y, p = z["labels"], z["probs"]
            else:
                y, p = predict_loader(model, loader, torch.device("cpu"), (224, 224), tta)
                tmp = dest.with_suffix(".tmp.npz")
                np.savez(tmp, labels=y, probs=p, sha=digest)
                tmp.replace(dest)
            scores = compute_classification_metrics(y, p)
            save_json(scores, dest.with_suffix(".json"))
            print(key, tta, scores["accuracy"], scores["macro_f1"], scores["confusion_matrix"], flush=True)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "8"
    torch.set_num_threads(8)
    train()
    validate()
