"""Validate the frozen audit and deployed demo inputs without test inference."""
import csv
import hashlib
import json
from pathlib import Path
from collections import Counter

import torch
import inference
from app.settings import STAGES, DEMO_OPTIONS


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify():
    torch.set_num_threads(2)
    with open("data/splits.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    lookup = {r["filepath"]: r for r in rows}
    train = {r["sha256"]: r for r in rows if r["split"] == "train"}
    assert len(rows) == len(lookup) == len({r["sha256"] for r in rows}) == 6400
    assert all(Path(r["filepath"]).parent == Path("Dataset/OriginalDataset", r["label"]) for r in rows)
    assert len({r["group_id"] for r in rows}) == len({(r["group_id"], r["split"]) for r in rows})
    with open("outputs/audit/near_duplicate_pairs.csv", encoding="utf-8-sig") as f:
        edges = list(csv.DictReader(f))
    assert all(lookup[e["file_a"]]["group_id"] == lookup[e["file_b"]]["group_id"] for e in edges)
    print("Contained edges", len(edges), Counter(r["label"] for r in train.values()))
    bundle = json.loads(Path("outputs/metrics/summary.json").read_text())
    records = []
    for i, key in enumerate(DEMO_OPTIONS):
        path = Path("demo_images", key + ".jpg")
        r = train[digest(path)]
        assert r["label"] == STAGES[i // 2]
        records.append(dict(demo=key, **r))
    for key, loader in (("model1", inference.load_model1), ("model2", inference.load_model2)):
        record = bundle["models"][key]
        path = Path(record["checkpoint"])
        assert digest(path) == record["sha256"]
        model, meta = loader(path, device="cpu")
        assert not model.training and tuple(meta["class_names"]) == STAGES
        assert list(meta["image_size"]) == record["image_size"] and bundle["tta"]
        for row in records:
            def predict():
                return inference.predict_single(model, Path("demo_images", row["demo"] + ".jpg"),
                    image_size=meta["image_size"], class_names=meta["class_names"], tta=True)
            pred = predict()
            assert pred["probabilities"] == predict()["probabilities"]
            row[key] = pred["predicted_class"]
            row[key+"_confidence"] = pred["confidence"]
            assert row[key] == row["label"], row
    with open("demo_manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    for r in records:
        print(r["demo"], r["model1_confidence"], r["model2_confidence"])


if __name__ == "__main__":
    verify()
