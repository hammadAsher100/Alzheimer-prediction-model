"""Stage selected development weights, record validation parity references and lock v3."""
import csv
import shutil

import torch

from common.utils import load_checkpoint, save_checkpoint, sha256_file
from common.metrics import compute_classification_metrics
from export_weights import export_weights
from final_sprint import A, B, ROOT, CachedMRIDataset, make_dataloader, predict_loader, load_model1, load_model2
import config


@torch.inference_mode()
def prepare():
    torch.set_num_threads(8)
    assert (ROOT / "branch_a.sha256").read_text() == sha256_file(A)
    out = config.OUTPUT_DIR
    selection = out / "metrics/selection_val.csv"
    with selection.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        records = [dict(r, selected=False) for r in reader if r["tag"] != "v3"]
    for key, source, loader in (("model1", A, load_model1), ("model2", B, load_model2)):
        state = load_checkpoint(source)
        state["config"]["tag"] = "v3"
        checkpoint = out / f"{key}_v3_best.pt"
        save_checkpoint(state, checkpoint)
        shutil.copyfile(source.with_name(source.name.replace("_best.pt", "_history.csv")),
                        out / f"{key}_v3_history.csv")
        model, meta = loader(checkpoint, device="cpu")
        assert meta["image_size"] == (224, 224)
        model.to(memory_format=torch.channels_last)
        y, p = predict_loader(model, make_dataloader(CachedMRIDataset("val", 224), batch_size=16),
                              torch.device("cpu"), (224, 224), True)
        score = compute_classification_metrics(y, p)
        print(key, state["epoch"], score["accuracy"], score["macro_f1"], score["confusion_matrix"], flush=True)
        records.append(dict(model_key=key, tag="v3", checkpoint=checkpoint.name, image_size=224,
                            tta=True, n=len(y), macro_f1=score["macro_f1"], selected=True))
    for key, path in zip(("model1", "model2"), export_weights("v3", "v3")):
        fresh = load_checkpoint(path)["state_dict"]
        staged = load_checkpoint(ROOT / f"{key}.pt")["state_dict"]
        assert fresh.keys() == staged.keys() and all(torch.equal(fresh[k], staged[k]) for k in fresh)
        print(path.name, sha256_file(path))
    with selection.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    prepare()
