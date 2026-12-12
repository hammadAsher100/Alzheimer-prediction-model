from __future__ import annotations
import csv, json
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import config
from common.dataset import CachedMRIDataset, make_dataloader
from common.preprocess import preprocess_uint8_tensor
from inference import load_model1, load_model2


def heads(seed=42):
    return {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=seed)),
        "SVM": make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf", class_weight="balanced", random_state=seed)),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_leaf_nodes=15, l2_regularization=1.0, random_state=seed),
    }


def score(y, pred):
    return {"accuracy": float(accuracy_score(y,pred)), "balanced_accuracy":float(balanced_accuracy_score(y,pred)),
            "macro_f1":float(f1_score(y,pred,average="macro",zero_division=0)),
            "moderate_recall":float(recall_score(y,pred,labels=[3],average=None,zero_division=0)[0])}


def embeddings(model_key):
    model, meta = (load_model1(tag="v2") if model_key=="model1" else load_model2(tag="v2"))
    model.eval().to(memory_format=torch.channels_last)
    output={}
    with torch.inference_mode():
        for split in ("train","val","test"):
            ds=CachedMRIDataset(split,image_size=160)
            loader=make_dataloader(ds,batch_size=32)
            chunks=[]
            for raw,_ in loader:
                x=preprocess_uint8_tensor(raw,160).to(memory_format=torch.channels_last)
                if model_key=="model1":
                    feat=model.forward_pre_logits(x)
                else:
                    _,fa,fb=model.forward_features(x)
                    feat=torch.cat((fa.mean((-2,-1)),fb.mean((-2,-1))),dim=1)
                chunks.append(feat.cpu().numpy())
            output[split]=np.concatenate(chunks).astype(np.float32)
            assert len(output[split])==len(ds)
    del model
    return output


def main():
    torch.set_num_threads(2)
    meta_rows=list(csv.DictReader(open(config.SPLITS_CSV,encoding="utf-8")))
    audit_meta=list(csv.DictReader(open(config.AUDIT_DIR/"dedup_metadata.csv",encoding="utf-8")))
    with np.load(config.AUDIT_DIR/"audit_features_cache.npz") as z: audit=z["embeddings"].copy()
    if len(audit)!=len(audit_meta): raise ValueError("audit embedding order mismatch")
    audit_map={(r["filepath"],r["sha256"]):audit[i] for i,r in enumerate(audit_meta)}
    x=np.stack([audit_map[(r["filepath"],r["sha256"])] for r in meta_rows])
    y=np.array([int(r["class_idx"]) for r in meta_rows])
    groups=np.array([r["group_id"] for r in meta_rows])
    cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)
    results=[]
    for name,est in heads().items():
        pred=np.full_like(y,-1)
        for tr,va in cv.split(x,y,groups):
            fit=heads()[name]
            fit.fit(x[tr],y[tr]); pred[va]=fit.predict(x[va])
        results.append({"embedding":"EXTRA | Frozen ImageNet ResNet-18 audit embeddings","head":name,"protocol":"5-fold StratifiedGroupKFold on all originals","n":len(y),**score(y,pred)})
    outdir=config.OUTPUT_DIR/"metrics"
    outdir.mkdir(parents=True,exist_ok=True)
    def save_current():
        with (outdir/"classical_heads_extra.csv").open("w",newline="",encoding="utf8") as f:
            fields=sorted({k for r in results for k in r})
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(results)
        (outdir/"classical_heads_extra.json").write_text(json.dumps(results,indent=2),encoding="utf8")
    save_current()
    for key in ("model1","model2"):
        feats=embeddings(key)
        ys={s:np.array([int(r["class_idx"]) for r in meta_rows if r["split"]==s]) for s in ("train","val","test")}
        for name in heads():
            est=heads()[name]; est.fit(feats["train"],ys["train"])
            for split in ("train","val","test"):
                pred=est.predict(feats[split])
                results.append({"embedding":f"EXTRA | Fine-tuned {key} pooled branch features","head":name,"protocol":"fixed group-isolated split","split":split,"n":len(pred),**score(ys[split],pred)})
    save_current()
    for r in results: print(r)

if __name__=="__main__":main()
