# Alzheimer MRI Classification (AI CSC 411)

PyTorch classification pipeline on `Dataset/OriginalDataset` using a custom **ConvNeXt V2-Femto** (Model 1) and a **ConvNeXt V2-Femto + ResNet-18** SE-gated hybrid (Model 2), evaluated with group-aware pseudo-patient splits (`data/splits.csv`).

## Environment Setup

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Pipeline Commands

```bash
# 1. Data audit & group-aware splits (OriginalDataset only)
python inspect_data.py
python audit_leakage_imbalance.py
python clean_split.py
python cache_dataset.py

# 2. ConvNeXt V2 parity verification
python tests/test_convnextv2_parity.py

# 3. Train Model 1 (ConvNeXt V2-Femto) and Model 2 (Hybrid)
python train_model1.py --mode finetune --imbalance sampler
python train_model2.py --imbalance sampler

# 4. Evaluation & CLI inference (after Gate 4)
python evaluate.py --split test
python predict.py --image demo_images/moderate_1.jpg
```
