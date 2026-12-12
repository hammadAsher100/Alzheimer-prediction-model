# Alzheimer MRI Classification

## Windows setup

Use Python 3.13 with CPU PyTorch. Keep the checked-in `data/splits.csv` unchanged.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p "test_*.py"
```

## Predict with the bundled v2 exports

```powershell
python predict.py --image demo_images/moderate_1.jpg --tta
```

## Streamlit on the ui branch

```powershell
python -m pip install -r requirements-ui.txt
streamlit run app/app.py
```

## Prepare missing local caches

Place the original class folders in `Dataset/OriginalDataset/`. Run the audit only if `outputs/audit/audit_features_cache.npz` is missing.

```powershell
python inspect_data.py
python audit_leakage_imbalance.py
python cache_dataset.py --image-size 160
```

## Rebuild exports only from the selected local training checkpoints

```powershell
python export_weights.py
```

## Final comparison

Use `outputs/metrics/terminal_comparison_v2.txt` for the saved run. Run the following command once after validation selection when producing a new final evaluation.

```powershell
python evaluate.py --models model1 model2 --tag v2 --tta --splits train val test --save-figs --verify-exports --leakage-quartiles
```
