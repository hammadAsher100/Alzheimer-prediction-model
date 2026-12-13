# Alzheimer MRI Classification

Four-class Alzheimer MRI image classification using only `Dataset/OriginalDataset/`:

- **Model A:** ConvNeXt V2-Femto, initialized from the ImageNet-1k FCMAE fine-tuned donor weights.
- **Model B:** a hybrid ConvNeXt V2-Femto + ResNet-18. Its ConvNeXt branch starts from Model A's selected training checkpoint; the ResNet-18 branch uses ImageNet weights. Projected spatial features are concatenated, passed through a squeeze-and-excitation channel gate, and classified by a fused head.

Model B is the assignment's hybrid of a recent deep learning architecture (ConvNeXt V2, 2023) and an established architecture (ResNet-18, 2016).

## Requirements

Use Python 3.13. The checked-in research `requirements.txt` installs the training and evaluation stack. The app has separate CPU-only dependencies in `app/requirements.txt`; install those for Streamlit instead of installing both requirement sets into one environment.

## Prepare the data

1. Download the dataset and copy the four class folders from its **original** image set into `Dataset/OriginalDataset/`.
2. Do not use `AugmentedAlzheimerDataset/`.
3. Keep the checked-in `data/splits.csv` unchanged. It is the frozen, group-isolated train/validation/test manifest. Do not run `clean_split.py` for normal training; that script creates a new split and requires an explicit `--force` to replace the frozen manifest.
4. Create the local 160 x 160 cache from the manifest:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python cache_dataset.py --image-size 160
```

Optional data inspection and near-duplicate auditing:

```powershell
python inspect_data.py
python audit_leakage_imbalance.py
```

The groups are inferred from image similarity, not verified patient identifiers. Group separation reduces known near-duplicate leakage; it cannot prove patient-level independence.

## Train Model A

Run Model A before Model B. This reproduces the recorded v2 recipe, selects checkpoints using validation macro-F1, and keeps training-time evaluation away from the official test set with `--val-only`:

```powershell
python train_model1.py --tag v2 --variant femto --mode finetune --image-size 160 --batch-size 32 --imbalance sampler --lr 0.00015 --head-lr 0.0004 --llrd 0.75 --ema 0.999 --epochs 20 --warmup-epochs 2 --min-lr 0.000001 --patience 10 --val-only
```

The selected training checkpoint is written to `outputs/model1_v2_best.pt`.

## Train Model B

Model B loads the selected Model A checkpoint into its ConvNeXt branch. Stage 1 freezes that branch and trains the ResNet branch and fusion components; stage 2 fine-tunes both branches:

```powershell
python train_model2.py --tag v2 --variant femto --branch-b-name resnet18 --image-size 160 --batch-size 32 --imbalance sampler --stage1-epochs 3 --stage2-epochs 6 --ema 0.99 --branch-a-ckpt outputs/model1_v2_best.pt --val-only
```

The selected Model B checkpoint is written to `outputs/model2_v2_best.pt`. Both training scripts save logs, histories, and validation artifacts under `outputs/`.

## Evaluate and export

Use validation only while developing and selecting configurations. Evaluate the official test split only after model choices are frozen, and only for the final evaluation:

```powershell
python evaluate.py --models model1 model2 --tag v2 --tta --splits train val test --save-figs --verify-exports --leakage-quartiles
```

This command evaluates the test set; do not use it repeatedly for tuning. The saved historical v2 comparison is in `outputs/metrics/terminal_comparison_v2.txt`.

After selecting and evaluating the training checkpoints, create the compact application exports:

```powershell
python export_weights.py
```

The production inference files are `models/model1_v2.pt` and `models/model2_v2.pt`.

## Predict with the saved models

```powershell
python predict.py --image demo_images/moderate_1.jpg --tag v2 --tta
```

## Run the Streamlit app

For local CPU inference, install the app-specific dependencies in the same active environment, then launch the app:

```powershell
python -m pip install -r app/requirements.txt
streamlit run app/app.py
```

The app loads the v2 exports through `inference.py`. It does not need the training dataset or research checkpoints when both files under `models/` are present.

## Run the existing tests

```powershell
python -m unittest discover -s tests -p "test_*.py"
```

## Git workflow

Stage only the files you intend to publish; do not use `git add .` because local datasets, caches, logs, and experiments may be present in the working tree.

```powershell
git status --short
git add README.md
git commit -m "Document project execution commands"
git push origin main
```
