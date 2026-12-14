# Final project handoff · v3

[Live application](https://alzheimer-prediction-model.streamlit.app/) · [Evaluation tables](outputs/metrics/terminal_comparison_v3.txt) · [Curated demo provenance](demo_manifest.csv)

This educational application classifies individual MRI slices into four dementia stages. It is unsuitable for clinical diagnosis.

## Application

Use Python 3.12 and the CPU packages in app/requirements.txt. Run from the project root.

```powershell
py -3.12 -m venv .venv-app
.venv-app\Scripts\python -m pip install -r app/requirements.txt
.venv-app\Scripts\python -m streamlit run app/app.py
.venv-app\Scripts\python verify_release.py
.venv-app\Scripts\python predict.py --image demo_images/mild_2.jpg --tag v3 --tta
```

Streamlit Community Cloud should use main, app/app.py and Python 3.12. Predictions use inference.py. The dashboard reads outputs/metrics/summary.json and versioned tables. On load app/runtime.py checks the evaluated SHA-256, input size, label order and tag before inference. Each FP16 export is restored to float32 on CPU without a donor download.

| Export | SHA-256 |
|---|---|
| models/model1_v3.pt | 14f43719f20acea39da12c946a5baa30e0794019db13984b801149cc944025e0 |
| models/model2_v3.pt | f9242f1b7b67137c272d302f94353d2e5e2e7c9316edc3d934d6b7b7758c984c |

## Architecture and training

Model A uses the project implementation of ConvNeXt V2-Femto (2023) in common/models/convnextv2.py. The timm FCMAE ImageNet donor matched all 140 state keys and produced identical features and logits at 160 and 224 pixels. The 224px training run used AdamW, weight decay 0.05 with parameter exemptions, base LR 0.0001, classifier LR 0.0003, layer decay 0.75, two warmup epochs, cosine decay, EMA 0.999, gradient clipping at 1 and patience 7. Epoch 24 won on validation macro-F1. Epoch 25 tied it.

Model B uses common/models/hybrid.py. It strictly loads A's selected EMA weights and combines them with ImageNet ResNet-18. The project implements the hybrid projections, concatenation, SE gate, pooling, normalization, dropout 0.3 and classifier. common/models/resnet18.py wraps torchvision layers. A requirement to implement every ResNet block by hand would need separate confirmation. Stage 1 kept A frozen and ResNet batch statistics fixed, training the remaining components at 0.001 for three epochs. Stage 2 started at the best stage 1 checkpoint (epoch 3), trained all branches for six epochs at 0.00002, 0.0001 and 0.0005 for A, ResNet and fusion respectively, and selected epoch 4 with EMA 0.99. Both stages used AdamW, one warmup epoch, cosine scheduling and auxiliary loss coefficient 0.3.

Both models used CPU float32, batch size 16, seed 42, 224×224 full-field input and the train-only augmentation in common/preprocess.py. Foreground clipping, cropping, DINOv2, HOG and additional loss weighting were excluded from these runs.

## Reproduce in a separate research checkout

Use Python 3.13 with the research requirements. Place only the four original class directories in Dataset/OriginalDataset. Keep data/splits.csv unchanged. Cache or download the timm ImageNet and torchvision ResNet-18 donors before offline use. The equivalent commands below add --val-only to the original A launch. Append --resume to resume from the last complete epoch. Full training checkpoints and image caches are local.

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python cache_dataset.py --image-size 224 --development-only
python train_model1.py --tag sprint_dino_a --mode finetune --imbalance sampler --epochs 25 --llrd 0.75 --ema 0.999 --image-size 224 --batch-size 16 --patience 7 --out-prefix outputs/experiments/final_sprint/modela --val-only
python train_model2.py --tag sprint_b --variant femto --branch-b-name resnet18 --image-size 224 --batch-size 16 --imbalance group_sampler --stage1-epochs 3 --stage2-epochs 6 --ema 0.99 --branch-a-ckpt outputs/outputs/experiments/final_sprint/modela_best.pt --val-only
```

The duplicated outputs directory reflects the original CLI prefix. final_sprint.py automates continuation and validation in the original workspace with cached donors. prepare_v3.py requires those staged validation weights and branch hash. It writes the locked v3 selection and exports in a research checkout. Use a clean run directory when changing configurations. The original A process did not save random states. New common/engine.py checkpoints also restore sampler, Python, NumPy and Torch random states.

For a full export, run the block below immediately after caching development images. Skip the two manual training commands above because final_sprint.py runs both and records the exact Model A hash before starting Model B. The following commands describe the locked evaluation. Run only after selection, with the original similarity cache from audit_leakage_imbalance.py. A new run writes metrics in the current checkout. Preserve the published bundle.

```powershell
python final_sprint.py
python prepare_v3.py
python cache_dataset.py --image-size 224
$env:OMP_NUM_THREADS='8'
$env:MKL_NUM_THREADS='8'
python evaluate.py --models model1 model2 --tag v3 --tta --splits train val test --save-figs --verify-exports --leakage-quartiles --batch-size 16
```

The historical v2 exports and versioned results remain in models/ and outputs/metrics/. Earlier summary files and the gallery are archived under outputs/history/v2. Git revision 2ade185 preserves the previous published bundle. Research caches and temporary checks stay local. The submitted report remains historical.

## Data Leakage Prevention and Class Imbalance Handling

The frozen manifest contains 6,400 unique SHA-256 values. All 5,127 pairs flagged by the original similarity audit stay within inferred groups. The split assigns 1,221 groups to training, 248 to validation and 251 to test, with zero shared group IDs. The original audit linked ResNet embedding cosine ≥0.98 or cosine ≥0.975 with perceptual hash distance ≤4. Twelve groups span labels. Group IDs are inferred. They cannot verify patient independence.

| Class | Original | Train | Validation | Test | Training groups containing class | A expected draws per image per epoch |
|---|---:|---:|---:|---:|---:|---:|
| NonDemented | 3,200 | 2,286 | 457 | 457 | 611 | 0.50 |
| VeryMildDemented | 2,240 | 1,600 | 320 | 320 | 442 | 0.71 |
| MildDemented | 896 | 640 | 128 | 128 | 168 | 1.79 |
| ModerateDemented | 64 | 44 | 12 | 8 | 13 | 25.97 |

Model A v3 and both historical v2 models use PyTorch WeightedRandomSampler with replacement. Each epoch draws 4,570 examples with per-image probability 1/(4 × training count of that class). Each class has probability 25% and an expected 1,142.5 draws. Counts fluctuate. Groups constrain splitting. The historical sampler gives no extra correction for group size, so one 16-image Moderate group receives about 415 draws per epoch. Repetition does not add independent patients. Model B v3 uses group_sampler in both stages. For class c, let n(c,g) be the number of training scans in group g with label c. A scan has probability 1 / [4 × √n(c,g) × Σh √n(c,h)]. This preserves 25% per class and 1,142.5 expected draws per class. It reduces expected draws from the largest Moderate group from 415 to 211 while increasing exposure for a singleton Moderate scan from 26 to 53. The largest Mild group falls from 75 to 25 expected draws. These are expectations, not logged draw counts. Model A uses groups only to isolate splits.

Both models use cross-entropy with 0.1 label smoothing without additional class weights. The hybrid adds auxiliary classification losses.

Training alone uses random horizontal flips (50%), rotations up to 15°, shifts up to 8%, scale 0.85–1.15, brightness and contrast variation up to 20% and Gaussian noise up to 0.03. Each grayscale image is copied into three channels, bilinearly resized, scaled to [0,1] and normalized once using fixed ImageNet statistics. There is no fitted image scaler or supervised feature cache. The audit reproduced every train and validation cache entry at 160 and 224 pixels from OriginalDataset and verified the source hashes and labels. The ImageNet donor weights have no known project-specific training. Source-level overlap cannot be ruled out from metadata alone.

Selection uses validation macro-F1. The test split is reserved for locked evaluation. Six-view TTA averages probabilities over the original, horizontal flip and four two-pixel translations. The validation and test images receive no random training augmentation. Validation has been reused for development. A separate 48×48 pixel audit found 261/917 validation images with a training correlation ≥0.99. At that cutoff, v2 accuracy was 89.27% versus 74.54% elsewhere for A and 89.66% versus 74.70% for B. This association limits generalization claims. Moderate recall of 8/8 on historical test has an image-level Wilson 95% interval of 67.6–100% with further uncertainty from related slices.

See [per-class metrics and confusion matrices](outputs/metrics/terminal_comparison_v3.txt) and [curated training examples](demo_manifest.csv). The demo images illustrate functionality and are excluded from independent performance claims.

## Locked evaluation

The release uses the best validation macro-F1 checkpoints. Selection compared both candidates independently against v2 before the final test run. Validation TTA accuracy rose by 2.51 percentage points for A and 4.80 for B. On the 656 validation scans below the 0.99 correlation cutoff, accuracy rose from 74.54% to 77.13% for A and 74.70% to 80.03% for B. Mild validation recall increased from 77/128 to 94/128 and 81/128 to 100/128 respectively. Both retained 12/12 Moderate. Equal probability fusion reached 82.66% validation accuracy, below B. Temperature 1.1 and 1.2 increased log loss, so probabilities use the original scale.

| Metric | Model A | Model B |
|---|---:|---:|
| Train accuracy | 99.26% | 99.08% |
| Validation accuracy | 81.24% | 83.75% |
| Test accuracy | 80.61% | 82.48% |
| Historical v2 test accuracy | 76.45% | 78.09% |
| Change on the same test scans | +4.16 pp | +4.38 pp |
| Test macro precision | 83.19% | 84.62% |
| Test macro recall / balanced accuracy | 84.55% | 85.39% |
| Test macro-F1 | 0.83716 | 0.84921 |
| Test weighted F1 | 0.80582 | 0.82425 |
| Test macro OvR AUC | 0.93785 | 0.94109 |
| Test ECE | 0.04679 | 0.03985 |
| Train minus test accuracy | 18.64 pp | 16.61 pp |
| Parameters | 4,849,780 | 16,331,524 |
| Export size | 9.29 MiB | 31.25 MiB |
| CPU p50 / p95, 8 threads, six views | 131.45 / 154.24 ms | 327.47 / 410.43 ms |

| Test class | A precision / recall / F1 | B precision / recall / F1 |
|---|---|---|
| NonDemented | .850 / .867 / .858 | .866 / .891 / .878 |
| VeryMildDemented | .793 / .719 / .754 | .810 / .744 / .775 |
| MildDemented | .685 / .797 / .736 | .709 / .781 / .743 |
| ModerateDemented | 1 / 1 / 1 | 1 / 1 / 1 |

Test confusion matrices use the class order above, with true classes in rows and predictions in columns.

```text
A                     B
396  52   9   0       407  43   7   0
 52 230  38   0        48 238  34   0
 18   8 102   0        15  13 100   0
  0   0   0   8         0   0   0   8
```

Both models improved test macro-F1. A recovered 102 Mild cases versus 104 previously, B recovered 100 versus 99. The paired group-bootstrap 95% interval for B minus A macro-F1 was −0.00404 to +0.03162. The 913 test images had been evaluated historically and are a reused benchmark. No post-test changes were made to model selection. The 90% goal remains unmet.

## File map and verification

- Training entry points are train_model1.py and train_model2.py. Shared data, augmentation and optimization are in common/dataset.py, common/preprocess.py and common/engine.py. config.py sets the v3 inference default.
- Source checkpoints are outputs/model1_v3_best.pt and outputs/model2_v3_best.pt, prepared from the local sprint best states. Training history and plots live in outputs/metrics and outputs/figures. The original launch stopped after saving all 25 epochs when the then-absent test cache was requested. No test inference occurred until both choices were locked.
- The Streamlit entry point is app/app.py. The runtime uses app/requirements.txt and the app/views pages. Grad-CAM remains only in the research code. The cache builder no longer overwrites demos.
- Run python -m pytest tests in the research environment and python tests/test_convnextv2_parity.py --sizes 160 224 with timm weights available. See APPLICATION_CLEANUP_REPORT.md for end-to-end checks. No credentials are required for local inference.
- Archived development notes include PROGRESS.md, STRATEGIC_REASSESSMENT.md and DATASET_PROVENANCE_AUDIT.md. Some research-only scripts and caches referenced there are local. The deployable bundle excludes Dataset, training checkpoints, environments, credentials and scratch files.
