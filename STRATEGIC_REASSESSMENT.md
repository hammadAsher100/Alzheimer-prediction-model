# Strategic reassessment of Alzheimer MRI classification

14 December 2026 · Research only · OriginalDataset

## Decision

**Retain the existing A and B. No experimental replacement qualifies.** An independent similarity check found that the original inferred groups can separate strongly correlated slices. The experimental stack reached 73.00% on the original three-fold groups, then fell to 53.79% and 51.59% in two deliberately conservative grouping checks with nearly the same training counts. Both checks yielded one correct Moderate image out of 44. These results concern the experimental stack. They do not measure deployed model performance on the new partitions.

**The principal risk is confusing recognition of similar slices with transfer to new people.** The 80.26% historical score is reproducible from saved predictions. Of its 917 validation images, 261 have a training neighbor with 48×48 intensity correlation ≥.99. The historical classifier got 243/261 (93.10%) right versus 493/656 (75.15%) elsewhere. Neither subset estimates independent-patient performance. Original source IDs and a separate external evaluation would resolve much more uncertainty than another head search. See the [cross-group examples](outputs/experiments/reassessment/correlated.png) and the linked-group results below.

## Evidence and historical corrections

The audit uses the source, experiment logs and saved outputs. See [historical timeline](PROGRESS.md), [handoff](FINAL_PROJECT_HANDOFF.md), [original execution](artifacts/superpowers/execution.md), [validation selection](outputs/metrics/selection_val.csv) and [experiment directory](outputs/experiments/). Distinct evaluation populations must stay separate.

| Historical line | Measured evidence | Interpretation |
|---|---|---|
| Imbalance and size | Four-epoch best validation F1 .3234 plain, .4351 weighted, .6314 equal draws. Five-epoch 128 vs 160 gave .6396 vs .6721. | Short selection pilots, 12 validation Moderate images in one group. |
| Production | v1 validation F1 .7825/.8025 with TTA. v2 ConvNeXt V2 Femto A and SE-gated A + ResNet18 B scored 78.74%/.8041 and 78.95%/.8077. | A initialized from ImageNet, B initialized from A and ImageNet, 3 frozen and 6 joint epochs. A six-view TTA gained only 0.76 percentage points over epoch 20 single view (77.97%). |
| Historical 80.26% | Frozen B branch features plus DINOv2 CLS and mean patch, training-only scaler and balanced logistic C=1. 736/917, F1 .81155, BA .80163. B-only head 733/917, .81096/.79906. | +3 net correct, paired group bootstrap accuracy difference −1.37 to +2.01 pp. Versus production B +12 correct but 10 fewer Mild, BA down .0056. Same validation reused for backbone and candidate selection. No independent fusion score. |
| Other validation experiments | Frozen DINO CLS RBF 76.88% with Moderate 1/12. Two-epoch MixUp and ordinal variants ~76%. B regional 79.39% and mean 79.93% are distinct rows. Alignment 78.30%. | No evidence that another global pooling tweak or two-epoch fine-tune closes the gap. Historical [spatial](outputs/experiments/spatial/validation.csv), [fusion](outputs/experiments/originals/validation.csv), [paired bootstrap](outputs/experiments/originals/group_bootstrap.csv). |
| Medical and self-supervised pilots | One-epoch DINO last two blocks .5588/.3299. RadImageNet ResNet50 logistic .5614/.4871, matched ImageNet .5640/.4324. DenseNet121 medical logistic .6185/.6121 vs .6087/.5090. Medical MLP .6500/.4818, Moderate .071. | Premature to reject DINO adaptation for convergence. DenseNet details supersede mistaken duplicate ResNet row in the early registry. |
| DenseNet adaptation | 318/318 ResNet, 725/725 DenseNet mapping. DenseNet linear transfer on 24 images had identical decisions and max float64 logit error 9.61e−13. Transferred .6179/.6056, adapted .5995/.5526, Moderate .714 to .429. Grouped logistic .6177/.5525. | Keep exploratory. Earlier DenseNet head runs selected on their scoring partition. The fine-tune changed several factors together. No isolation of distillation effect. |
| Legacy internal baselines | A .5988/.6093, B .4990/.4409, oversampling A .6323/.6210. | Incomplete optimizer, missing state continuity, incorrect B initialization/staging. An earlier run also double-normalized. Legacy 2×/3× exposed Moderate to 42.9% of draws. Do not resume these. |
| Corrected fold 0 | Equal .6159/.6151, square root .6316/.6267, natural unfinished at epoch 14. Balanced Softmax .6422/.5646 with natural-prior rule, Moderate .429. | Folds are development data. Raw logits and natural-prior decisions address different targets. Do not repeat prior search. |
| Corrected representations | 224 .6041/.6091, padded 160 .6284/.5980, contrastive .6343/.6284, ordinal .6408/.6183, hierarchy .6382/.6407 on fold 0. | Contrastive masks same-group pairs without enforcing diverse batches. Hierarchy adds one correct Moderate and zero Mild. Unreplicated. Spatial attention paused at epoch 11 inner .5525/.5288. Head replacement reset the classifier and norm too. |
| Decoupling | Original selected logistic .6520/.6361, .6592/.5713, .6122/.5164. Separate [grid](outputs/experiments/corrected_v2/head_summary_3fold.json) excluded C=.01. Mean logistic .6425/.5751, MLP .6481/.5781, RBF .6379/.5628, cosine .6267/.5523, ordinal .6387/.5561. | MLP hit iteration cap on two folds. Old grid computed all outer candidates before reducing by stop metrics. Comparisons remain exploratory. |

## Why the estimates differ

The .8026 result uses all 4,570 training images, a different ensemble, a repeatedly inspected validation set and 248 validation groups. The .6236 reference uses a single model on 2,538–2,542 fit images, single-view EMA and separate group stopping sets of 505–508. Reconstructing the corrected three-fold baseline gives mean F1 .5613, BA .5347. Fold accuracies 63.16%, 64.08%, 59.84%. Fold 0 is heavily reused and even folds 1 and 2 have seen head selection. None is an untouched performance estimate.

A [fixed diagnostic](outputs/experiments/reassessment/matched_dino.csv) keeps the frozen DINOv2-S/14 embedding, fit-only StandardScaler and C=10 RBF SVM constant. Each pair scores the same learned model on two evaluation populations. The second size adds the unused stopping groups without selecting on them. Full-size result comes from the prior saved validation table.

| Fit images | Internal outer accuracy / F1 / BA | Same model on validation |
|---|---|---|
| ~2,541 | 65.45% / .5206 / .4805 | 69.43% / .4776 / .4636 |
| ~3,047 | 67.42% / .5450 / .5069 | 71.46% / .5405 / .5078 |
| 4,570 | Overlap would invalidate comparison | 76.66% / .5808 / .5468 |

Data volume and group composition matter. Approximately four points of accuracy differ by evaluation population on average, while the individual large-fit differences range from −2.92 to +7.99 pp. The same validation with ~2,029 extra training rows gained 7.23 pp for this probe. This measures quantity together with which groups become available. These numbers cannot be added as causal effects on ConvNeXt. Validation is not uniformly easier in macro F1. The earlier strategy overstated the value of architecture search by comparing unlike settings.

## Error and optimization audit

[Baseline forensics](outputs/experiments/reassessment/baseline_forensics.json) and groups_0.csv through groups_2.csv use saved predictions and fold-specific features. Rows are true, columns predicted, in Non, Very Mild, Mild, Moderate order.

```
1566  631   86    3
 422 1048  127    3
 103  320  216    1
   6    6   12   20
```

- 1,513/1,720 errors (88.0%) are adjacent and 1,053 are Non versus Very Mild. Mild is most often called Very Mild, 320/640. Even perfect correction of all missed Moderate images adds just 24/4,570 = 0.53 pp. Overall accuracy cannot be fixed by minority resampling alone.
- Group 9 has 219/102/13/0 images and 193/334 correct. Its complement is 769/1,189 (64.68%). Its inclusion costs 1.51 pp in this descriptive comparison. Group 8 achieved 27/77, group 85 2/24 and group 255 54/54. Large groups are heterogeneous. Singletons score 73–77%, groups of size ≥8 score 51–57%. The group-equal mean of ~69.5% answers a different question from the image mean. All scores retain every row.
- Nearest class centroids in the same fold-specific representation score 92.8–93.7% on clean fit versus 59.3–66.0% outer. The features discriminate the fit data. Covariance participation ratios of 3.84–4.72 of 384 dimensions show a concentrated spectrum, without proving total collapse. Among 1,720 incorrect predictions 216 exceed 90% confidence. Outer error confidence averages 69–76%.
- At selected epochs sampled augmented accuracy is ~90%, which is not a clean fit score. Stop losses at epochs 15/20/25 were .826/.808/.792, .914/.901/.921 and .860/.896/.950. Later training helps fold 0 and worsens loss on the other two. Early stopping based on macro F1 is unstable with 2/2/5 Moderate stopping rows. EMA .999 has a half-life of ~693 updates, 8.7 internal epochs versus 4.8 full-data epochs. At 20 internal epochs initial weight mass is ~20%, versus ~5.7% over 20 full epochs. This is a plausible lag, not an identified causal effect.
- Corrected AdamW, LLRD .75, two-epoch warmup, cosine, .05 decay, .1 smoothing and stem coverage are close to production. Differences include equal versus square-root exposure, 80 versus 143 steps per epoch and late extensions. Production uses independent flips, ±15° rotations, ±8% shifts, .85–1.15 scaling, intensity variation and noise. Those shifts greatly exceed observed center variability. Stress tests on 128 historical validation rows changed 9–10 A predictions per perturbation. They do not prove augmentation harm. The old gentle run changed sampling too.

## Quality and leakage

The [audit](outputs/experiments/reassessment/integrity.json) checks the pinned manifest, hash and group separation, and every recorded edge. The original inspection reported 6,400 valid 176×208 grayscale JPEGs, zero corruption. The new audit decoded and verified only 4,570 training images, all unique even after decoding. Official test images were excluded. 6,400 unique manifest hashes, 1,720 inferred components, 12 with multiple labels. The original rule is ResNet cosine ≥.98 or pHash Hamming ≤4 and cosine ≥.975. Of 5,127 edges, all lie within groups, 37 cross labels and 35 such edges are in training. A similarity edge does not prove two copies of the same slice or a wrong label. Check [pairs](outputs/experiments/reassessment/conflicts.png), [group 9](outputs/experiments/reassessment/large_group.png) and [Moderate groups](outputs/experiments/reassessment/moderate.png).

The historical naïve versus grouped nearest-neighbor audit shifted from 98.75% to 63.71% with 74.17% versus 0% cross-threshold neighbors. This is a warning about the split mechanism. Connected components can chain unrelated lookalikes or split slices from one person. Patient, scanner and site IDs cannot be established from these files. An older optional all-originals CV included rows now designated test. No new experiment uses official test images, labels or scores for selection. Historical evaluations and manifest remain unchanged.

[Quality tails](outputs/experiments/reassessment/extremes.png), [quantiles](outputs/experiments/reassessment/quality_range.csv) and [class medians](outputs/experiments/reassessment/quality_by_class.csv) show the following.

- Median near-black area 48.3%, filled foreground area 46.4–51.6%, centroid SD 0.14 and 0.75 native pixels. All training images had one common quantization table across the dataset. No detected outer 8px foreground above 32 or detached bright objects above 45 beyond a four-pixel dilation. No obvious text or blank images in inspected examples. No systematic OCR or scanner metadata available.
- Foreground median range 78–199, 327 above 170, none below 70. Class medians 155/149/143/141.5. Laplacian variance 1st–99th percentile 313–1,018 and median absolute residual 2.90–5.31. JPEG block-boundary excess 0.29–1.56 intensity units over the same percentiles. These proxies also depend on anatomy. Coverage varies by slice level. A single plane cannot establish whole-brain coverage or diagnostic adequacy. Keep every image.
- A quality-statistics SVM achieved 54.55% and BA .369. Intensity or texture cues carry some label information. The audit does not identify a particular scanner. Testing the exterior alone addresses a much narrower question than explaining the internal decisions of the deployed networks.

## Preprocessing decision

Reviewed [all four classes](outputs/experiments/reassessment/preprocess.png) before fitting. Fixed training-only three-fold controls use the same 48×48 RBF C=10 classifier and a fit-only kernel bandwidth. All [scores, recalls and matrices](outputs/experiments/reassessment/probes.csv) remain available.

| Variant | Accuracy | F1 | BA |
|---|---:|---:|---:|
| Raw | 68.95% | .5783 | .5350 |
| Filled foreground | 68.91% | .5780 | .5348 |
| Outside dilated foreground | 44.51% | .2481 | .2568 |
| Border 8px | 50.02% | .1667 | .2500 |
| Outline | 49.43% | .2032 | .2547 |
| Aspect padding | 69.04% | .5786 | .5358 |
| Crop and pad | 67.64% | .5533 | .5141 |
| Median and robust range | 68.47% | .5755 | .5319 |
| Foreground percentile 1–99 rescale | 69.96% | .5894 | .5466 |
| CLAHE | 68.91% | .5784 | .5349 |
| Gaussian sigma .7 | 68.86% | .5840 | .5402 |
| Native HOG | 68.97% | .5387 | .4977 |

The filled external contour keeps internal dark structures. Crop preserves the mask and all pixels >32 with eight pixels of margin where possible, retaining median 77.6% of area. Moving a well registered field can reduce spatial correspondence. Avoid re-alignment given the prior controlled failures. No validated skull stripping method or 3D data accompanies these isolated JPEGs. This mask is a foreground heuristic. Do not claim anatomical segmentation. The exterior controls give little basis for treating border removal as the main solution.

## Imbalance

Training counts 2,286/1,600/640/44 span 611/442/168/13 distinct groups, with overlap of class memberships. Inverse concentration (sum n)² / sum n² is 78.8/107.3/67.4/5.66 equivalent equally sized groups. This is a concentration diagnostic, not a patient count. Square-root draws per image per epoch average .79–.80/.95–.96/1.49–1.53/5.32–5.82. Only 5/5/9 training Moderate groups reach the respective fit partitions. Fold 2 tests one group of 16. Validation Moderate is a single group of 12. Never treat perfect recall on it as a precise estimate. Retain natural fit coverage and test weighting or class boundaries individually. No heavy class-dependent augmentation is justified by these data. A protocol using only conservative, small intensity changes would be preferable to additional copies of rare geometries if retraining becomes justified.

## Architecture and provenance

The [ConvNeXt donor](https://huggingface.co/timm/convnextv2_femto.fcmae_ft_in1k) and [ResNet18](https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) document ImageNet training. [DINOv2-S](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m) uses LVD-142M. The pinned revision and file hash are in probe_dinov2.py. Exact web-image overlap is undocumented. [Lab-Rasool](https://huggingface.co/Lab-Rasool/RadImageNet) describes radiology weights but does not resolve patient overlap. Keep affected probes exploratory. Neither a hub label nor strict loading proves disjoint pretraining. Avoid Alzheimer-specific weights. [EfficientNetV2](https://proceedings.mlr.press/v139/tan21a.html) offers an efficiency rationale but lacks a matched performance advantage here. Additional large encoders are lower priority than testing whether location is lost. The [slice leakage study](https://pubmed.ncbi.nlm.nih.gov/34799630/) supports group isolation. [Decoupled recognition](https://arxiv.org/abs/1910.09217) and [effective sample weighting](https://openaccess.thecvf.com/content_CVPR_2019/html/Cui_Class-Balanced_Loss_Based_on_Effective_Number_of_Samples_CVPR_2019_paper.html) motivate controlled comparisons. None establishes a target accuracy on this cohort.

## Ranked plan at the beginning of the corrective experiments

| Rank | Hypothesis and measurable comparison | Expected impact | CPU cost / failure risk | Reproducibility and minority criterion |
|---|---|---|---|---|
| 1 | A location-preserving clipped kernel with a less majority-biased readout can retain the ~7 pp accuracy advantage over ConvNeXt. Compare fixed ridge readout and independent group, effective-number and decision-cost controls. | High for accuracy, uncertain for Moderate | Low / medium | Fixed folds, fit-only scales and weights, no duplicate draws. Check Mild and Moderate separately. |
| 2 | Combine local native gradients and global intensities with a small regularized trainable classifier. Preserve the original coordinate system. | Moderate if errors differ | Low / medium | Matched single and dual input training, 20–30 epochs with inner selection, checkpoint every epoch. Require replicated macro-F1 and BA. |
| 3 | Build an experimental B only from demonstrably complementary inputs. Compare feature fusion with probability fusion, calibration and a stack fit entirely from grouped out-of-fold base predictions. | Uncertain, bounded by shared mistakes | Medium / high | No cross-fold reuse of full-train CNN weights. Estimate optimism with paired group uncertainty. Recheck Moderate. |

Use the existing fit/stop/outer IDs, primary mean per-fold results and pooled descriptive matrices. Avoid choosing hyperparameters on outer rows. Require improvements in multiple folds without reducing mean macro F1, BA or Moderate recall before suggesting a replacement. These are development analyses even after replication.

## Expectations

90% requires 4,113 correct across the 4,570 development images, 1,263 more than the baseline, or about 73% of its errors removed net. The 80.26% selected validation score would itself need another 90 correct of 917. No evidence supports a guarantee or a hard ceiling. Confirming generalization to patients would require reliable subject identifiers and a new independent evaluation cohort. No model replacement is implied by these experiments.

## Executed results and decision record

All tables below report unweighted means over outer folds unless explicitly identified as pooled. Pooled matrices count each training row once for the named allocation and seed. Averaging per-fold recall and pooling correct counts can differ sharply with only 44 Moderate images.

### 1. Location and classifier boundaries

The first comparison used ridge regression on a radial basis kernel (KRR) with penalty .1 and fit-only pairwise bandwidth. The input was the full field after masking, 1st–99th percentile rescaling within each image and area reduction to 48×48. Class costs were tested independently. Effective weighting used (1−β)/(1−βⁿ) with β=.999, renormalized to mean one. Group tempering divided by the square root of within-class group size and restored each class's total mass. The alternative decision offsets were chosen on the stopping set only from Mild {0,.05,.10,.15} and Moderate {0,.05,.10,.15,.20}.

| Intervention | Accuracy | F1 | BA | Mild recall | Moderate recall |
|---|---:|---:|---:|---:|---:|
| Natural | 69.15% | .5954 | .5471 | .419 | .327 |
| Temper groups | 69.43% | .5975 | .5498 | .424 | .327 |
| Effective number | 69.13% | .6191 | .5750 | .445 | .423 |
| Inner decision offsets | 68.88% | .6022 | .5626 | .524 | .327 |

[Per-fold scores](outputs/experiments/reassessment/boundaries.json) show that the offsets largely moved errors toward the Mild class. Effective weights retained 18/44 Moderate compared with 14/44 under natural weighting. Corrected ConvNeXt recognized 20/44. Effective weights were carried into matched fusion controls, with a separate experiment on the stack's cost.

### 2. Neural readouts and spatial information

Histograms of oriented gradients (HOG) captured local texture at the original 176×208 resolution in 16px cells. Clipped and HOG KRR disagreed on 22–24% of images. A radial basis network used fit-only centers, a Cholesky-whitened and centered feature map, and a learned softmax readout. Both bases were scaled identically. Concatenation used 1/√2 scaling. Fixed bases make this a controlled head experiment, not end-to-end CNN retraining. SGD with momentum .9, cosine .08 to .004, decay .001 and gradient clipping 5 used 20–25 epochs, seed 42 and 77. Checkpoints could be chosen from any epoch by inner F1. Two selected epochs were as early as 2 and 3 despite the full training budget.

| Readout | Accuracy, seeds 42 / 77 | Macro F1 | BA |
|---|---|---|---|
| Clipped intensity | 63.70 / 64.99% | .5565 / .5617 | .5213 / .5241 |
| Native gradients | 64.40 / 62.93% | .5447 / .5393 | .5024 / .4997 |
| Concatenated | 66.70 / 66.59% | .5633 / .5789 | .5204 / .5365 |

[All 18 runs](outputs/experiments/reassessment/networks.csv) show a mean accuracy gain from combining views under SGD. Both dual seeds recognized just 1/16 Moderate on fold 2. Prefer the simpler closed-form control in this comparison.

### 3. Complementarity, fusion and calibration

Each of four inner group folds generated predictions from bases that excluded that entire fold. Each base estimated bandwidth and costs only from its fit rows. A multinomial logistic model with C=1 learned from those predictions, then bases refit on the full allowed fit subset. The cost-sensitive stack applied inverse square-root class weights at the meta stage. A separate unweighted stack isolates the effect. Scores of fixed uncalibrated models are raw decision scores. Ten equal-width bins were used for expected calibration error (ECE). Lower ECE alone did not protect rare classes.

| Matched fit, ~2,541 rows | Accuracy | F1 | BA | Recall Non / Very Mild / Mild / Moderate | ECE |
|---|---:|---:|---:|---|---:|
| Corrected ConvNeXt A | 62.36% | .5613 | .5347 | .685 / .655 / .337 / .461 | .1520 |
| Mean kernel feature fusion | 70.70% | .6196 | .5756 | .845 / .632 / .423 / .402 | — |
| Average calibrated probabilities | 69.55% | .4987 | .4792 | .847 / .597 / .437 / .033 | .0685 |
| Logistic stack | 69.80% | .5411 | .5130 | .831 / .617 / .464 / .140 | .0502 |
| Cost-sensitive stack | 69.64% | .6226 | .6073 | .787 / .629 / .558 / .455 | .0515 |
| Fixed half A plus half unweighted stack | 68.08% | .6031 | .5587 | .756 / .678 / .441 / .360 | .0580 |

The cost-sensitive version won on inner macro F1 in every fold for both meta partition seeds 137 and 271. Its mean Brier score was .4010 versus .5301 for A. Scores from class weighting need independent calibration before use as probabilities. No meta learner was fit on in-sample ConvNeXt outputs. The A average has fixed weights because existing A checkpoints cannot supply independent meta-training predictions within their own fit rows.

On the same 4,570 outer rows, A and the seed 137 stack disagreed on 31.44%. Both failed on 921 images. The stack alone was right 799 times and A alone 453 times. Even choosing the correct member whenever either was right would yield only 79.85% for that pair. The stack gained 194 Mild cases and lost 45 versus A. For Moderate the corresponding counts were three and two. The paired 5,000-draw group bootstrap for that seed's pooled accuracy difference was +4.86 to +10.35 pp, while the Moderate recall difference ranged from −7.84 to +20.0 pp. The original inferred groups may themselves be dependent. Treat these intervals as descriptive. [OOF results](outputs/experiments/reassessment/fusion.csv) · [Clustered uncertainty](outputs/experiments/reassessment/uncertainty.json)

| Fixed comparison within training | Accuracy | F1 | BA | Moderate recall |
|---|---:|---:|---:|---:|
| Stack, original three folds using all non-outer rows | 73.00% | .6740 | .6614 | .560 |
| Stack, alternate three folds | 72.67% | .6597 | .6602 | .539 |
| Stack, alternate five folds | 75.03% | .6869 | .6916 | .596 |
| Feature fusion, alternate five folds | 76.10% | .6877 | .6468 | .482 |

The [replication](outputs/experiments/reassessment/replication.csv) used seed 109 within training. Five folds give ~3,656 fit images. They reuse the same source images and cannot establish an independent improvement. The five-fold stack's pooled Moderate count was 22/44, with 2/16 in one fold and 7/7 in another. The feature model's pooled count was 18/44. Higher accuracy alone favors worse minority performance.

### 4. Direct reliance on borders and training dynamics

On the three existing inner stopping sets (1,518 prediction instances), zeroing the exterior beyond a four-pixel dilation changed zero decisions, mean total variation .00042–.00052. Removing the outer eight pixels also changed zero decisions. Exterior-only A macro F1 was .1673/.1673/.1292. Exterior shortcuts are unlikely to explain the main deficit for these A checkpoints. Interior acquisition effects remain possible. This check did not run ablations on live production models.

Last raw versus last EMA inner accuracy was .7564/.7208, .5941/.5703, .6496/.6437. Corresponding macro F1 was .7896/.7531, .5619/.5736, .6124/.6284. EMA can lag in small runs but switching it off is not a consistent improvement. Results in sensitivity_f0.json through sensitivity_f2.json reproduce the archived selected-checkpoint inner F1 before any ablation.

## The finding that changes the decision

The old graph has no recorded cross-partition edges. An independent screen based on Pearson correlation between flattened 48×48 raw images identified additional relationships. All 751 training pairs above or equal to .99 and all 955 above or equal to .98 crossing old group boundaries agreed in label. The screen used no labels to link images. See [examples](outputs/experiments/reassessment/correlated.png), [edge list](outputs/experiments/reassessment/cross_links.csv) and [audit](outputs/experiments/reassessment/link_audit.json).

| Nearest fit pixel correlation, quartiles | A | Matched stack, seed 137 |
|---|---:|---:|
| .899–.943 | 41.21% | 40.07% |
| .943–.954 | 56.13% | 59.11% |
| .954–.974 | 74.52% | 81.61% |
| .974–.996 | 77.60% | 98.95% |

At .99, the stack was right on **738/738** matched outer rows with a close fit neighbor and 64.14% on the rest. A scored 79.81% and 59.00%. Using the original ResNet similarity instead, Q1 to Q4 rose from 58.71% to 68.24% for A and 64.30% to 79.70% for the stack. This pattern also explains why a high score under the old grouping should be treated cautiously. Correlation can reflect shared anatomy, alignment, preprocessing or a shared acquisition. It cannot identify a patient.

[Historical validation decomposition](outputs/experiments/reassessment/champion_similarity.json) used saved predictions only. At .99, 294 train–validation pairs involve 261 validation rows. B + DINO was 93.10% on those rows versus 75.15% on the other 656, a 17.95 pp difference. A scored 89.27% versus 74.54%, B 89.66% versus 74.70%. The aggregate 80.26% is 5.11 pp above the lower-similarity subset. This difference is descriptive because subset class mix and case difficulty differ. The subset is not a corrected official score. No official test comparison was attempted.

### Linked-group sensitivity

For this additional analysis only, union each whole original training group with every other training group connected by a threshold pair. Never split an old group. No original image was dropped. Neither the official manifest nor the earlier partition files were edited. The nested four-way meta procedure and the three-way outer procedure both use the merged components. No selected link crosses either boundary. Each of the 4,570 training images contributes exactly once per threshold to outer metrics. Fit counts 3,050/3,050/3,040 closely match the primary expanded comparison.

| Grouping, unchanged stack recipe | Components | Largest | Accuracy | F1 | BA | Pooled Moderate |
|---|---:|---:|---:|---:|---:|---:|
| Original | 1,221 | 334 | 73.00% | .6740 | .6614 | 24/44 |
| Additional r ≥ .99 | 473 | 890 | 53.79% | .3602 | .3661 | 1/44 |
| Additional r ≥ .98 | 400 | 904 | 51.59% | .3420 | .3415 | 1/44 |

Both screens leave six Moderate components of sizes 22, 10, 6, 3, 2 and 1. At .98, the largest overall component has 604 Non, 243 Very Mild and 57 Mild images. Transitive chaining can merge distinct people, making these stress tests very demanding. Neither threshold is a verified identity boundary. Differences of 19.21 and 21.41 pp are sensitivity to regrouping, with changed train composition and no clean causal estimate of leakage. The repeated allocation results cannot override this finding.

Pooled matrices for the fixed stack using all allowed non-outer rows, same class order as above.

```
Original groups       Linked at .99         Linked at .98
1850 350  86  0       1581 539 150 16       1558 437 291  0
 366 1075 153 6        668 668 243 21        742 632 223  3
  83 166 387  4        105 304 208 23        121 345 166  8
   0  12   8 24          3  17  23  1          5  11  27  1
```

The empirical pooled .98 recalls are .682/.395/.259/.023. Its 5,000 component resampling intervals are 45.38–56.52% for accuracy and 0–20% for Moderate recall. At .99 they are 48.75–57.98% and 0–22.22%. The intervals condition on saved predictions, omit undefined bootstrap recalls and ignore training and selection uncertainty. Six minority components are inadequate for precise estimation. [All stress scores](outputs/experiments/reassessment/stress.csv) · [Pooled .98](outputs/experiments/reassessment/stress_0.98.json) · [Pooled .99](outputs/experiments/reassessment/stress_0.99.json)

### Corrective follow-up under both stricter partitions

The direct mean kernel reached the highest stress accuracy but missed 42/44 Moderate in each setting. To test whether fine detail caused excessive matching, the follow-up used 48 reflection-symmetric regional intensity, gradient and occupancy summaries. These are image statistics without clinical segmentation. A regularized logistic model and a small 32-unit MLP with dropout .3 were compared on identical training groups. The MLP used a fixed 25 epochs, two seeds, AdamW and cosine decay. Scaling fit training rows exclusively. Frozen DINOv2 with the same logistic rule was a separate exploratory control. No test images entered these steps.

| Three-fold method | Accuracy / F1 / BA at .99 | Accuracy / F1 / BA at .98 |
|---|---|---|
| Clipped KRR | .5515 / .3801 / .3654 | .5261 / .3611 / .3468 |
| Mean kernel | .5640 / .3790 / .3649 | .5478 / .3584 / .3484 |
| Regional logistic | .5218 / .3525 / .3602 | .5089 / .3374 / .3496 |
| Regional MLP 42 | .5084 / .3440 / .3530 | .4966 / .3309 / .3405 |
| Regional MLP 77 | .5058 / .3509 / .3630 | .4944 / .3343 / .3436 |
| Frozen DINO logistic | .5293 / .3588 / .3633 | .5196 / .3464 / .3509 |

[Structural controls](outputs/experiments/reassessment/structural.csv) gave 0–1 correct Moderate across each method. [Class and group cost sensitivity](outputs/experiments/reassessment/group_cost.csv) fixed total class mass proportional to count raised to 1−α and distributed that mass within class with per-image cost proportional to group size raised to −β. At .98, α=.5 and β=1 yielded .5395/.3544/.3584 but zero correct Moderate and 31 false Moderate. Uniform class and group mass yielded .4975/.3415/.3603, 2 true and 326 false Moderate calls, precision .61%. At .99 the latter produced 3 true and 399 false. No evidence justifies increasing exposure further. A weight dtype error occurred before the first cost fit and was corrected to float64 before running the grid.

## Final priorities

1. **Resolve identity and label provenance first.** Recover subject, visit and slice identifiers from the original source if available to the dataset owner. Keep existing reported metrics versioned. Record the additional correlation risk beside any future development result. The conservative grouping is a stress protocol until verified identifiers exist.
2. **Use the linked partitions for any further training.** Treat all existing folds as development. Require performance on low-similarity rows, count group support and false positives and check calibration. Do not reuse legacy CNNs on the new folds. Their training groups can overlap new outer rows. No corrected hybrid or new attention backbone is justified by this phase.
3. **Seek independent minority coverage before increasing capacity.** One linked group accounts for half of Moderate. Additional augmentation cannot create independent examples. The .98 stack needs 1,756 additional correct predictions to reach 4,113/4,570. No result here supports 90% with strong minority recognition under conservative grouping. No assertion of an intrinsic biological ceiling follows from these data.

## Reproduction and provenance record

All research paths are local. Use the project research environment from the repository root. Versions are in [verified.json](outputs/experiments/reassessment/verified.json). OpenCV was installed only under tmp/quality_cv using the command below. Existing research caches, training-only fold checkpoints, original images and already recorded predictions are prerequisites. A public clone by itself lacks those private or ignored artifacts.

```powershell
python -m pip install --target tmp/quality_cv --no-deps opencv-python-headless==4.12.0.88
python reassess.py
python reassess_gap.py
python reassess_probes.py
python reassess_boundaries.py
python reassess_network.py
python reassess_fusion.py
python reassess_replicate.py
python reassess_sensitivity.py
python reassess_uncertainty.py
python reassess_leakage.py
python reassess_structure.py
python reassess_group_cost.py
python reassess_verify.py
```

This is the historical execution order. For an existing run, use reassess_verify.py to check saved results. The scripts share the Windows research lock. Some diagnostic scripts recompute tables when called. Use a separate research output directory for a different protocol. The controlling manifest SHA-256 is e0886c7307cb648aac31e8441a9235689aac65ff71c8dfec16496e080fd98733. Resumable neural states and raw results stay in outputs/experiments/reassessment. Closed-form fits store predictions and fold identities for deterministic refitting. The analysis verified 18 RBF and 12 regional network resume states and checked 256 metric rows against their confusion matrices. The suspended attention checkpoint has 142 optimizer entries, all model tensors, EMA, scheduler step 880, history, CPU and sampler random state. Epoch 12 was interrupted after the complete epoch 11 state had been secured.

Locally verified donor SHA-256 digests follow. Cache fingerprints identify files, without proving every historical training process used those exact bytes. The DINO probe uses cached blocks with the pinned namespace and row order.

| Checkpoint | SHA-256 |
|---|---|
| ConvNeXt V2 Femto ImageNet | e7fef3ebbcc2a425af9df289204421c59e34fe83c05d938bdc03cd652434f8d9 |
| ResNet18 ImageNet | f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec |
| DINOv2 small | 04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081 |
| RadImageNet ResNet50 | 08629f7e7bd3e29b8ee9522ca3f65ce4d010a7ddf74f0ea3c7e3f3d0bbab0734 |
| RadImageNet DenseNet121 | 5011b427acf483b3c05d9d4ac6ea4ff0baf5714c23937c0fcdc7c446226d0a14 |

## Separate production action

The prior local demo refresh never reached main. The preceding remote Mild 2 hash mapped to the original test partition. Its membership was checked from metadata only. The new [training demo record](outputs/demo_selection/mild_2_replacement.json) documents mildDem490.jpg from training group 31. Local production inference with 160px v2, six-view probability averaging and both byte-identical remote exports returned MildDemented with confidences .916539 and .920956. Commit 2ade185e744a277a685001cfad42141bc85618a7 contains only demo_images/mild_2.jpg. The remote byte hash matches. A [fresh live session](outputs/demo_selection/live_mild2.png) showed Mild for both at 91.7% and 92.1%. The site did not expose a running Git SHA. Session results are keyed by demo name, so a previously open session can retain results until the selection changes. The app also reported unavailable Grad-CAM overlays for both models. The inference code imports matplotlib for that step, and app/requirements.txt does not explicitly list it. The cause is unconfirmed without deployment logs. No UI, dependencies or model changes were pushed. This curated example is excluded from performance claims.


## Experimental grouping linear probes

A fixed 3-fold training-only linear probe (seed 1729) found clip+HOG fusion means: sampled complete-linkage .826 accuracy/.826 macro-F1/.803 BA, mutual-nearest .704/.634/.599, combined .718/.688/.650. Mean Moderate recall was .798, .375 and .548 respectively. Complete-linkage used 1,200 anchors with singleton remainder, so its apparent gains are not credible evidence of patient isolation and must not be promoted. Full per-class recalls and confusion matrices are in the incremental CSV. The DINOv2 extraction is running from pinned `vit_small_patch14_dinov2.lvd142m` revision 4610ca143709d58a633b6397a74412c2c3842454, SHA recorded in `probe_dinov2.py`, with a separate train-only cache.


## Pinned DINOv2 and final sprint

Train-only frozen DINOv2-S/14 features were extracted using revision 4610ca143709d58a633b6397a74412c2c3842454. Three-fold grouped probes showed DINO+robust intensity+HOG means of .715/.730/.709 on sampled complete linkage, .641/.578/.546 on mutual nearest, and .646/.615/.583 on combined similarity (accuracy/macro-F1/BA). These do not justify DINO replacing ConvNeXt and the first grouping is optimistically sampled. A 224px ConvNeXt V2 Femto retraining run has been launched with sampler balancing, LLRD .75 and EMA .999; its checkpoint is experimental and does not replace production.

## Final release v3, December 14, 2026

Supersedes earlier tentative release decisions. The alternative experimental group IDs intersected historical groups and could fragment them. The sampled method assigned all non-anchors the same placeholder within each historical group. It did not create one independent group per non-anchor. None of those experimental groups were used in final training.

A completed 25 epochs, best 24. B completed stages of 3 and 6 epochs, best 3 and 4. The hybrid used the trained A checkpoint, with a square-root correction for group size inside classes. The 224px A kept inverse class frequency sampling. Selection retained both EMA checkpoints with six-view TTA. Exported validation macro-F1 matched the FP32 sources to five decimal places. The original A launch hit FileNotFoundError for test_images_224.npy after saving epoch 25. The test cache was created only after development selection. See FINAL_PROJECT_HANDOFF.md for the reproducible validation-only commands.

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
