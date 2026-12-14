# Research progress

## Current decision, 2026-12-14

Read [STRATEGIC_REASSESSMENT.md](STRATEGIC_REASSESSMENT.md) first. The original grouping leaves highly correlated slices across groups. Expanded three-fold stacking scored 73.00% under the original grouping, 53.79% at an additional pixel-correlation threshold of .99 and 51.59% at .98. Both sensitivity runs recognized 1/44 Moderate. Preserve production A/B. Treat prior validation and development comparisons as historical and avoid claiming patient-level isolation. No active job. The spatial experiment is intentionally suspended at epoch 11.

## Historical phase: medical pretrained backbones

- Scope: OriginalDataset only; frozen group-isolated split; use internal grouped folds inside train for model selection. Official test stays locked. Production v2 exports and UI stay unchanged.
- Champion to beat: Model B + DINOv2 balanced logistic head, validation accuracy 80.26%, macro-F1 0.8115. This is an experimental result, not a production model.
- Completed spatial study: background mask, intensity scaling, outline alignment, raw/aligned ResNet feature pooling. Best validation result 79.93% from raw mean features. No spatial method adopted. See outputs/experiments/spatial/.
- Medical checkpoint selected for first pilot: Lab-Rasool/RadImageNet, pinned revision 14460ee4c1276f6925611a63aa9a54a05d39eae0. ResNet50 SHA-256 08629f7e7bd3e29b8ee9522ca3f65ce4d010a7ddf74f0ea3c7e3f3d0bbab0734. DenseNet121 SHA-256 5011b427acf483b3c05d9d4ac6ea4ff0baf5714c23937c0fcdc7c446226d0a14. Model card reports RadImageNet pretraining. Exact RadImageNet patient/image overlap is undocumented, so results are exploratory and cannot establish leakage-free external pretraining provenance.
- Checkpoint downloads completed and SHA-256 verified. RadImageNet ResNet50 and DenseNet121 both load as plain state dictionaries, but the key layout is a custom sequential backbone and does not directly match torchvision ResNet/DenseNet. Adaptation is required before valid feature extraction.
- A preliminary strict torchvision load check confirmed widespread missing/unexpected keys. No RadImageNet model has been trained or scored yet. Do not report results until an architecture with full key and tensor-shape parity is established.
- Official source ResNet50 mapping: strip the documented backbone. prefix into Sequential(*list(resnet50.children())[:9]); strict loading covers 318/318 state tensors and shapes. Authors' PyTorch example uses ToTensor only. Inputs here are grayscale replicated to RGB, resized square to 224, and scaled [0,1], without ImageNet normalization.
- DINOv2-S/14 final two blocks plus norm/head, one internal grouped training fold (3047/1523): accuracy 55.88%, macro-F1 0.3299. Confusion [[500,261,0,1],[185,344,2,2],[13,182,6,13],[0,13,0,1]]. One epoch weighted cross-entropy. Class recalls show near-collapse on classes 2 and 3. Not comparable to official validation; no test used.
- RadImageNet ResNet50 frozen features, same fold: balanced logistic accuracy 56.14%, macro-F1 0.4871, recalls [0.665,0.493,0.379,0.286]; RBF SVM 57.78%, macro-F1 0.4637, recalls [0.669,0.555,0.336,0.143]; regularized MLP 58.77%, macro-F1 0.4036, Moderate recall 0.
- ImageNet ResNet50 matched fold: balanced logistic 56.40%, macro-F1 0.4324; RBF SVM 58.17%, macro-F1 0.4211; regularized MLP 60.93%, macro-F1 0.4328. Medical pretraining improved macro-F1 for linear and SVM heads, not accuracy; MLP failed to identify Moderate.
- RadImageNet pretraining overlap remains undocumented. Keep these results separate from strict official comparisons.
- DenseNet121 maps with the documented backbone.0. prefix to torchvision densenet121().features, strict 725/725 coverage. Same internal grouped fold, RadImageNet frozen: balanced logistic 61.85%, macro-F1 0.6121, recalls [0.713,0.520,0.523,0.714]; RBF SVM 61.26%, macro-F1 0.6074, recalls [0.688,0.563,0.467,0.643]; MLP 65.00%, macro-F1 0.4818, Moderate recall 0.071.
- Matched ImageNet DenseNet121: logistic 60.87%, macro-F1 0.5090; SVM 61.85%, macro-F1 0.5492; MLP 64.94%, macro-F1 0.4746. RadImageNet improved macro-F1 for all heads slightly and substantially improved Moderate recall for logistic/SVM. Accuracy is similar. Provenance caveat remains.
- These one-fold results suggest DenseNet121 is the strongest medical transfer candidate. Next run a trainable linear head on the cached fold features, followed by last-block fine-tuning using only fold training images. Do not reuse full-training exported checkpoints.

- Next: train fold-only DenseNet head and final-stage fine-tuning. Run fold-only Model A/B eligible-weight baselines before comparing DINOv2 adaptation.

## Registry

| ID | Model/approach | Data | Selection | Status/result | Decision |
|---|---|---|---|---|---|
| SPATIAL-01 | Pixel SVM, raw/masked/normalized/aligned | train / val plus transformed val sample | frozen split | best 76.23% accuracy | reject |
| SPATIAL-02 | Model B mean/regional features, alignment and averaging | train / val plus transformed val sample | frozen split | best 79.93% raw mean; alignment lower | reject alignment |
| MED-01 | RadImageNet ResNet50 frozen feature probe | train groups, grouped CV folds | internal grouped CV | Frozen grouped fold complete; best accuracy 58.77%, macro-F1 0.4871 with balanced logistic | no promotion |
| MED-02 | RadImageNet DenseNet121 frozen feature probe | train groups, grouped CV folds | internal grouped CV | Corrected registry transcription from d121_frozen_fold0.jsonl. Balanced logistic 61.85%, macro-F1 .6121. MLP 65.00%, Moderate recall .071 | no promotion |


## DenseNet task-training diagnosis
- Fold-only RadImageNet DenseNet head run completed 3 epochs, then was stopped before unfreezing because classes 2 and 3 remained unrecognized. Epoch 1: train CE 1.351, accuracy 50.03%, macro-F1 .1667, confusion predicts all class 0. Epoch 2: CE 1.323, accuracy 55.35%, macro-F1 .2878, classes 2/3 recall 0. Epoch 3: CE 1.312, accuracy 51.35%, macro-F1 .2462, classes 2/3 recall 0. This was random head init plus weighted CE, not a failure of frozen features.
- Frozen logistic regression is now folded into a PyTorch Linear head over the same cached fold features. StandardScaler parameters are absorbed into weights and bias. Numerical decision-function max absolute difference 0.00156 due to float32 conversion. Fold predictions: accuracy 61.79%, macro-F1 .6056, confusion [[543,151,65,3],[188,276,68,1],[30,71,112,1],[1,0,3,10]]. This exactly reproduces the balanced logistic baseline up to float precision and preserves Moderate recall 10/14.
- Next training should initialize from this head and keep the backbone frozen first. Proceed to final-block updates only after this initialized head remains stable.
- Mandatory fold-only Model A and Model B training baselines remain outstanding. No full-training v2 checkpoint was reused.

## Fold baseline and augmentation audit (same internal grouped fold)
- Corrected Model A, three epochs, sampler and one augmentation pass: best 56.86% accuracy, macro-F1 0.5127, balanced accuracy 0.5699; class recall [0.811,0.240,0.514,0.714]. Checkpoint and confusion matrices saved under outputs/experiments/fold_baselines/.
- Corrected Model B, three epochs: best accuracy 48.33%, macro-F1 0.3763, balanced accuracy 0.4875, recall [0.522,0.495,0.290,0.643]. Same fold, no full-training model checkpoints reused.
- Invalid first Model A attempt discarded after finding augmentation returns normalized float tensors and runner normalized a second time.
- Frozen training fold contains counts [2286,1600,640,44] and class group counts [611,442,168,13]. 1221 groups total, 693 multi-slice groups, max size 334, 10 cross-label groups. Patient identities are inferred by image similarity, not verified.
- Existing training augmentation defaults: rotation ±15°, translation ±0.08, scale 0.85–1.15, brightness/contrast ±0.20, noise std up to .03, horizontal flip p=.5, random erasing p=0. Existing sampler uses inverse class frequency, giving near-equal expected class draws per epoch. This oversamples the 13 Moderate groups heavily.
- Next ablation: group-aware sample weighting with 2x Mild and 3x Moderate multipliers, conservative online geometry/intensity transforms, no flips. Generate only after frozen split. Keep validation images unaugmented.

## Extended convergence and DenseNet transfer (2026-12-13)
- Extended the original Model A and Model B fold-only baselines from their best 3-epoch weights on the same fold 0. Those pilot checkpoints had no optimizer/scheduler states, so continuation restored model weights and started a fresh optimizer; all new epochs save model, optimizer, scheduler, best score and patience state for resumption. No full-partition checkpoints or official test data used.
- Model A completed epoch 20. Best macro-F1 was 0.6093 at epoch 17: accuracy 59.88%, balanced accuracy 0.6170, recalls [0.728, 0.445, 0.509, 0.786]. Epoch 20: accuracy 59.23%, macro-F1 0.6010, balanced accuracy 0.6222, recalls [0.669, 0.501, 0.533, 0.786].
- Model B continued through epoch 18 and stopped after five epochs without a new macro-F1 best. Best was epoch 13: accuracy 49.90%, macro-F1 0.4409, balanced accuracy 0.5329, recalls [0.535, 0.525, 0.285, 0.786]. Final epoch 18 was 50.10% accuracy, 0.4315 macro-F1, balanced accuracy 0.5518, recalls [0.497, 0.505, 0.491, 0.714].
- Verified the RadImageNet DenseNet121 transferred head on 24 real MRI tensors after reproducing the exact grayscale-to-RGB, 224-square, checkpoint ToTensor [0,1] preprocessing. Actual feature tensors matched the existing cache exactly. Float64 folded scaler/logistic logits matched within 9.61e-13 with zero argmax mismatches; float32 max logit difference was 0.000760 with zero prediction mismatches. The prior discrepancy is float32 roundoff. DenseNet feature semantics are mean of torchvision `features` output before the classifier ReLU, matching the cached embeddings used to fit the logistic head.
- Frozen balanced logistic on the complete fold: accuracy 0.6179, macro-F1 0.6056, balanced accuracy 0.6170, recalls [0.713, 0.518, 0.523, 0.714].
- RadImageNet DenseNet121 final-dense-block fine tuning, initialized from that transferred head, used backbone/classifier LRs 1e-5/1e-4, frozen BatchNorm running statistics, AdamW, cosine decay after 2-epoch warmup, gradient clipping, conservative online affine/intensity augmentation restricted to fold training images, natural exposure and 0.75 same-fold logistic-teacher KL plus 0.25 categorical CE. It completed 13 epochs, stopped after five epochs without improvement (minimum 10). Best adapted macro-F1 was 0.5526 at epoch 8, accuracy 59.95%, balanced accuracy 0.5253, recalls [0.693, 0.531, 0.449, 0.429]. This failed to beat the frozen logistic classifier; do not progress to more unfrozen blocks from this run.
- Cached fold-0 head-only class-loss ablations start from the transferred logistic weights (no image/test leakage). Best so far: weighted CE at accuracy 0.6179, macro-F1 0.6112, balanced accuracy 0.6162, recalls [0.714, 0.518, 0.519, 0.714]; 2x Mild/3x Moderate sampling reached accuracy 0.6172, macro-F1 0.6011, balanced accuracy 0.6198, recalls [0.709, 0.514, 0.542, 0.714]. One fold is insufficient for adoption; validate classifier options with group CV before starting another expensive backbone run.
- Group/fold identities remain inferred by image similarity, not verified patient IDs. RadImageNet's exact pretraining overlap is undocumented; all affected results remain exploratory and separate from strict official comparisons. Official validation/test was not read in this phase, exports and UI are unchanged.

- Model B fold baseline completed after three epochs; best accuracy 48.33%, macro-F1 0.3763; class recall [0.522,0.495,0.290,0.643]. Same grouped fold as Model A.
- Model A balance ablation: group-aware weights with 2x Mild and 3x Moderate plus conservative online augmentation (rotation ±7°, translation ±.04, scale .92–1.08, intensity ±.10, noise≤.01, no flips). Expected draw shares [14.3%,14.3%,28.6%,42.9%], training-only. After 3 epochs best accuracy 52.07%, macro-F1 .4780, balanced accuracy .5467; recall [0.672,0.178,0.836,0.500]. This improves Model A fold macro-F1 over its 3-epoch baseline .5127? No: baseline macro-F1 .5127 is higher. Therefore reject this oversampling configuration pending calibration.
- Current diagnosis: 3x Moderate exposure yields excessive shifts toward Mild and suppresses VeryMild; group-level weighting only seven Moderate groups in this fold. Next ablation should keep current sampler and use lower class weighting / Balanced Softmax, then compare augmentation alone to isolate the cause.

## Corrected v2 research track (2026-12-13)

Historical corrections supersede earlier decisions above. Original fold A excluded the stem while clipping its gradients. B froze generic branch A throughout and skipped stage two. Their pilot optimizer states were missing. Preserve these curves as historical diagnostics only. The combined aggressive sampler, gentler augmentation and smoothing change stopped at epoch 19. Selected epoch 14 had 63.23% accuracy, .6210 macro F1, .6137 balanced accuracy, and 9/14 Moderate. It assigned 42.86% of draws to Moderate. The same misleading 2x/3x name in the old DenseNet head scripts used inverse counts too. Standalone medical adaptation suspended. DenseNet grouped logistic mean accuracy .6177, macro F1 .5525 and Moderate recall by fold .714/.786/.125. Pretraining overlap remains undocumented.

Read-only manifest audit SHA256 e0886c7307cb648aac31e8441a9235689aac65ff71c8dfec16496e080fd98733. All 6400 hashes unique. All 5127 recorded near-duplicate edges are within one group and partition. There are 12 mixed-label groups. Group 9 in outer fold 0 contains 219 Non, 102 Very Mild and 13 Mild with 21 mixed-label edges among 388. Group 200 contains the 12 official validation Moderate images and 12 edges. Group 428 contains 16 training Moderate images and 19 edges, all held out in outer fold 2. Grouping is inferred, not verified patient identity. No reassignment or exclusions.

Phase 0 passed five regression tests. Fresh ImageNet Femto, base LR .00015, head .0004, LLRD .75, EMA .999, two warmup epochs with per-step cosine, label smoothing .1, default augmentation. The independent stopping subset is chosen by group support and counts only from six inner splits (seed 73). Fold 0 fit/stop/outer counts 2542/505/1523 with 5/2/6 Moderate groups. Only two Moderate stop images, so checkpoint selection is noisy. New results are not directly comparable to pilots trained on 3047 images or official validation. No official validation or test images are used. The 20 epoch budget permits 5 extra epochs at the schedule floor when epoch 19 or 20 is best. The hybrid uses 3 frozen and 17 joint epochs instead of historical 3+6 to honor the new budget.

Fresh A equal sampling launched first as the historical control. All comparisons use the same online training augmentation unless explicitly varied. Each result uses one outer pass after inner selection. Raw and EMA weights, optimizer, scheduler, torch CPU and sampler RNG states are stored separately from legacy runs under outputs/experiments/corrected_v2.

- A0 epoch 1 drew [632,667,626,617] images by class. Resume file verified readable with all 140 optimizer entries, 140 EMA tensors, both RNG states and scheduler step 80. Inner macro F1 rose from .5403 (epoch 12) to .6280 (13) as Moderate correct went from 1/2 to 2/2. Mild recall fell from .2676 to .2535. Avoid interpreting this as a broad improvement.
- Planned development selection compares two leading alternative samplers with equal sampling and then two leading independent modifications against the selected reference. Require positive average macro F1 change, nondecreasing average accuracy, balanced accuracy and Moderate recall, gains on at least two distinct folds, and nonnegative F1 change on the additional seed. These are selection results, not unbiased final estimates. Group 9 counts, confusion matrices and raw predictions saved separately. Complementarity results using RadImageNet remain exploratory.

- A f0_s42_equal_base_160 selected epoch 25, outer accuracy 0.6159, macro F1 0.6151, balanced 0.6192, recall [0.659, 0.64, 0.393, 0.786], adjacent errors 521.

- A0 extension improved inner macro F1 from .6922 at epoch 20 to .7262 at 25. Outer 938/1523. Group 9 182/334 (145/219 Non, 37/102 Very Mild, 0/13 Mild), remaining groups 756/1189. All retained in primary score. Equal-weight mean over groups .6959. Of 585 errors, 521 were adjacent and 392 were Non vs Very Mild. Final sampled training accuracy .8993 is measured on augmented rebalanced batches with live weights and cannot directly measure the generalization gap to clean EMA predictions. Square-root sampling started.

- A f0_s42_sqrt_base_160 selected epoch 25, outer accuracy 0.6316, macro F1 0.6267, balanced 0.6141, recall [0.72, 0.578, 0.444, 0.714], adjacent errors 485.

- Square-root vs equal on the same 1523 outer rows gained 122 and lost 98 (463 errors shared). Adjacent mistakes fell by 36. Correct counts changed by [+47,-33,+11,-1]. Mean group accuracy moved from .6959 to .6987. The benefit is small when giving groups equal weight. Retain for consideration without promotion. Raw per-group exposure is in curve.json, per-image logits and row IDs in predictions.npz.


## Balanced Softmax audit and demo refresh (2026-12-14)
- Read original Balanced Softmax and logit-adjustment papers: Ren et al. (NeurIPS 2020, arXiv:2007.10740) and Menon et al. (ICLR 2021, arXiv:2007.07314). Balanced Softmax uses natural sampling and CE(logits + log(n_c)); under this objective raw logits correspond to a uniform-prior decision rule, while adding the fit-set log prior targets the natural class prior. This is not a duplicate correction when explicitly selecting the natural-prior target.
- Audit: fit counts/class order [Non, VeryMild, Mild, Moderate] = [1270,889,355,28]; natural no-replacement sampling, one draw per fit image per epoch; no class weights; label smoothing 0.1. Objective and ordering are internally consistent. Historic raw-logit checkpoint selection is valid for the uniform-prior rule, not invalid as previously suspected. The saved run reached epoch 20. EMA was materially behind raw weights on the stopping fold, so both were compared.
- Evaluated saved best EMA and latest raw/EMA checkpoints on inner stop only, with prior strengths alpha={0,.25,.5,.75,1}. Best EMA reached accuracy .646 (alpha .5), macro-F1 .575 (alpha .75), balanced accuracy .623 (alpha .25); best EMA natural prior alpha 1 had accuracy .638, macro-F1 .415, Moderate recall 0. Latest raw natural prior alpha 1 reached accuracy .685, macro-F1 .596, balanced accuracy .583, recalls [.882,.500,.451,.500]. This checkpoint/rule was selected using inner stop only; no test data used.
- One outer-fold evaluation of selected latest-raw/alpha-1: accuracy .6422, macro-F1 .5646, balanced accuracy .5355, recall [.823,.484,.407,.429], 429 adjacent errors. Same outer rows: equal sampler .6159/.6151/.6192 with Moderate recall .786; sqrt sampler .6316/.6267/.6141 with Moderate recall .714. Balanced Softmax gained 1.05 percentage points accuracy over sqrt but lost 0.0621 macro-F1, 0.0786 balanced accuracy, and 0.2857 Moderate recall. Do not promote. Full raw/alpha confusion and class-prediction distributions are saved in `outputs/experiments/corrected_v2/balanced_softmax_dev_diagnostic.json`; selected outer metrics are `.../f0_s42_balanced_softmax_base_160/A/outer_selected_adjusted.json`. The interrupted run artifacts remain preserved and were not retrained.
- Refreshed all eight app demo images using only distinct-group OriginalDataset training examples. Both production v2 models predicted each ground-truth label correctly with TTA. Paths, manifest membership, SHA-256, predictions and confidences are in `outputs/demo_selection/demo_selection.csv`. These are curated app demonstrations, not independent evaluation evidence; no official test image was used for selection. Existing demo filenames and UI remain unchanged.

- Decoupled classifier pilot on fold 0 used the fold-specific square-root ConvNeXt checkpoint; extracted representations for fit/stop/outer only and fit StandardScaler plus logistic regression only on fit. Inner stop selected balanced class weights, C=100 (accuracy .7307, macro-F1 .7784, BA .7627, recalls [.839,.635,.577,1.0]); one outer evaluation: accuracy .6520, macro-F1 .6361, BA .6080, recalls [.770,.561,.458,.643]. Compared with same-fold sqrt end-to-end .6316/.6267/.6141 and equal .6159/.6151/.6192, this is a small accuracy/F1 improvement but not a reliable result from one fold; Moderate recall is lower than sqrt. Artifacts: `outputs/experiments/corrected_v2/decoupled_classifier_f0.json` and cached fold embeddings `decoupled_features_f0.npz`. Further fold validation requires independently trained fold-specific ConvNeXt representations; do not reuse this checkpoint across folds.

- Started fold-1 seed-42 square-root Model A run (`outputs/experiments/corrected_v2/f1_s42_sqrt_base_160/A`) after fold-0 decoupled-head pilot showed a modest possible gain. It is the only active training job; resume checkpoint is written each epoch. Once complete, extract fold-specific features and repeat inner-only classifier selection before the outer-fold comparison.

- A f1_s42_sqrt_base_160 selected epoch 24, outer accuracy 0.6408, macro F1 0.5542, balanced 0.5122, recall [0.68, 0.74, 0.272, 0.357], adjacent errors 497.

- Fold 1 square-root Model A completed 25 epochs, selecting epoch 24 by inner-stop macro-F1 .5746. Outer fold: accuracy .6408, macro-F1 .5542, balanced accuracy .5122, recalls [.680,.740,.272,.357], adjacent errors 497. Moderate support is only 14 across six outer groups.
- Fold 1 decoupled logistic head (fold-specific checkpoint; fit-only scaler/classifier; inner-stop selection) chose balanced C=10 with stop accuracy .6337/macro-F1 .6264. Outer result: accuracy .6592, macro-F1 .5713, balanced accuracy .5213, recalls [.780,.588,.432,.286]. Versus same-fold end-to-end, accuracy +.0184 and macro-F1 +.0171, but Moderate recall was lower (.286 vs .357). Small single-fold gain; do not promote yet. Artifact: `outputs/experiments/corrected_v2/f1_s42_sqrt_base_160/A/decoupled_logistic_result.json`.

- A f2_s42_sqrt_base_160 selected epoch 24, outer accuracy 0.5984, macro F1 0.5030, balanced 0.4776, recall [0.655, 0.647, 0.296, 0.312], adjacent errors 531.

- Fold-2 square-root Model A selected epoch 24 (25-epoch budget). Outer: accuracy .5984, macro-F1 .5030, balanced accuracy .4776, recalls [.655,.647,.296,.313], 531 adjacent errors. All 16 outer Moderate images belong to one inferred group.
- Decoupled logistic head fold 2 selected balanced C=.01 by inner-stop macro-F1 .5914. Outer: accuracy .6122, macro-F1 .5164, balanced accuracy .4906, recalls [.711,.582,.357,.313]. Versus end-to-end fold 2, accuracy +.0138, macro-F1 +.0134; still weak absolute performance and the Moderate result is one group.
- Cached-head 3-fold pilot compared logistic, RBF SVM, cosine prototypes, cumulative ordinal logistic, and small MLP, selecting each method's hyperparameters on its inner stop partition. Outer mean metrics (accuracy / macro-F1 / balanced accuracy): see `outputs/experiments/corrected_v2/head_summary_3fold.json`. MLP shows the strongest mean macro-F1 in this small run but did not converge within 120 iterations on folds 0 and 2; do not promote. Ordinal head underperformed; cosine and RBF had unstable fold rankings. Across folds, decoupled logistic gains over the end-to-end square-root baseline were modest and not consistently minority-preserving. Hardest class remains MildDemented, adjacent stage errors dominate. Next controlled representation experiment is fold-0 224px at identical split/recipe; subsequent aspect-preserving 160px variant.

- A f0_s42_sqrt_base_224 selected epoch 17, outer accuracy 0.6041, macro F1 0.6091, balanced 0.5893, recall [0.587, 0.698, 0.43, 0.643], adjacent errors 562.

- Cached-head comparison summary across 3 grouped outer folds: logistic mean accuracy .6425, macro-F1 .5751, BA .5404; RBF SVM .6379/.5628/.5254; cosine prototypes .6267/.5523/.5694; ordinal cumulative logistic .6387/.5561/.5137; MLP .6481/.5781/.5400. The MLP had convergence warnings at its 120-iteration cap in folds 0 and 2. RBF/cosine/ordinal do not consistently beat logistic; no head promoted. Candidate-by-fold confusion matrices/predictions: `head_comparison_3fold.json` plus per-fold `head_comparison.json` and `head_*_outer.npz`.
- Controlled fold-0 224px run completed at 20 epochs, selected epoch 17. Outer accuracy .6041, macro-F1 .6091, BA .5893, recalls [.587,.698,.430,.643], adjacent errors 562. Compared with matched 160px square-root outer (.6316/.6267/.6141; recalls [.720,.578,.444,.714]), 224px reduced accuracy by 2.76 pp and macro-F1 by .0176, with only a small Mild-recall decrease but lower NonDemented and Moderate recall. Do not adopt 224px as-is. Run aspect-preserving padded 160px next to test whether square distortion is contributing.

- A f0_s42_sqrt_padded_160 selected epoch 25, outer accuracy 0.6284, macro F1 0.5980, balanced 0.5554, recall [0.759, 0.565, 0.327, 0.571], adjacent errors 466.

- Controlled aspect-preserving 160px padded fold-0 run completed 25 epochs, selected epoch 25. Outer: accuracy .6284, macro-F1 .5980, balanced accuracy .5554, recalls [.759,.565,.327,.571], 466 adjacent errors. It improved over 224px stretching but remained below matched 160px square baseline (.6316/.6267/.6141); do not adopt padding yet.

- A f0_s42_sqrt_contrastive_160 selected epoch 25, outer accuracy 0.6343, macro F1 0.6284, balanced 0.6138, recall [0.715, 0.6, 0.425, 0.714], adjacent errors 484.

- Group-aware supervised contrastive fold-0 run completed 25 epochs, selected epoch 25. Outer: accuracy .6343, macro-F1 .6284, balanced accuracy .6138, recalls [.715,.600,.425,.714], 484 adjacent errors. Relative to square-root 160px baseline, gains were +.26 pp accuracy and +.0017 macro-F1, with essentially unchanged BA and minority recall. Not a substantial improvement; do not promote. Artifacts under `f0_s42_sqrt_contrastive_160/A`.

- A f0_s42_sqrt_ordinal_160 selected epoch 24, outer accuracy 0.6408, macro F1 0.6183, balanced 0.6256, recall [0.732, 0.615, 0.369, 0.786], adjacent errors 481.

- A f0_s42_sqrt_hierarchy_160 selected epoch 25, outer accuracy 0.6382, macro F1 0.6407, balanced 0.6393, recall [0.692, 0.636, 0.444, 0.786], adjacent errors 487.

## Strategic reassessment, 2026-12-14

- Stopped spatial attention at the epoch 11 boundary after verifying resume.pt with 142 optimizer entries, EMA and raw weights, scheduler step 880, both random states and complete history. Partial epoch 12 discarded. Inner accuracy .5525, macro F1 .5288. No outer result. This was also confounded by reinitializing the norm and classifier when replacing the pooling head.
- Pushed only demo_images/mild_2.jpg in 2ade185e744a277a685001cfad42141bc85618a7. The previously refreshed image had remained local. Both local production exports matched remote hashes. Verified GitHub bytes and fresh live Both page with Mild 2 at 91.7% and 92.1% (A/B), training group 31. Curated demo only. Live overlays reported unavailable. See outputs/demo_selection/mild_2_replacement.json and live_mild2.png. Seven other local demo changes excluded.
- Freeze new comparisons before selection. Use all three existing internal group partitions, including heavily reused fold 0, for development. Check training size and split difficulty with one fixed DINOv2 CLS+mean RBF model (historical C=10). Score each unchanged inner fit on its outer and on validation for diagnosis only. Add the unused inner stop groups to quantify data scaling. Compare to the saved full-train validation score. No decisions tuned on official validation. Image diagnostics and model development use training rows only.

- Audit and fixed controls completed. 4,570 unique decoded training images, 37 conflicting-label edges across the manifest, 35 in training. Training foreground center SD 0.14 x 0.75 pixels. DINO RBF diagnostic at 2,541 fit images averaged .6545 internal vs .6943 validation on identical fits. At 3,047, .6742 vs .7146. One cannot credit the 17.90 pp historical difference to model choice. See outputs/experiments/reassessment/matched_dino.csv and baseline_forensics.json.
- Preprocessing controls after visual review of four classes. Three-fold 48px raw RBF .6895/.5783/.5350, 1st/99th percentile foreground clipping .6996/.5894/.5466, crop .6764/.5533/.5141, exterior .4451/.2481/.2568, 8px border .5002/.1667/.2500. Clipping helped but Moderate recall reached only 1/16 on fold 2. Preserve full field. No relabeling or exclusions.

- H1 fixed clipped feature KRR, 3-fold mean accuracy/F1/BA. Natural .6915/.5954/.5471, tempered groups .6943/.5975/.5498, effective-number weighting .6913/.6191/.5750, inner-tuned Mild/Moderate margins .6888/.6022/.5626. Effective weighting lifted Moderate correct from 14 to 18/44 and Mild from 268 to 285/640. Margins improved Mild to 335/640 without extra Moderate. Mean Moderate recall still trailed corrected A. Native HOG alone .6869/.5706/.5276. Its disagreement with clipped KRR (~23%) motivates a matched local/global head. Fold-mean oracle from clipped KRR and A ~80.3%. See boundaries.json, thresholds.json, disagreement.json.
- H2 prespecification. Train small RBF networks via regularized cross entropy on training-centered kernel features. Compare clipped alone, native gradients alone and an equal concatenation of their RKHS maps. Use effective-number sample weights for all three, 25 epochs, two seeds, stop-only checkpoint selection. Fixed natural fit coverage. H3 will fit grouped OOF calibration and stacking only where base learners can be refit without any exposure to meta-validation groups.

- H2 completed all 18 training runs, 20–25 epochs each. Dual kernel map mean acc/F1/BA .6670/.5633/.5204 seed 42 and .6659/.5789/.5365 seed 77. Better than either SGD-trained single-view network in mean accuracy, behind simpler effective KRR. Both dual seeds missed 15/16 Moderate on fold 2. No promotion. Checkpoints contain exact maps' hashes, partitions, model, optimizer, scheduler, RNG and history.
- H3 prespecification. Use effective KRR clipped and HOG and equal-weight feature concatenation (mean kernel). Fit single-view probability calibration and multinomial stack only on inner group-out predictions from the fit subset. Compare uniform mean of calibrated probabilities, stack, and feature fusion. Consider a minority-aware stack with class weight sqrt(inverse fit count) independently. A selected candidate per fold uses stop F1 then BA. No learned stack over the prior ConvNeXt checkpoints, which have no fit-only cross-fitted logits. A fixed prediction average provides a separate diagnostic. Repeat one locked fit recipe on the full outer training pool to measure data scaling. Keep all outer scores descriptive.

- H3. At matched size the square-root cost stack was selected by inner macro F1 on all folds and both OOF partition seeds. Mean .6964/.6226/.6073, recalls .787/.629/.558/.455. Baseline .6236/.5613/.5347, recalls .685/.655/.337/.461. More accurate but Moderate is not a demonstrated improvement. Fixed recipe fitted on all non-outer groups reached .7300/.6740/.6614; uncalibrated equal kernel fusion .7385/.6605/.6106. Attribution requires matching training size.
- Replication prespecification. Retain the fixed stack and feature-fusion comparison on a different three-fold allocation (seed 109) and a five-fold volume check (seed 109), inside frozen train only. Same nested seed 137 for stack fits. Also measure cross-group nearest training similarity, group bootstrap uncertainty and controlled ablation of base weighting where warranted. No outcome-dependent regrouping.

- H3 alternate allocation, stack 72.67% on three folds and 75.03% on five. Direct ConvNeXt inner-stop masking changed 0/1,518 decisions for exterior removal and 0/1,518 for the 8px border. Final raw weights beat EMA on accuracy, lost macro F1 in two folds.
- Critical sensitivity finding. Matching grouped development stacked accuracy changes from 40.07% to 98.95% across quartiles of nearest fit 48px raw Pearson correlation. Grouping only by the previous ResNet and pHash rule misses 751 cross-component train pairs at r >= .99. Quarantine the apparent gain as potentially dependent on correlated slices. Before scoring, specify a train-only stress protocol linking all prior groups plus raw 48px r >= .99 and >= .98 independently. No change to frozen manifest or class labels. All train rows get one held-out prediction per scenario. Use the same fixed learners as in the expanded three-fold comparison, including strictly nested meta folds. Compare with known validation similarity as a descriptive audit only.

- Pixel matching stress invalidates promotion. At 0.99 the matched stack got 738/738 nearest held-out rows right. Linking all old groups plus high-correlation train pairs reduced the expanded recipe from .7300 to .5379 at r>=.99 and .5159 at r>=.98. Each got just 1/44 Moderate. These are different group allocations, not measured patient identities. Do not interpret the old accuracy gain as a generalizable benefit. Saved production validation predictions and train-to-validation similarity show 261/917 validation images with a .99 match. No test reads.
- Follow-up predefinition. On both tightened partitions, fixed regularized logistic and a 25-epoch small network over coarse per-region intensity and gradient summaries to reduce detailed slice matching. Natural coverage with square-root inverse loss weights, no additional sampler or thresholding. Compare the same regularized logistic on frozen DINO embeddings as exploratory. Use no outer data for fitting. Keep every original group intact.

- Coarse structural follow-up finished 12 fixed 25-epoch fits on tightened groups. At .98, summary logistic .5089/.3374/.3496; MLP .4966/.3309/.3405 and .4944/.3343/.3436, all with zero Moderate. Frozen DINO logistic .5196/.3464/.3509 and 1/44 Moderate. At .99, DINO .5293/.3588/.3633. Consequence: evaluate one last controlled change to the same low-dimensional logistic classifier under linked grouping. Compare fixed natural, square-root, uniform-class, group-tempered within class and equal group within class. Track false positives and precision, retaining all images.

- Final class and group weight control at .98. Uniform class and group cost produced 2 true and 326 false Moderate calls, precision 0.61%, accuracy .4975, F1 .3415, BA .3603. At .99 it gave 3 true and 399 false. Square-root class mass with equal group mass at .98 gave .5395/.3544/.3584 and zero true Moderate. Reject. Initial dtype mismatch before the first fit was fixed by allocating floating weights.
- Reproduced all 736 correct validation predictions in aggregate for the historical 80.26% B + DINO balanced head. At train-to-validation 48px correlation ≥.99 it scored 243/261 (93.10%) versus 493/656 (75.15%) elsewhere. Association only. No test images or predictions used for new decisions. See champion_similarity.json, link_audit.json and correlated.png in outputs/experiments/reassessment.
- Verification complete. Checked all 30 trained neural resume files, suspended spatial state, linked group containment at inner and outer levels, full training coverage, 256 result rows against matrices, original data manifest SHA and both v2 hashes. Reassessment, scripts, contact sheets and metrics remain local. No training running. Only pushed file was demo_images/mild_2.jpg. Fresh Streamlit Both session confirmed 91.7% / 92.1% Mild; activation overlays unavailable. git main and remote at 2ade185e744a277a685001cfad42141bc85618a7.

## Application cleanup and source recovery
- Removed the application Grad-CAM workflow and fixed clean startup import order. All 16 demo results including probabilities identical. Four lightbox tests passed. Clean CPU browser checks confirmed Mild 2 and upload. Research-only source retained. No push.

## Alternative grouping linear probes (2026-12-14)

Three group manifests were scored on training-only rows using 3-fold StratifiedGroupKFold (seed 1729). Scaling and classifiers were fit within each fold. Results are sensitivity analyses, not verified patient-level generalization. The complete-linkage manifest is restricted to 1,200 anchors and leaves the rest as singletons, which likely overstates independence and explains its high scores.

| Grouping | Linear fusion acc / macro-F1 / BA | Mean recall [Non, VeryMild, Mild, Moderate] |
|---|---:|---|

| complete_linkage_sampled | 0.826 / 0.826 / 0.803 | [0.8652668416447944, 0.8012533582552765, 0.7484899009843066, 0.7984126984126984] |

| mutual_nearest | 0.704 / 0.633 / 0.599 | [0.7852143482064742, 0.6412493295200886, 0.5953739049039826, 0.375] |

| combined_phash_ssim_corr | 0.718 / 0.688 / 0.649 | [0.8092738407699037, 0.636254400573392, 0.6046685094993638, 0.5476190476190476] |


Confusion matrices, per-fold recall and timings are in `outputs/experiments/reassessment/grouping_sensitivity/linear_probe_results.csv`. RBF evaluation was stopped after 16 minutes without saved output due to impractical high-dimensional kernel fitting. Incremental linear probes completed. Pinned DINOv2-S/14 training-only embedding extraction is now running in a separate cache.

## Frozen DINOv2 feature comparison (2026-12-14)

Extracted 4,570 train-only images with pinned DINOv2-S/14 (revision 4610ca14, SHA-256 04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081), cache `outputs/experiments/dinov2/train_frozen_dino_v1.npy`. Three-fold grouped evaluation used fold-fit scaling/PCA and balanced logistic regression.

| Grouping | DINO | DINO+clip+HOG | DINO+robust+HOG |
|---|---:|---:|---:|

| complete_linkage_sampled | [0.61, 0.572, 0.598] | [0.711, 0.719, 0.695] | [0.715, 0.73, 0.709] |

| mutual_nearest | [0.571, 0.473, 0.475] | [0.635, 0.579, 0.546] | [0.641, 0.578, 0.546] |

| combined_phash_ssim_corr | [0.569, 0.524, 0.524] | [0.639, 0.602, 0.574] | [0.646, 0.615, 0.583] |

DINO did not outperform the handcrafted clip+HOG probe consistently. The sampled complete-linkage split remains optimistic due anchor subsampling; mutual-nearest and combined group results are lower. Logistic convergence warnings affect some fused fits and require cautious interpretation.

## Final sprint training launched

Generated 224px train and validation caches only (4,570/917 images; no test cache read or written), then launched ConvNeXt V2 Femto Model A: sampler balancing, LLRD .75, EMA .999, 25-epoch cap, batch 16, patience 7. Run output prefix `outputs/experiments/final_sprint/modela`. CPU training is active; checkpoint/epoch logs should be inspected after completion.

## Release verification, 14 December 2026

The 224px run is under outputs/outputs/experiments/final_sprint because the training CLI prepends outputs. Epoch 6 reached validation macro-F1 .6963, balanced accuracy .7423 and Moderate recall 12/12. The original command omitted --val-only. No 224px test cache exists. Continue directly from the last complete training state. Legacy Model A saves optimizer, scheduler, raw and EMA weights but lacks RNG state. The new engine saves RNG for subsequent runs.

Both 160 and 224 train/val caches exactly matched all 5,487 source hashes, labels and resized pixel arrays. Verified 5,127 containment edges. All eight training demos passed twice on Python 3.12 CPU. Playwright verified all four pages, 16 Compare charts and upload workflows at both widths. 36 pytest tests and donor parity passed.

Freeze promotion criteria before candidate validation. Compare each staged export with v2 independently on the same 917 scans and six views. Require improved macro-F1, no overall accuracy or balanced accuracy loss, no Moderate loss and no more than two fewer correct Mild cases. Check accuracy and F1 on the 656 less similar validation scans as a sensitivity veto. No threshold tuning on these subsets. Use the original test results for unchanged exports. New test evaluation applies only to selected replacements.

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
