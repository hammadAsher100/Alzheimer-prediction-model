# Dataset provenance and grouping audit

## Scope and status

This audit uses the frozen `data/splits.csv` (SHA-256 `e0886c7307cb648aac31e8441a9235689aac65ff71c8dfec16496e080fd98733`) and training-partition metadata and cached features. It does not change the manifest or read official test images for model selection. Patient identity is **not verified**.

## Source lineage

The 6,400-image class totals (3,200 NonDemented, 2,240 VeryMildDemented, 896 MildDemented, 64 ModerateDemented) exactly match 100, 70, 28 and 2 multiplied by 32. A published OASIS-1 paper reports 70 CDR 0.5, 28 CDR 1 and 2 CDR 2 subjects. This is circumstantial consistency, not proof that this Kaggle image set contains exactly 32 slices from each subject. The same OASIS-1 source describes original MRI volumes as 176×208×176 and discusses extracting selected axial slices, but the available evidence does not establish that this Kaggle set used that extraction pipeline. [OASIS-1 MRI study](https://pmc.ncbi.nlm.nih.gov/articles/PMC8466762/)

The uraninjo Kaggle listing is described as an augmented collection derived from an existing four-class image dataset. A separate published account attributes the earlier dataset to an online hand-collected image set, rather than a traceable OASIS release. Neither establishes patient identifiers or a reliable mapping between tourist55 files and OASIS subjects. Kaggle access/API metadata did not provide source subject IDs, acquisition IDs, slice indices or a verifiable transformation manifest. No original DICOM/NIfTI source was available for hash or registration matching.

**Verified:** class totals; filenames; checksums; duplicate and similarity diagnostics within accessible project data. **Hypothesis:** 200 subjects with 32 slices each. **Unresolved:** image-to-volume provenance, subject/session IDs, exact slice selection, orientation, and augmentation ancestry. Similar class counts alone cannot establish lineage.

## Dataset and grouping evidence

The manifest contains 6,400 unique file hashes overall and the training cache has 4,570 decoded rows. A prior audit reports 37 edges with conflicting labels across the manifest, 35 inside train. These are similarity/duplicate flags requiring image-level review, not grounds for relabeling. The cached training image-quality audit found no decode failures, edge-touching foreground, detached bright regions or 8-pixel border cases; class median intensity/focus summaries are in `outputs/experiments/reassessment/quality_by_class.csv`.

The previous pixel-correlation audit found 751 cross-existing-group training pairs at Pearson r≥.99 and 955 at r≥.98, with no label discordance in those sets. Linking edges transitively yielded 473 groups (largest 890 images) at .99 and 400 (largest 904) at .98. These giant connected components demonstrate chaining. They are not plausible subject counts and are unsuitable as literal patient groups. Thresholds also risk merging similar anatomy. Cross-validation under these linked partitions gave much lower scores and sparse Moderate support. For example, at .99, saved fold accuracy ranged roughly .52–.59 for the reported fixed kernels/stack, with Moderate recall commonly 0–.09. These are stress tests, not validated patient-level estimates.

The accessible CSV filenames mix sequential class names (for example `nonDem125.jpg`) and names containing numeric prefixes/parentheses. No documented naming schema ties those numbers to a person or slice. Enforcing groups of 32 would be outcome-driven and unsupported. No subject identifiers were recovered.

## Evaluation recommendations

Keep the historical manifest immutable and label its grouping as inferred. Report image-level metrics alongside group-level metrics and group-bootstrap intervals. Any proposed experimental grouping must be defined without using model accuracy, retain an uncertainty field, report size distributions and cross-group similarity, and be stress-tested against both false merges and false splits. With only two nominal Moderate subjects suggested by the hypothesis, conventional five-fold patient-level performance for Moderate cannot be estimated reliably even if the hypothesis were verified. Obtain source-level subject/session metadata or permitted original volumes before claiming patient-isolated performance.

## Accuracy context and next experiments

The historical 80.26% validation result is confounded by near-duplicate similarity: saved audit found 261/917 validation rows with a train image correlation ≥.99; model accuracy was 89.3–89.7% on these rows and 73.2–74.7% on the remainder. This is an association, not proof every pair is the same patient. Under linked stress folds, prior 73–75% stacking results fell substantially. Training size, group allocation and difficult minority support also differ, so their score difference cannot be attributed to one cause alone.

Cheap cached-feature evidence supports a conservative next step: foreground percentile clipping + regularized kernel features had 3-fold mean .6996 accuracy, .5894 macro-F1, .5466 balanced accuracy. Native HOG alone was weaker on mean accuracy, while paired-kernel neural models did not beat the simpler head reliably. Do not promote these numbers as patient-independent results because the underlying groups are uncertain. Highest-value follow-up is source metadata recovery, followed by blinded manual review of duplicate/sequence candidates, then a prespecified grouping algorithm evaluated for linkage precision/recall on any legally available identified reference subset. Only after that should model comparisons be run on that grouping.

## Sources

- [OASIS-1 MRI dataset and subject counts in a peer-reviewed study](https://pmc.ncbi.nlm.nih.gov/articles/PMC8466762/)
- [Kaggle uraninjo dataset listing](https://www.kaggle.com/datasets/uraninjo/augmented-alzheimer-mri-dataset)
- [Kaggle tourist55 dataset listing](https://www.kaggle.com/datasets/tourist55/alzheimers-dataset-4-class-of-images)
- [OASIS access and dataset documentation](https://sites.wustl.edu/oasisbrains/home/oasis-1/)

This is a partial provenance recovery: publicly accessible documentation and local artifacts were examined, but source files with subject identifiers were unavailable.
