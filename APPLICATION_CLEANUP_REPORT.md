# Application cleanup

Local changes only. No deployment or Git commit.

- app/runtime.py now caches prediction and metadata. The existing no-grad CPU classifier and TTA are unchanged. The app no longer registers gradient hooks or requests backward passes.
- app/prediction.py removes the overlays and retains the Model B branch chart at full width. app/views/both.py removes activation comparisons. app/components.py retains confidence, severity and loading UI. app/style.css removes difference-map styling. Deleted app/gradcam.html including the interactive canvas and script.
- app/app.py puts the project directory first to prevent app.py shadowing the package under python -m streamlit. tests/test_lightbox.py checks the new cache contract.
- No dependency changes. Research code in inference.py and audit_moderate_sanity.py, Matplotlib, historical artifacts, weights and reports remain available.

## Verification

Python 3.13, CPU, two Torch threads, cached model objects and eight uncached dual predictions in separate before/after processes. All 16 returned classifications, probabilities, confidence, auxiliary outputs and other fields except timing matched exactly. A backward-call trap did not fire after cleanup. Local Moderate, Mild, Very Mild and Non demos were included. Mild 2 scored Mild at 91.6539% / 92.0956%. These are curated training demos. Seven pre-existing local demo replacements are outside this change.

Median wall time for both models including former visualization work fell from 714 to 447 ms. Process peak working set went from 567.5 to 447.5 MiB. This small Windows sample includes imports and allocator effects and does not estimate cloud latency.

Four tests passed via python -m pytest tests/test_lightbox.py -q. Clean uv Python 3.12.13 environment installed app/requirements.txt with CPU Torch 2.11 and torchvision 0.26. Browser checks used a local server on port 8573, one Chromium page at a time. Model A and B displayed Mild 2, branch contributions were present on B, and Both showed agreement. Uploading mild_1.jpg on Both produced 93.7% for A. No activation messages. The first clean launch failed due to import shadowing and was corrected. This verifies local compatibility only.


## Release checks

The previous hidden navigation selector and the collapsed confusion matrix section were both corrected in browser verification. The full Playwright suite opened each of eight demos on all four views at 1440 and 390 pixels in a clean Python 3.12.13 environment. It verified Plotly SVGs and chart layers on A (2), B (3), Both (9) and Compare (16). It exercised the split, class, normalized confusion and precision–recall controls, metrics CSV download, upload, invalid file, clearing, refresh, responsive navigation and contrast. No console errors or horizontal overflow were detected. This replaces the earlier text-only check. Evidence is saved locally under artifacts/ui-checks.

The app checks each model file against the SHA-256 in the evaluation summary, verifies class order, input dimensions, tag and TTA, and loads the explicit CPU export. app/scan.py labels demos as curated training samples. cache_dataset.py no longer replaces them with test images. tests/lightbox_browser.cjs verifies rendered plots in place of the retired overlay controls. verify_release.py verified the membership and repeatability of every demo. See demo_manifest.csv. The Python 3.12 environment contains CPU Torch 2.11 and torchvision 0.26, with no NVIDIA or CUDA distribution.

## Final v3 verification

The earlier benchmark and Mild 2 scores above apply to v2. The selected v3 exports use 224 pixels and six views. The clean app environment passed repeated inference on all eight training examples. Mild 2 returned MildDemented at 92.7041% and 93.4276%. Median dual prediction time over the eight files with models loaded was 505.3 ms and peak process working set was 425.3 MiB on Windows with two Torch threads. These measurements include image opening. The eight-thread evaluation benchmark in comparison_table.csv uses a different timing scope.

After v3 selection, 36 Python tests passed. The full browser run passed again with the selected weights and summary at both widths. app/views/compare.py shows the evaluated hash prefixes. The published bundle tests check the v3 configuration. The live URL is https://alzheimer-prediction-model.streamlit.app/. Local checks do not establish cloud status.
