# Shared Segmentation Assets

This folder documents pieces shared by the UNet and DINO segmentation tasks.

## Dataset

Expected sibling layout from the project root:

```text
../dataset_crack_normal_unet_811/
```

The project uses explicit `train`, `val`, and `test` splits.

## Manifests

```text
manifests/samples.csv
manifests/samples_summary.json
manifests/stage1_train_index.csv
manifests/stage1_val_index.csv
manifests/stage1_patch_summary.json
```

Manifest paths are machine-specific and should be regenerated after moving to a
server.

## Metrics And Post-Processing

```text
src/metrics.py
src/losses.py
scripts/evaluate_val.py
scripts/infer_holdout.py
```

Validation chooses post-processing parameters such as threshold and min-area,
which are then reused for holdout and manual inference.

## Geometry And Physical Measurement

```text
scripts/measure_inference_geometry.py
```

Geometry outputs include component area, skeleton length, horizontal span, and
width estimates. Physical units require a user-provided scale, for example
`mm_per_px`.

The handoff workspace may also contain the local-only browser calibration
package at `tools/scale_calibration_tool_m16_selected/`. Its selected image
assets make it unsuitable for normal Git history, so it is not part of a fresh
GitHub checkout.
