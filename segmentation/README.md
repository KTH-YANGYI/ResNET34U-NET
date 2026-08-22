# Segmentation Workspace

This folder groups the project by segmentation task while keeping the runnable
code paths (`src/`, `scripts/`, `configs/`, `outputs/`) stable.

```text
unet/    UNet two-stage segmentation workflow and M0-M21 experiment notes
dino/    DINO/DINOv3 segmentation workflow and tile experiment notes
shared/  dataset, metrics, post-processing, geometry, and calibration notes
```

Use this folder as the task-level entry point. The actual source code remains
under the project-root `src/` and `scripts/` directories.
