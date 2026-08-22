# DINO Segmentation

This is the entry point for the DINO/DINOv3 crack-segmentation task.

## Active Code

```text
src/dinov3_crack/
scripts/train_dinov3_crack.py
scripts/train_dinov3_crack_tiles.py
scripts/probe_dinov3_tile_batch.py
scripts/smoke_dinov3_crack_model.py
scripts/smoke_dinov3_crack_tiles.py
```

## Active Configs

```text
configs/dinov3/811_dinov3_vitb16_fpn_gate.yaml
configs/dinov3/811_dinov3_vitb16_tile1024_fpn_gate.yaml
```

## Main Run Script

```text
scripts/run_dinov3_tile_batch_tune_811.sh
```

This script is the DINO tile-batch tuning/training entry point used on Alvis.

## External Prerequisites

DINO is not self-contained in this Git repository. Before running it:

1. Put the official DINOv3 source checkout at `external/dinov3/`.
2. Obtain the matching `dinov3_vitb16` pretrained `.safetensors` file.
3. Point `DINOV3_WEIGHTS` to that file.

For example:

```bash
export DINOV3_WEIGHTS=/path/to/dinov3_vitb16_pretrain_lvd1689m.safetensors
bash scripts/run_dinov3_tile_batch_tune_811.sh
```

Both the external source and pretrained weights are intentionally excluded from
Git. On Alvis, the launcher defaults to the module used for the original run;
set `DINO_PYTORCH_MODULE` if that module version is no longer available.

## Main Outputs

```text
outputs/experiments/811_fixed_split/dinov3_crack/
```

This folder contains DINO/DINOv3 training runs, probe logs, selected batch-size
artifacts, checkpoints, and validation metrics.

## Notes

DINO uses the same crack segmentation dataset family as the UNet workflow, but
the model code and outputs are separate from the UNet architecture comparison.
