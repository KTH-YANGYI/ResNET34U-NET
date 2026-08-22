# UNet Segmentation

This is the entry point for the UNet crack-segmentation task.

## Active Code

```text
src/models/
src/models/variants/
src/losses.py
src/metrics.py
src/datasets.py
scripts/train_stage1.py
scripts/train_stage2.py
scripts/evaluate_val.py
scripts/infer_holdout.py
scripts/infer_selected_stage2.py
```

## Active Configs

```text
configs/canonical_baseline.yaml
configs/experiments/self_attention_d4d3.yaml
configs/experiments/prototype_cross_attention.yaml
```

## Main Experiment Scripts

```text
scripts/train_pipeline.sh
scripts/run_811_experiment_plan.sh
scripts/run_811_next_round_m18_m21.sh
```

Older one-off supplement launchers were removed during delivery cleanup. Their
results and generated configs remain under `outputs/experiments/811_fixed_split/`.

## Main Outputs

Generated runs remain local under `outputs/`. The GitHub-facing multi-seed
summary is under `multi_seed/`.

```text
outputs/experiments/811_fixed_split/phase1_baseline_selection/
outputs/experiments/811_fixed_split/stage1_s20260515/
outputs/experiments/811_fixed_split/stage1_s20260516/
outputs/experiments/811_fixed_split/phase2_architecture_full_single_seed/
outputs/experiments/811_fixed_split/manual_inference/
```

## Selected Models By Scope

```text
multi_seed/experiment_results/
  811_m8_tbn_selfattn_d4d3_s20260612/
    stage2/val_metrics.json
```

M8 seed 20260612 is the official single-run `stage2_score` leader in the
16-model x 3-seed comparison. Its local checkpoint is listed in
`multi_seed/SHA256SUMS.txt` and intentionally excluded from ordinary Git.

M16 is the earlier ResNet50 + skip-gate d4/d3/d2 model used for the image and
video inference examples. That deployment choice is a different scope from the
multi-seed ranking.

## Useful Documents

```text
README.md
项目文件总说明.md
multi_seed/README.md
```
