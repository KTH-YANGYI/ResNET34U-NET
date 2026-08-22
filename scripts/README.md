# Scripts

This folder now keeps only the main runnable entrypoints and Python helpers.

## Main Shell Entrypoints

- `train_pipeline.sh` - generic UNet prepare / Stage1 / Stage2 / holdout pipeline.
- `run_811_experiment_plan.sh` - main 811 fixed-split UNet experiment plan.
- `run_811_m1_m16_multiseed.sh` - 16-model x 3-seed comparison driver.
- `submit_811_m1_m16_multiseed.sh` - A100fat Slurm submission wrapper for the comparison.
- `submit_811_stage1_multiseed_a40.sh` - A40 Stage1 preparation wrapper for the three seeds.
- `run_811_next_round_m18_m21.sh` - current next-round UNet queue with preflight and OOM retry.
- `run_dinov3_tile_batch_tune_811.sh` - DINO tile batch probe and training workflow.
- `alvis_probe.sh` - Alvis environment / module / GPU diagnostic script.
- `alvis_train_a100.sbatch` - single Slurm A100fat template for server runs.

Slurm allocation names are deliberately not committed. Pass
`--account=<NAISS_PROJECT>` to `sbatch`, or set `ACCOUNT`/`NAISS_ACCOUNT` when
using the submission wrappers.

## Multi-seed Helpers

- `migrate_multiseed_seed_layout.py` - migrate older flat run folders into the seed layout expected by the driver.
- `set_config_batch.py` - update generated run configs with a selected batch size.
- `probe_train_batch.py` - probe train-time memory before committing to a full run.

M8 and M9 are now registered in the core model registry, so the multi-seed
driver uses the standard Stage2 train/evaluate/holdout entrypoints. Exact
server-era wrappers are retained only under `multi_seed/reproduction_code/`.

The old one-off supplement launchers were removed to keep this directory readable.
The model code, configs, checkpoints, and experiment outputs were not deleted.
