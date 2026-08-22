#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JOB_NAME="${JOB_NAME:-m1_m16_stage1_a40_811}"
ACCOUNT="${ACCOUNT:-${NAISS_ACCOUNT:-}}"
PARTITION="${PARTITION:-alvis}"
TIME_LIMIT="${TIME_LIMIT:-24:00:00}"
GPUS="${GPUS:-gpu:A40:4}"
CPUS_PER_TASK="${CPUS_PER_TASK:-16}"
SEEDS="${SEEDS:-20260610 20260611 20260612}"

cd "$PROJECT_DIR"
mkdir -p outputs/slurm

if [[ -z "$ACCOUNT" ]]; then
  echo "Set ACCOUNT or NAISS_ACCOUNT to the Slurm allocation name" >&2
  exit 2
fi

if command -v python3 >/dev/null 2>&1; then
  python3 scripts/migrate_multiseed_seed_layout.py --seeds "$SEEDS" --apply
elif command -v python >/dev/null 2>&1; then
  python scripts/migrate_multiseed_seed_layout.py --seeds "$SEEDS" --apply
else
  echo "Warning: no Python found; skipping old multi-seed layout migration" >&2
fi

CURRENT_USER="${USER:-$(id -un)}"
if squeue -u "$CURRENT_USER" -n "$JOB_NAME" -h 2>/dev/null | grep -q .; then
  echo "Refusing to submit duplicate active job named $JOB_NAME" >&2
  squeue -u "$CURRENT_USER" -n "$JOB_NAME" -o '%i %T %j %P %D %R %b %M %l' >&2 || true
  exit 1
fi

sbatch \
  -A "$ACCOUNT" \
  --partition="$PARTITION" \
  --nodes=1 \
  --ntasks=1 \
  --cpus-per-task="$CPUS_PER_TASK" \
  --time="$TIME_LIMIT" \
  --gres="$GPUS" \
  --job-name="$JOB_NAME" \
  --output=outputs/slurm/%x_%j.out \
  --error=outputs/slurm/%x_%j.err \
  --wrap="cd \"$PROJECT_DIR\"; module purge; module load PyTorch-bundle; export SEEDS=\"$SEEDS\"; export RUNS=\"m16,m1\"; export CUDA_GPUS=0,1,2,3; export MAX_WALL_MINUTES=1420; export STAGE1_ONLY=1; export ENABLE_BATCH_PROBE=1; export PROBE_MIN_USED_GB=24; export PROBE_MAX_USED_GB=38; export PROBE_STAGE1_CANDIDATES=\"512 640 768 896 1024 1152\"; export PROBE_M16_STAGE1_CANDIDATES=\"64 96 128 160 192 224\"; bash scripts/run_811_m1_m16_multiseed.sh"
