#!/usr/bin/env bash
# Supply the allocation at submission time:
# sbatch --account=<NAISS_PROJECT> scripts/alvis_train_a100.sbatch
#SBATCH --partition=alvis
#SBATCH --job-name=unet_a100fat_template
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:A100fat:4
#SBATCH --time=0-12:00:00
# Keep these paths in the existing submit directory; Slurm opens them before
# the job body can create outputs/slurm/.
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$PWD}"
PYTORCH_MODULE="${PYTORCH_MODULE:-PyTorch-bundle}"
EXTRA_MODULES="${EXTRA_MODULES:-}"
GPU_DEVICES="${CUDA_GPUS:-0,1,2,3}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

cd "$PROJECT_DIR"
mkdir -p outputs/logs outputs/slurm

module purge
module load "$PYTORCH_MODULE"
if [[ -n "$EXTRA_MODULES" ]]; then
  # shellcheck disable=SC2086
  module load $EXTRA_MODULES
fi

python -c "import sys; print('python', sys.version)"
python -c "import torch; print('torch', torch.__version__); print('cuda', torch.cuda.is_available()); print('gpu_count', torch.cuda.device_count())"
python scripts/check_environment.py --strict

bash scripts/train_pipeline.sh --gpus "$GPU_DEVICES" $EXTRA_ARGS
