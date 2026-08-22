#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

if command -v module >/dev/null 2>&1; then
  module purge || true
  DINO_PYTORCH_MODULE="${DINO_PYTORCH_MODULE:-PyTorch/2.7.1-foss-2024a-CUDA-12.6.0}"
  module load "${DINO_PYTORCH_MODULE}"
fi

export DINOV3_WEIGHTS="${DINOV3_WEIGHTS:-${PROJECT_ROOT}/external/dinov3_weights/dinov3_vitb16_pretrain_lvd1689m.safetensors}"

if [[ ! -d "${PROJECT_ROOT}/external/dinov3" ]]; then
  echo "Missing local DINOv3 source at ${PROJECT_ROOT}/external/dinov3." >&2
  echo "Prepare the official DINOv3 repository there before launching this workflow." >&2
  exit 2
fi

if [[ ! -f "${DINOV3_WEIGHTS}" ]]; then
  echo "Missing DINOv3 weights: ${DINOV3_WEIGHTS}" >&2
  echo "Set DINOV3_WEIGHTS to the pretrained .safetensors file." >&2
  exit 2
fi

CONFIG="${DINO_TILE_CONFIG:-configs/dinov3/811_dinov3_vitb16_tile1024_fpn_gate.yaml}"
RUN_ID="${DINO_RUN_ID:-dinov3_tile_tune_$(date +%Y%m%d_%H%M%S)}"
RUN_ROOT="${DINO_RUN_ROOT:-outputs/experiments/811_fixed_split/dinov3_crack/${RUN_ID}}"
PROBE_ROOT="${RUN_ROOT}/probes"
mkdir -p "${PROBE_ROOT}" outputs/slurm

GPU_COUNT="${SLURM_GPUS_ON_NODE:-${CUDA_VISIBLE_DEVICES:-4}}"
if [[ "${GPU_COUNT}" == *","* ]]; then
  IFS=',' read -r -a _gpu_parts <<< "${GPU_COUNT}"
  GPU_COUNT="${#_gpu_parts[@]}"
fi
if ! [[ "${GPU_COUNT}" =~ ^[0-9]+$ ]]; then
  GPU_COUNT=4
fi

PROBE_STEPS="${DINO_PROBE_STEPS:-3}"
PROBE_WORKERS="${DINO_PROBE_NUM_WORKERS:-4}"
CANDIDATES="${DINO_TILE_BATCH_CANDIDATES:-128 256 512 768 1024 1280 1536}"
TARGET_RESERVED_GB="${DINO_TARGET_RESERVED_GB:-72}"
EVAL_BATCH_CAP="${DINO_TILE_EVAL_BATCH_CAP:-128}"

echo "run_id=${RUN_ID}"
echo "run_root=${RUN_ROOT}"
echo "config=${CONFIG}"
echo "weights=${DINOV3_WEIGHTS}"
echo "gpu_count=${GPU_COUNT}"
date
nvidia-smi || true

BEST_BATCH=""
BEST_RESERVED="0"
SUCCESSFUL_BATCHES=()

for batch in ${CANDIDATES}; do
  probe_dir="${PROBE_ROOT}/bs${batch}"
  probe_log="${RUN_ROOT}/probe_bs${batch}.log"
  rm -rf "${probe_dir}"
  mkdir -p "${probe_dir}"
  echo "=== probe global tile batch ${batch} ==="
  set +e
  torchrun --standalone --nproc_per_node="${GPU_COUNT}" \
    scripts/probe_dinov3_tile_batch.py \
    --config "${CONFIG}" \
    --tile-batch-size "${batch}" \
    --tile-eval-batch-size "$(( (batch > 4 ? batch / 2 : 4) > EVAL_BATCH_CAP ? EVAL_BATCH_CAP : (batch > 4 ? batch / 2 : 4) ))" \
    --steps "${PROBE_STEPS}" \
    --num-workers "${PROBE_WORKERS}" \
    --output-dir "${probe_dir}" > "${probe_log}" 2>&1
  status=$?
  set -e

  if [[ "${status}" -ne 0 ]]; then
    echo "probe batch ${batch} failed with status ${status}; see ${probe_log}"
    if grep -Eiq 'out of memory|CUBLAS_STATUS_ALLOC_FAILED|CUDNN_STATUS_ALLOC_FAILED|CUDA error' "${probe_log}"; then
      echo "OOM detected at batch ${batch}; stop probing upward."
      break
    fi
    tail -n 120 "${probe_log}" || true
    exit "${status}"
  fi

  summary="${probe_dir}/summary.json"
  reserved="$(python - "${summary}" <<'PY'
import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as handle:
    data = json.load(handle)
print(float(data.get("max_reserved_gb", 0.0)))
PY
)"
  alloc="$(python - "${summary}" <<'PY'
import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as handle:
    data = json.load(handle)
print(float(data.get("max_allocated_gb", 0.0)))
PY
)"
  echo "probe batch ${batch} ok: max_allocated_gb=${alloc}, max_reserved_gb=${reserved}"
  BEST_BATCH="${batch}"
  BEST_RESERVED="${reserved}"
  SUCCESSFUL_BATCHES+=("${batch}")

  if python - "${reserved}" "${TARGET_RESERVED_GB}" <<'PY'
import sys
reserved = float(sys.argv[1])
target = float(sys.argv[2])
raise SystemExit(0 if reserved >= target else 1)
PY
  then
    echo "target reserved memory reached at batch ${batch}; stop probing upward."
    break
  fi
done

if [[ -z "${BEST_BATCH}" ]]; then
  echo "No candidate batch size succeeded."
  exit 2
fi

echo "selected global tile batch ${BEST_BATCH}; reserved_gb=${BEST_RESERVED}"

ATTEMPTS=()
for (( idx=${#SUCCESSFUL_BATCHES[@]}-1; idx>=0; idx-- )); do
  ATTEMPTS+=("${SUCCESSFUL_BATCHES[$idx]}")
done

TRAINING_DONE=0
for batch in "${ATTEMPTS[@]}"; do
  eval_batch_cap="${DINO_TILE_EVAL_BATCH_CAP:-128}"
  eval_batch="$(( batch > 4 ? batch / 2 : 4 ))"
  if (( eval_batch > eval_batch_cap )); then
    eval_batch="${eval_batch_cap}"
  fi
  export DINO_TILE_BATCH_SIZE="${batch}"
  export DINO_TILE_EVAL_BATCH_SIZE="${eval_batch}"
  export DINO_NUM_WORKERS="${DINO_TRAIN_NUM_WORKERS:-8}"
  export DINO_EPOCHS="${DINO_EPOCHS:-30}"
  export DINO_VAL_EVERY="${DINO_VAL_EVERY:-5}"
  export DINO_SAVE_DIR="${RUN_ROOT}/train_bs${batch}/stage2"
  train_log="${RUN_ROOT}/train_bs${batch}.log"

  echo "=== start training with global tile batch ${batch}, eval batch ${DINO_TILE_EVAL_BATCH_SIZE} ==="
  set +e
  torchrun --standalone --nproc_per_node="${GPU_COUNT}" \
    scripts/train_dinov3_crack_tiles.py \
    --config "${CONFIG}" > "${train_log}" 2>&1
  status=$?
  set -e

  if [[ "${status}" -eq 0 ]]; then
    echo "training finished with batch ${batch}; save_dir=${DINO_SAVE_DIR}"
    TRAINING_DONE=1
    break
  fi

  echo "training failed with batch ${batch}, status ${status}; see ${train_log}"
  if grep -Eiq 'out of memory|CUBLAS_STATUS_ALLOC_FAILED|CUDNN_STATUS_ALLOC_FAILED|CUDA error' "${train_log}"; then
    echo "OOM during full training; retrying next lower successful batch if available."
    continue
  fi
  tail -n 160 "${train_log}" || true
  exit "${status}"
done

if [[ "${TRAINING_DONE}" -ne 1 ]]; then
  echo "All successful probe batch sizes failed during full training."
  exit 3
fi

if [[ "${RUN_M18_M20_AFTER_DINO:-0}" -eq 1 ]]; then
  echo "RUN_M18_M20_AFTER_DINO is deprecated and disabled in the cleaned delivery repo." >&2
  echo "Run UNet next-round experiments explicitly with scripts/run_811_next_round_m18_m21.sh." >&2
  exit 4
fi

exit 0
