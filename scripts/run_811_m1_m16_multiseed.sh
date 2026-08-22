#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON:-python}"
GPU_DEVICES="${CUDA_GPUS:-0,1,2,3}"
DATASET_ROOT="${DATASET_ROOT:-$PROJECT_DIR/../dataset_crack_normal_unet_811}"
PLAN_ROOT="${PLAN_ROOT:-outputs/experiments/811_fixed_split}"
RUN_ROOT_REL="${RUN_ROOT_REL:-$PLAN_ROOT/phase2_architecture_full_multiseed}"
RUN_ROOT_ABS="$PROJECT_DIR/$RUN_ROOT_REL"
CONFIG_DIR="$RUN_ROOT_ABS/configs"
LOG_DIR="$RUN_ROOT_ABS/logs"
STATE_DIR="$RUN_ROOT_ABS/state"
CANONICAL_CONFIG="$PROJECT_DIR/configs/canonical_baseline.yaml"

SEEDS="${SEEDS:-20260610 20260611 20260612}"
RUNS="${RUNS:-m16,m1,m2,m3,m4,m5,m6,m7,m8,m9,m10,m11,m12,m13,m14,m15}"
WITH_HOLDOUT="${WITH_HOLDOUT:-1}"
DRY_RUN="${DRY_RUN:-0}"
STAGE1_ONLY="${STAGE1_ONLY:-0}"

STAGE2_BATCH_640="${STAGE2_BATCH_640:-320}"
STAGE2_BATCH_3840="${STAGE2_BATCH_3840:-16}"
STAGE2_EVAL_BATCH_640="${STAGE2_EVAL_BATCH_640:-80}"
STAGE2_EVAL_BATCH_3840="${STAGE2_EVAL_BATCH_3840:-1}"

STAGE1_BATCH_REGULAR="${STAGE1_BATCH_REGULAR:-896}"
STAGE1_BATCH_BACKBONE="${STAGE1_BATCH_BACKBONE:-128}"
STAGE1_REPLAY_BATCH_BACKBONE="${STAGE1_REPLAY_BATCH_BACKBONE:-32}"
STAGE2_BATCH_640_BACKBONE="${STAGE2_BATCH_640_BACKBONE:-160}"
STAGE2_BATCH_3840_BACKBONE="${STAGE2_BATCH_3840_BACKBONE:-8}"

ENABLE_BATCH_PROBE="${ENABLE_BATCH_PROBE:-1}"
PROBE_MIN_USED_GB="${PROBE_MIN_USED_GB:-45}"
PROBE_MAX_USED_GB="${PROBE_MAX_USED_GB:-72}"
PROBE_STAGE1_CANDIDATES="${PROBE_STAGE1_CANDIDATES:-${STAGE1_BATCH_REGULAR} 1152 1408 1664}"
PROBE_M16_STAGE1_CANDIDATES="${PROBE_M16_STAGE1_CANDIDATES:-${STAGE1_BATCH_BACKBONE} 192 256 320}"
PROBE_STAGE2_640_CANDIDATES="${PROBE_STAGE2_640_CANDIDATES:-${STAGE2_BATCH_640} 480 640}"
PROBE_STAGE2_3840_CANDIDATES="${PROBE_STAGE2_3840_CANDIDATES:-8 ${STAGE2_BATCH_3840} 20 24}"
PROBE_M16_STAGE2_640_CANDIDATES="${PROBE_M16_STAGE2_640_CANDIDATES:-${STAGE2_BATCH_640_BACKBONE} 240 320}"
PROBE_M16_STAGE2_3840_CANDIDATES="${PROBE_M16_STAGE2_3840_CANDIDATES:-4 ${STAGE2_BATCH_3840_BACKBONE} 12 16}"

MAX_WALL_MINUTES="${MAX_WALL_MINUTES:-1420}"
MIN_START_BUFFER_MINUTES="${MIN_START_BUFFER_MINUTES:-90}"

START_EPOCH_SECONDS="$(date +%s)"
LIVE_GPU_PID=""

usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_811_m1_m16_multiseed.sh [options]

Options:
  --seeds "A B C"      Space-separated seeds. Default: 20260610 20260611 20260612.
  --runs "m16,m1,..."  Comma-separated run ids. Default: m16 first, then m1-m15.
  --gpus IDS           Comma-separated GPU ids. Default: 0,1,2,3.
  --dataset-root PATH  Dataset root. Default: ../dataset_crack_normal_unet_811.
  --run-root PATH      Output root relative to project. Default: outputs/.../phase2_architecture_full_multiseed.
  --no-holdout         Skip holdout/test inference.
  --python PATH        Python executable. Default: python or $PYTHON.
  --dry-run            Print the queue and exit without touching outputs.
  -h, --help           Show this help.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --seeds)
      SEEDS="$2"
      shift 2
      ;;
    --runs)
      RUNS="$2"
      shift 2
      ;;
    --gpus)
      GPU_DEVICES="$2"
      shift 2
      ;;
    --dataset-root)
      DATASET_ROOT="$2"
      shift 2
      ;;
    --run-root)
      RUN_ROOT_REL="$2"
      RUN_ROOT_ABS="$PROJECT_DIR/$RUN_ROOT_REL"
      CONFIG_DIR="$RUN_ROOT_ABS/configs"
      LOG_DIR="$RUN_ROOT_ABS/logs"
      STATE_DIR="$RUN_ROOT_ABS/state"
      shift 2
      ;;
    --no-holdout)
      WITH_HOLDOUT=0
      shift
      ;;
    --python)
      PYTHON_BIN="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage
      exit 2
      ;;
  esac
done

split_runs() {
  local csv="$1"
  IFS=',' read -r -a RUN_LIST <<< "$csv"
}

read -r -a SEED_LIST <<< "$SEEDS"
split_runs "$RUNS"

print_dry_run() {
  echo "Project: $PROJECT_DIR"
  echo "Dataset: $DATASET_ROOT"
  echo "Run root: $RUN_ROOT_REL"
  echo "Layout: $RUN_ROOT_REL/seed_<seed>/<run_name>/..."
  echo "GPUs: $GPU_DEVICES"
  echo "Seeds: ${SEED_LIST[*]}"
  echo "Runs: ${RUN_LIST[*]}"
  echo "Regular Stage2 batch: 640x640=$STAGE2_BATCH_640, 3840x2160=$STAGE2_BATCH_3840"
  echo "Regular Stage1 batch: $STAGE1_BATCH_REGULAR"
  echo "M16 Stage1 batch: $STAGE1_BATCH_BACKBONE, replay=$STAGE1_REPLAY_BATCH_BACKBONE"
  echo "M16 Stage2 batch: 640x640=$STAGE2_BATCH_640_BACKBONE, 3840x2160=$STAGE2_BATCH_3840_BACKBONE"
  echo "Batch probe: enabled=$ENABLE_BATCH_PROBE, target=${PROBE_MIN_USED_GB}-${PROBE_MAX_USED_GB}GB peak reserved"
  echo "Stage1 only: $STAGE1_ONLY"
  echo "Queue:"
  local run_id seed
  if [[ "$STAGE1_ONLY" -eq 1 ]]; then
    for seed in "${SEED_LIST[@]}"; do
      echo "  - m16 stage1 seed ${seed}"
      echo "  - shared regular stage1 seed ${seed}"
    done
    return
  fi
  for run_id in "${RUN_LIST[@]}"; do
    run_id="$(echo "$run_id" | xargs)"
    [[ -z "$run_id" ]] && continue
    for seed in "${SEED_LIST[@]}"; do
      echo "  - ${run_id} seed ${seed}"
    done
  done
}

if [[ "$DRY_RUN" -eq 1 ]]; then
  print_dry_run
  exit 0
fi

mkdir -p "$CONFIG_DIR" "$LOG_DIR" "$STATE_DIR"

cd "$PROJECT_DIR"

log() {
  echo "[$(date '+%F %T')] $*"
}

gpu_count() {
  local ids="$1"
  if [[ -z "$ids" ]]; then
    echo 0
    return
  fi
  awk -F',' '{print NF}' <<< "$ids"
}

write_current_task() {
  local phase="$1"
  local run_name="${2:-}"
  local seed="${3:-}"
  local stage="${4:-}"
  local batch_desc="${5:-}"
  local log_path="${6:-}"
  cat > "$STATE_DIR/current_task.env" <<EOF
PHASE=$phase
RUN_NAME=$run_name
SEED=$seed
STAGE=$stage
BATCH_SIZE=$batch_desc
LOG_PATH=$log_path
STARTED_AT=$(date -Iseconds)
EOF
}

start_live_gpu_monitor() {
  local live_csv="$LOG_DIR/gpu_live.csv"
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=timestamp,index,name,memory.used,memory.total,utilization.gpu \
      --format=csv,noheader,nounits -l 10 >> "$live_csv" 2>/dev/null &
    LIVE_GPU_PID="$!"
  fi
}

cleanup() {
  if [[ -n "${LIVE_GPU_PID:-}" ]]; then
    kill "$LIVE_GPU_PID" 2>/dev/null || true
    wait "$LIVE_GPU_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

elapsed_minutes() {
  local now
  now="$(date +%s)"
  echo $(((now - START_EPOCH_SECONDS) / 60))
}

ensure_time_for_new_task() {
  local elapsed cutoff
  elapsed="$(elapsed_minutes)"
  cutoff=$((MAX_WALL_MINUTES - MIN_START_BUFFER_MINUTES))
  if [[ "$elapsed" -ge "$cutoff" ]]; then
    write_current_task "stopping_before_new_task" "" "" "" "" ""
    log "wall-clock guard reached (${elapsed} min >= ${cutoff} min); stopping cleanly so the job can be resumed later."
    exit 0
  fi
}

run_logged() {
  local name="$1"
  local phase="$2"
  local run_name="$3"
  local seed="$4"
  local stage="$5"
  local batch_desc="$6"
  shift 6

  ensure_time_for_new_task

  local log_path="$LOG_DIR/${name}.log"
  local monitor_path="$LOG_DIR/${name}_gpu.csv"
  local monitor_pid=""

  write_current_task "$phase" "$run_name" "$seed" "$stage" "$batch_desc" "$log_path"

  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=timestamp,index,name,memory.used,memory.total,utilization.gpu \
      --format=csv,noheader,nounits -l 30 > "$monitor_path" 2>/dev/null &
    monitor_pid="$!"
  fi

  log "start ${name}"
  if "$@" > "$log_path" 2>&1; then
    if [[ -n "$monitor_pid" ]]; then
      kill "$monitor_pid" 2>/dev/null || true
      wait "$monitor_pid" 2>/dev/null || true
    fi
    log "done  ${name} | log: ${log_path}"
  else
    local status="$?"
    if [[ -n "$monitor_pid" ]]; then
      kill "$monitor_pid" 2>/dev/null || true
      wait "$monitor_pid" 2>/dev/null || true
    fi
    log "fail  ${name} | log: ${log_path}" >&2
    tail -n 120 "$log_path" >&2 || true
    exit "$status"
  fi
}

run_train() {
  local script_path="$1"
  shift

  local count
  count="$(gpu_count "$GPU_DEVICES")"
  if [[ "$count" -gt 1 ]]; then
    env CUDA_VISIBLE_DEVICES="$GPU_DEVICES" \
      "$PYTHON_BIN" -m torch.distributed.run --standalone --nproc_per_node="$count" \
      "$script_path" "$@"
  else
    env CUDA_VISIBLE_DEVICES="$GPU_DEVICES" "$PYTHON_BIN" "$script_path" "$@"
  fi
}

json_number() {
  local json_path="$1"
  local key="$2"
  "$PYTHON_BIN" - "$json_path" "$key" <<'PY'
import json
import sys

path, key = sys.argv[1], sys.argv[2]
with open(path, "r", encoding="utf-8") as handle:
    data = json.load(handle)
print(data[key])
PY
}

choose_probe_candidate() {
  local stage="$1"
  local config_path="$2"
  local probe_name="$3"
  local candidates="$4"
  local image_size_key="${5:-}"
  local probe_dir="$LOG_DIR/batch_probes"
  mkdir -p "$probe_dir"

  local best_candidate=""
  local best_used="0"
  local candidate out_json out_log status used used_int max_int

  for candidate in $candidates; do
    out_json="$probe_dir/${probe_name}_bs${candidate}.json"
    out_log="$probe_dir/${probe_name}_bs${candidate}.log"
    log "probe ${probe_name}: batch=${candidate}${image_size_key:+ image=${image_size_key}}" >&2

    set +e
    if [[ "$stage" == "stage1" ]]; then
      run_train scripts/probe_train_batch.py \
        --stage stage1 \
        --config "$config_path" \
        --batch-size "$candidate" \
        --output-json "$out_json" > "$out_log" 2>&1
    else
      run_train scripts/probe_train_batch.py \
        --stage stage2 \
        --config "$config_path" \
        --batch-size "$candidate" \
        --image-size-key "$image_size_key" \
        --output-json "$out_json" > "$out_log" 2>&1
    fi
    status="$?"
    set -e

    if [[ "$status" -ne 0 ]]; then
      log "probe ${probe_name}: batch=${candidate} failed/oom, stop increasing | log: $out_log" >&2
      break
    fi

    used="$(json_number "$out_json" "max_reserved_gb")"
    log "probe ${probe_name}: batch=${candidate} ok, peak_reserved=${used}GB | log: $out_log" >&2

    used_int="$("$PYTHON_BIN" - "$used" "$PROBE_MAX_USED_GB" <<'PY'
import sys
used = float(sys.argv[1])
limit = float(sys.argv[2])
print(1 if used <= limit else 0)
PY
)"
    if [[ "$used_int" -eq 1 ]]; then
      best_candidate="$candidate"
      best_used="$used"
    else
      log "probe ${probe_name}: batch=${candidate} exceeded ${PROBE_MAX_USED_GB}GB target, use previous success" >&2
      break
    fi
  done

  if [[ -z "$best_candidate" ]]; then
    log "probe ${probe_name}: all candidates failed/oom; not starting real training with an unprobed batch" >&2
    exit 1
  else
    max_int="$("$PYTHON_BIN" - "$best_used" "$PROBE_MIN_USED_GB" <<'PY'
import sys
used = float(sys.argv[1])
floor = float(sys.argv[2])
print(1 if used < floor else 0)
PY
)"
    if [[ "$max_int" -eq 1 ]]; then
      log "probe ${probe_name}: selected $best_candidate, but peak_reserved ${best_used}GB is still below ${PROBE_MIN_USED_GB}GB after all candidates" >&2
    else
      log "probe ${probe_name}: selected $best_candidate at ${best_used}GB peak_reserved" >&2
    fi
  fi

  echo "$best_candidate"
}

autotune_stage1_config() {
  local config_path="$1"
  local probe_name="$2"
  local candidates="$3"

  if [[ "$ENABLE_BATCH_PROBE" -ne 1 ]]; then
    return
  fi

  local selected
  selected="$(choose_probe_candidate "stage1" "$config_path" "$probe_name" "$candidates")"
  "$PYTHON_BIN" scripts/set_config_batch.py --config "$config_path" --stage stage1 --batch-size "$selected"
  log "probe ${probe_name}: patched stage1 batch_size=$selected"
}

autotune_stage2_config() {
  local config_path="$1"
  local probe_name="$2"
  local candidates_640="$3"
  local candidates_3840="$4"

  if [[ "$ENABLE_BATCH_PROBE" -ne 1 ]]; then
    return
  fi

  local selected_3840 selected_640
  selected_3840="$(choose_probe_candidate "stage2" "$config_path" "${probe_name}_3840x2160" "$candidates_3840" "3840x2160")"
  selected_640="$(choose_probe_candidate "stage2" "$config_path" "${probe_name}_640x640" "$candidates_640" "640x640")"
  "$PYTHON_BIN" scripts/set_config_batch.py --config "$config_path" --stage stage2 --batch-640 "$selected_640" --batch-3840 "$selected_3840"
  log "probe ${probe_name}: patched stage2 batch_size_by_image_size 640x640=$selected_640 3840x2160=$selected_3840"
}

yaml_list() {
  local csv="$1"
  local output="["
  local first=1
  IFS=',' read -r -a parts <<< "$csv"
  local part
  for part in "${parts[@]}"; do
    part="$(echo "$part" | xargs)"
    [[ -z "$part" ]] && continue
    if [[ "$first" -eq 0 ]]; then
      output+=", "
    fi
    output+="\"$part\""
    first=0
  done
  output+="]"
  echo "$output"
}

stage1_config_path() {
  local seed="$1"
  mkdir -p "$CONFIG_DIR/seed_${seed}"
  echo "$CONFIG_DIR/seed_${seed}/stage1_s${seed}.yaml"
}

seed_root_rel() {
  local seed="$1"
  echo "$RUN_ROOT_REL/seed_${seed}"
}

stage1_save_dir() {
  local seed="$1"
  echo "$(seed_root_rel "$seed")/stage1_s${seed}/stage1"
}

stage1_checkpoint() {
  local seed="$1"
  echo "$(stage1_save_dir "$seed")/best_stage1.pt"
}

run_save_dir() {
  local run_name="$1"
  local seed="$2"
  echo "$(seed_root_rel "$seed")/$run_name"
}

seed_from_run_name() {
  local run_name="$1"
  if [[ "$run_name" =~ _s([0-9]+)$ ]]; then
    echo "${BASH_REMATCH[1]}"
  else
    echo "unknown"
  fi
}

run_config_path() {
  local run_name="$1"
  local seed
  seed="$(seed_from_run_name "$run_name")"
  mkdir -p "$CONFIG_DIR/seed_${seed}"
  echo "$CONFIG_DIR/seed_${seed}/${run_name}.yaml"
}

archive_incomplete_stage_dir() {
  local path="$1"
  local complete_file="$2"
  if [[ -d "$path" && ! -f "$complete_file" ]]; then
    local archived="${path}_incomplete_$(date '+%Y%m%d_%H%M%S')"
    log "archive incomplete dir: $path -> $archived"
    mv "$path" "$archived"
  fi
}

write_stage1_config() {
  local seed="$1"
  local config_path
  config_path="$(stage1_config_path "$seed")"
  cat > "$config_path" <<EOF
extends: $CANONICAL_CONFIG
name: 811_stage1_s${seed}
version: "2026-06-10"
canonical: false

common:
  seed: $seed

stage1:
  batch_size: $STAGE1_BATCH_REGULAR
  save_dir: $(stage1_save_dir "$seed")
EOF
}

write_stage2_config() {
  local run_name="$1"
  local seed="$2"
  local model_name="$3"
  local model_variant="$4"
  local strict="$5"
  local checkpoint="$6"
  local extra_yaml="${7:-}"
  local batch_640="${8:-$STAGE2_BATCH_640}"
  local batch_3840="${9:-$STAGE2_BATCH_3840}"
  local config_path
  config_path="$(run_config_path "$run_name")"

  cat > "$config_path" <<EOF
extends: $CANONICAL_CONFIG
name: $run_name
version: "2026-06-10"
canonical: false

common:
  seed: $seed

stage1:
  save_dir: $(stage1_save_dir "$seed")

stage2:
  model_name: $model_name
  model_variant: $model_variant
  stage1_checkpoint: "$checkpoint"
  stage1_load_strict: $strict
  auto_evaluate_after_train: false
  auto_evaluate_strict: false
  batch_size_by_image_size:
    640x640: $batch_640
    3840x2160: $batch_3840
  eval_batch_size_by_image_size:
    640x640: $STAGE2_EVAL_BATCH_640
    3840x2160: $STAGE2_EVAL_BATCH_3840
  save_dir: $(run_save_dir "$run_name" "$seed")/stage2
EOF

  if [[ -n "$extra_yaml" ]]; then
    printf '%s\n' "$extra_yaml" >> "$config_path"
  fi
}

write_m16_config() {
  local run_name="$1"
  local seed="$2"
  local stage1_batch="${3:-$STAGE1_BATCH_BACKBONE}"
  local stage2_batch_640="${4:-$STAGE2_BATCH_640_BACKBONE}"
  local stage2_batch_3840="${5:-$STAGE2_BATCH_3840_BACKBONE}"
  local config_path
  config_path="$(run_config_path "$run_name")"

  cat > "$config_path" <<EOF
extends: $CANONICAL_CONFIG
name: $run_name
version: "2026-06-10"
canonical: false

common:
  seed: $seed

stage1:
  pretrained: true
  allow_pretrained_fallback: true
  model_variant: resnet50_skipgate_d4d3d2
  skip_attention_levels: ["d4", "d3", "d2"]
  skip_attention_gamma_init: 0.0
  batch_size: $stage1_batch
  stage1_replay_batch_size: $STAGE1_REPLAY_BATCH_BACKBONE
  save_dir: $(run_save_dir "$run_name" "$seed")/stage1

stage2:
  model_name: 811_m16_resnet50_skipgate_d4d3d2
  model_variant: resnet50_skipgate_d4d3d2
  pretrained: true
  allow_pretrained_fallback: true
  skip_attention_levels: ["d4", "d3", "d2"]
  skip_attention_gamma_init: 0.0
  stage1_checkpoint: "$(run_save_dir "$run_name" "$seed")/stage1/best_stage1.pt"
  stage1_load_strict: true
  auto_evaluate_after_train: false
  auto_evaluate_strict: false
  batch_size_by_image_size:
    640x640: $stage2_batch_640
    3840x2160: $stage2_batch_3840
  eval_batch_size_by_image_size:
    640x640: $STAGE2_EVAL_BATCH_640
    3840x2160: $STAGE2_EVAL_BATCH_3840
  normal_fp_loss_weight: 0.02
  normal_fp_topk_ratio: 0.05
  use_hard_normal_replay: true
  stage2_hard_normal_ratio: 0.50
  pos_weight: 1.25
  dice_weight: 1.0
  bce_weight: 1.0
  weight_decay: 2.0e-4
  early_stop_patience: 12
  save_dir: $(run_save_dir "$run_name" "$seed")/stage2
EOF
}

run_stage1() {
  local seed="$1"
  local config_path stage_dir best_file
  config_path="$(stage1_config_path "$seed")"
  stage_dir="$PROJECT_DIR/$(stage1_save_dir "$seed")"
  best_file="$PROJECT_DIR/$(stage1_checkpoint "$seed")"
  write_stage1_config "$seed"

  if [[ -f "$best_file" ]]; then
    log "skip  stage1_s${seed} | checkpoint exists"
    return
  fi
  autotune_stage1_config "$config_path" "stage1_s${seed}" "$PROBE_STAGE1_CANDIDATES"
  archive_incomplete_stage_dir "$stage_dir" "$best_file"
  run_logged "stage1_s${seed}" "training" "stage1_s${seed}" "$seed" "stage1" "regular" \
    run_train scripts/train_stage1.py --config "$config_path"
}

run_stage2_suite() {
  local run_name="$1"
  local seed="$2"
  local train_script="$3"
  local val_script="$4"
  local holdout_script="$5"
  local batch_desc="$6"
  local config_path stage_dir best_file val_file holdout_file

  config_path="$(run_config_path "$run_name")"
  stage_dir="$PROJECT_DIR/$(run_save_dir "$run_name" "$seed")/stage2"
  best_file="$stage_dir/best_stage2.pt"
  val_file="$stage_dir/val_metrics.json"
  holdout_file="$stage_dir/holdout/holdout_metrics.json"

  if [[ -f "$best_file" ]]; then
    log "skip  ${run_name}_stage2 | checkpoint exists"
  else
    archive_incomplete_stage_dir "$stage_dir" "$best_file"
    if [[ "$batch_desc" == m16:* ]]; then
      autotune_stage2_config "$config_path" "$run_name" "$PROBE_M16_STAGE2_640_CANDIDATES" "$PROBE_M16_STAGE2_3840_CANDIDATES"
    else
      autotune_stage2_config "$config_path" "$run_name" "$PROBE_STAGE2_640_CANDIDATES" "$PROBE_STAGE2_3840_CANDIDATES"
    fi
    run_logged "${run_name}_stage2" "training" "$run_name" "$seed" "stage2" "$batch_desc" \
      run_train "$train_script" --config "$config_path"
  fi

  if [[ -f "$val_file" ]]; then
    log "skip  ${run_name}_val | metrics exist"
  else
    run_logged "${run_name}_val" "validation" "$run_name" "$seed" "val" "$batch_desc" \
      env CUDA_VISIBLE_DEVICES="$GPU_DEVICES" "$PYTHON_BIN" "$val_script" --config "$config_path"
  fi

  if [[ "$WITH_HOLDOUT" -eq 1 ]]; then
    if [[ -f "$holdout_file" ]]; then
      log "skip  ${run_name}_holdout | metrics exist"
    else
      run_logged "${run_name}_holdout" "holdout" "$run_name" "$seed" "holdout" "$batch_desc" \
        env CUDA_VISIBLE_DEVICES="$GPU_DEVICES" "$PYTHON_BIN" "$holdout_script" --config "$config_path"
    fi
  fi
}

run_m16_suite() {
  local seed="$1"
  local run_name="811_m16_resnet50_skipgate_d4d3d2_s${seed}"
  local config_path stage1_dir stage1_best
  config_path="$(run_config_path "$run_name")"
  stage1_dir="$PROJECT_DIR/$(run_save_dir "$run_name" "$seed")/stage1"
  stage1_best="$stage1_dir/best_stage1.pt"
  write_m16_config "$run_name" "$seed"

  if [[ -f "$stage1_best" ]]; then
    log "skip  ${run_name}_stage1 | checkpoint exists"
  else
    autotune_stage1_config "$config_path" "${run_name}_stage1" "$PROBE_M16_STAGE1_CANDIDATES"
    archive_incomplete_stage_dir "$stage1_dir" "$stage1_best"
    run_logged "${run_name}_stage1" "training" "$run_name" "$seed" "stage1" "m16:${STAGE1_BATCH_BACKBONE}/${STAGE1_REPLAY_BATCH_BACKBONE}" \
      run_train scripts/train_stage1.py --config "$config_path"
  fi

  if [[ "$STAGE1_ONLY" -eq 1 ]]; then
    return
  fi

  run_stage2_suite "$run_name" "$seed" scripts/train_stage2.py scripts/evaluate_val.py scripts/infer_holdout.py \
    "m16:${STAGE2_BATCH_640_BACKBONE}/${STAGE2_BATCH_3840_BACKBONE}"
  write_summary
}

run_prototype_bank() {
  local run_name="$1"
  local seed="$2"
  local config_path bank_file
  config_path="$(run_config_path "$run_name")"
  bank_file="$PROJECT_DIR/$(run_save_dir "$run_name" "$seed")/prototype_bank.pt"
  if [[ -f "$bank_file" ]]; then
    log "skip  ${run_name}_prototype_bank | bank exists"
    return
  fi
  run_logged "${run_name}_prototype_bank" "training" "$run_name" "$seed" "prototype_bank" "regular" \
    env CUDA_VISIBLE_DEVICES="$GPU_DEVICES" "$PYTHON_BIN" scripts/build_stage1_prototype_bank.py --config "$config_path"
}

write_summary() {
  local summary_log="$LOG_DIR/summarize_results.log"
  write_current_task "summary" "" "" "summary" "" "$summary_log"
  if "$PYTHON_BIN" scripts/summarize_experiment_results.py \
    --run-root "$RUN_ROOT_REL" \
    --scope "phase2_multiseed" \
    --baseline-profile "full" > "$summary_log" 2>&1; then
    log "summary updated | log: $summary_log"
  else
    log "warn  summary update failed | log: $summary_log" >&2
    tail -n 80 "$summary_log" >&2 || true
  fi
}

preflight() {
  run_logged "check_environment" "preflight" "" "" "check_environment" "" \
    "$PYTHON_BIN" scripts/check_environment.py --strict

  if [[ -f "$PROJECT_DIR/manifests/samples.csv" && -f "$PROJECT_DIR/manifests/stage1_train_index.csv" ]]; then
    log "skip  prepare_samples/build_patch_index | manifests exist"
  else
    run_logged "prepare_samples" "preflight" "" "" "prepare_samples" "" \
      "$PYTHON_BIN" scripts/prepare_samples.py --dataset-root "$DATASET_ROOT"
    run_logged "build_patch_index" "preflight" "" "" "build_patch_index" "" \
      "$PYTHON_BIN" scripts/build_patch_index.py --config "$CANONICAL_CONFIG"
  fi
}

run_model_seed() {
  local run_id="$1"
  local seed="$2"
  local run_name extra

  case "$run_id" in
    m16)
      run_m16_suite "$seed"
      ;;
    m1)
      run_stage1 "$seed"
      run_name="811_m1_tbn_d1_s${seed}"
      write_stage2_config "$run_name" "$seed" "811_m1_tbn_d1" "tbn_d1" "false" "$(stage1_checkpoint "$seed")" \
        "  transformer_bottleneck_layers: 1
  transformer_bottleneck_heads: 8
  transformer_bottleneck_dropout: 0.1"
      run_stage2_suite "$run_name" "$seed" scripts/train_stage2.py scripts/evaluate_val.py scripts/infer_holdout.py \
        "${STAGE2_BATCH_640}/${STAGE2_BATCH_3840}"
      write_summary
      ;;
    m2)
      run_stage1 "$seed"
      run_name="811_m2_skip_d4_s${seed}"
      write_stage2_config "$run_name" "$seed" "811_m2_skip_d4" "skipgate_d4d3" "false" "$(stage1_checkpoint "$seed")" \
        "  skip_attention_levels: $(yaml_list "d4")
  skip_attention_gamma_init: 0.0"
      run_stage2_suite "$run_name" "$seed" scripts/train_stage2.py scripts/evaluate_val.py scripts/infer_holdout.py \
        "${STAGE2_BATCH_640}/${STAGE2_BATCH_3840}"
      write_summary
      ;;
    m3)
      run_stage1 "$seed"
      run_name="811_m3_skip_d3_s${seed}"
      write_stage2_config "$run_name" "$seed" "811_m3_skip_d3" "skipgate_d4d3" "false" "$(stage1_checkpoint "$seed")" \
        "  skip_attention_levels: $(yaml_list "d3")
  skip_attention_gamma_init: 0.0"
      run_stage2_suite "$run_name" "$seed" scripts/train_stage2.py scripts/evaluate_val.py scripts/infer_holdout.py \
        "${STAGE2_BATCH_640}/${STAGE2_BATCH_3840}"
      write_summary
      ;;
    m4)
      run_stage1 "$seed"
      run_name="811_m4_skip_d4d3_s${seed}"
      write_stage2_config "$run_name" "$seed" "811_m4_skip_d4d3" "skipgate_d4d3" "false" "$(stage1_checkpoint "$seed")" \
        "  skip_attention_levels: $(yaml_list "d4,d3")
  skip_attention_gamma_init: 0.0"
      run_stage2_suite "$run_name" "$seed" scripts/train_stage2.py scripts/evaluate_val.py scripts/infer_holdout.py \
        "${STAGE2_BATCH_640}/${STAGE2_BATCH_3840}"
      write_summary
      ;;
    m5)
      run_stage1 "$seed"
      run_name="811_m5_selfattn_d4d3_s${seed}"
      write_stage2_config "$run_name" "$seed" "811_m5_selfattn_d4d3" "selfattn_d4d3" "false" "$(stage1_checkpoint "$seed")" \
        "  self_attention_levels: [\"d4\", \"d3\"]
  self_attention_heads: 4
  self_attention_dropout: 0.1
  self_attention_sr_ratios:
    d4: 2
    d3: 4
  self_attention_gamma_init: 0.0"
      run_stage2_suite "$run_name" "$seed" scripts/train_stage2.py scripts/evaluate_val.py scripts/infer_holdout.py \
        "${STAGE2_BATCH_640}/${STAGE2_BATCH_3840}"
      write_summary
      ;;
    m6)
      run_stage1 "$seed"
      run_name="811_m6_hnproto_s${seed}"
      write_stage2_config "$run_name" "$seed" "811_m6_hnproto" "tbn_d1_hnproto" "false" "$(stage1_checkpoint "$seed")" \
        "  transformer_bottleneck_layers: 1
  transformer_bottleneck_heads: 8
  transformer_bottleneck_dropout: 0.1
  prototype_bank_path: $(run_save_dir "$run_name" "$seed")/prototype_bank.pt
  prototype_attention_heads: 8
  prototype_attention_dropout: 0.1
  prototype_pos_max: 128
  prototype_neg_max: 128
  prototype_l2_normalize: true
  prototype_batch_size: 64"
      run_prototype_bank "$run_name" "$seed"
      run_stage2_suite "$run_name" "$seed" scripts/train_stage2.py scripts/evaluate_val.py scripts/infer_holdout.py \
        "${STAGE2_BATCH_640}/${STAGE2_BATCH_3840}"
      write_summary
      ;;
    m7)
      run_stage1 "$seed"
      run_name="811_m7_skipgate_d4d3d2_s${seed}"
      write_stage2_config "$run_name" "$seed" "811_m7_skipgate_d4d3d2" "skipgate_d4d3d2" "false" "$(stage1_checkpoint "$seed")" \
        "  skip_attention_levels: [\"d4\", \"d3\", \"d2\"]
  skip_attention_gamma_init: 0.0"
      run_stage2_suite "$run_name" "$seed" scripts/train_stage2.py scripts/evaluate_val.py scripts/infer_holdout.py \
        "${STAGE2_BATCH_640}/${STAGE2_BATCH_3840}"
      write_summary
      ;;
    m8)
      run_stage1 "$seed"
      run_name="811_m8_tbn_selfattn_d4d3_s${seed}"
      extra="  transformer_bottleneck_layers: 1
  transformer_bottleneck_heads: 8
  transformer_bottleneck_dropout: 0.1
  self_attention_levels: [\"d4\", \"d3\"]
  self_attention_heads: 4
  self_attention_dropout: 0.1
  self_attention_sr_ratios:
    d4: 2
    d3: 4
  self_attention_gamma_init: 0.0"
      write_stage2_config "$run_name" "$seed" "811_m8_tbn_selfattn_d4d3" "tbn_d1_selfattn_d4d3" "false" "$(stage1_checkpoint "$seed")" "$extra"
      run_stage2_suite "$run_name" "$seed" scripts/train_stage2.py scripts/evaluate_val.py scripts/infer_holdout.py \
        "${STAGE2_BATCH_640}/${STAGE2_BATCH_3840}"
      write_summary
      ;;
    m9)
      run_stage1 "$seed"
      run_name="811_m9_tbn_skipgate_d4d3_s${seed}"
      extra="  transformer_bottleneck_layers: 1
  transformer_bottleneck_heads: 8
  transformer_bottleneck_dropout: 0.1
  skip_attention_levels: [\"d4\", \"d3\"]
  skip_attention_gamma_init: 0.0"
      write_stage2_config "$run_name" "$seed" "811_m9_tbn_skipgate_d4d3" "tbn_d1_skipgate_d4d3" "false" "$(stage1_checkpoint "$seed")" "$extra"
      run_stage2_suite "$run_name" "$seed" scripts/train_stage2.py scripts/evaluate_val.py scripts/infer_holdout.py \
        "${STAGE2_BATCH_640}/${STAGE2_BATCH_3840}"
      write_summary
      ;;
    m10)
      run_stage1 "$seed"
      run_name="811_m10_skipxattn_d4d3d2_s${seed}"
      write_stage2_config "$run_name" "$seed" "811_m10_skipxattn_d4d3d2" "skipxattn_d4d3d2" "false" "$(stage1_checkpoint "$seed")" \
        "  skip_cross_attention_levels: [\"d4\", \"d3\", \"d2\"]
  skip_cross_attention_heads: 4
  skip_cross_attention_dropout: 0.1
  skip_cross_attention_query_sr_ratios:
    d4: 2
    d3: 4
    d2: 8
  skip_cross_attention_kv_sr_ratios:
    d4: 1
    d3: 2
    d2: 4
  skip_cross_attention_gamma_init: 0.0"
      run_stage2_suite "$run_name" "$seed" scripts/train_stage2.py scripts/evaluate_val.py scripts/infer_holdout.py \
        "${STAGE2_BATCH_640}/${STAGE2_BATCH_3840}"
      write_summary
      ;;
    m11)
      run_stage1 "$seed"
      run_name="811_m11_skipxattn_d4d3_s${seed}"
      write_stage2_config "$run_name" "$seed" "811_m11_skipxattn_d4d3" "skipxattn_d4d3" "false" "$(stage1_checkpoint "$seed")" \
        "  skip_cross_attention_levels: [\"d4\", \"d3\"]
  skip_cross_attention_heads: 4
  skip_cross_attention_dropout: 0.1
  skip_cross_attention_query_sr_ratios:
    d4: 2
    d3: 4
  skip_cross_attention_kv_sr_ratios:
    d4: 1
    d3: 2
  skip_cross_attention_gamma_init: 0.0"
      run_stage2_suite "$run_name" "$seed" scripts/train_stage2.py scripts/evaluate_val.py scripts/infer_holdout.py \
        "${STAGE2_BATCH_640}/${STAGE2_BATCH_3840}"
      write_summary
      ;;
    m12)
      run_stage1 "$seed"
      run_name="811_m12_skipgate_context_d4d3d2_s${seed}"
      write_stage2_config "$run_name" "$seed" "811_m12_skipgate_context_d4d3d2" "skipgate_context_d4d3d2" "false" "$(stage1_checkpoint "$seed")" \
        "  skip_attention_levels: [\"d4\", \"d3\", \"d2\"]
  skip_attention_gamma_init: 0.0
  context_rates: [1, 2, 4, 8]
  context_branch_channels: 128
  context_dropout: 0.10
  context_gamma_init: 0.0
  weight_decay: 1.0e-4
  early_stop_patience: 12"
      run_stage2_suite "$run_name" "$seed" scripts/train_stage2.py scripts/evaluate_val.py scripts/infer_holdout.py \
        "${STAGE2_BATCH_640}/${STAGE2_BATCH_3840}"
      write_summary
      ;;
    m13)
      run_stage1 "$seed"
      run_name="811_m13_skipgate_context_aux_d4d3d2_s${seed}"
      write_stage2_config "$run_name" "$seed" "811_m13_skipgate_context_aux_d4d3d2" "skipgate_context_aux_d4d3d2" "false" "$(stage1_checkpoint "$seed")" \
        "  skip_attention_levels: [\"d4\", \"d3\", \"d2\"]
  skip_attention_gamma_init: 0.0
  context_rates: [1, 2, 4, 8]
  context_branch_channels: 128
  context_dropout: 0.20
  context_gamma_init: 0.0
  deep_supervision_enable: true
  boundary_aux_enable: true
  deep_supervision_weight: 0.20
  deep_supervision_decay: 0.5
  boundary_aux_weight: 0.05
  weight_decay: 2.0e-4
  early_stop_patience: 12"
      run_stage2_suite "$run_name" "$seed" scripts/train_stage2.py scripts/evaluate_val.py scripts/infer_holdout.py \
        "${STAGE2_BATCH_640}/${STAGE2_BATCH_3840}"
      write_summary
      ;;
    m14)
      run_stage1 "$seed"
      run_name="811_m14_skipgate_aux_d4d3d2_s${seed}"
      write_stage2_config "$run_name" "$seed" "811_m14_skipgate_aux_d4d3d2" "skipgate_aux_d4d3d2" "false" "$(stage1_checkpoint "$seed")" \
        "  skip_attention_levels: [\"d4\", \"d3\", \"d2\"]
  skip_attention_gamma_init: 0.0
  deep_supervision_enable: true
  boundary_aux_enable: false
  deep_supervision_weight: 0.20
  deep_supervision_decay: 0.5
  boundary_aux_weight: 0.0
  weight_decay: 1.0e-4
  early_stop_patience: 14"
      run_stage2_suite "$run_name" "$seed" scripts/train_stage2.py scripts/evaluate_val.py scripts/infer_holdout.py \
        "${STAGE2_BATCH_640}/${STAGE2_BATCH_3840}"
      write_summary
      ;;
    m15)
      run_stage1 "$seed"
      run_name="811_m15_skipgate_aux_boundary_d4d3d2_s${seed}"
      write_stage2_config "$run_name" "$seed" "811_m15_skipgate_aux_boundary_d4d3d2" "skipgate_aux_d4d3d2" "false" "$(stage1_checkpoint "$seed")" \
        "  skip_attention_levels: [\"d4\", \"d3\", \"d2\"]
  skip_attention_gamma_init: 0.0
  deep_supervision_enable: true
  boundary_aux_enable: true
  deep_supervision_weight: 0.20
  deep_supervision_decay: 0.5
  boundary_aux_weight: 0.05
  weight_decay: 2.0e-4
  early_stop_patience: 12"
      run_stage2_suite "$run_name" "$seed" scripts/train_stage2.py scripts/evaluate_val.py scripts/infer_holdout.py \
        "${STAGE2_BATCH_640}/${STAGE2_BATCH_3840}"
      write_summary
      ;;
    *)
      echo "Unsupported run id: $run_id" >&2
      exit 2
      ;;
  esac
}

log "Project: $PROJECT_DIR"
log "Dataset: $DATASET_ROOT"
log "Run root: $RUN_ROOT_REL"
log "GPUs: $GPU_DEVICES"
log "Seeds: ${SEED_LIST[*]}"
log "Runs: ${RUN_LIST[*]}"

start_live_gpu_monitor
preflight

if [[ "$STAGE1_ONLY" -eq 1 ]]; then
  seed=""
  for seed in "${SEED_LIST[@]}"; do
    log "stage1-only queue item: m16 seed ${seed}"
    run_m16_suite "$seed"

    log "stage1-only queue item: shared regular stage1 seed ${seed}"
    run_stage1 "$seed"
  done

  write_current_task "completed" "" "" "" "" ""
  log "Stage1-only multi-seed queue finished."
  exit 0
fi

run_id=""
seed=""
for run_id in "${RUN_LIST[@]}"; do
  run_id="$(echo "$run_id" | xargs)"
  [[ -z "$run_id" ]] && continue
  for seed in "${SEED_LIST[@]}"; do
    log "queue item: ${run_id} seed ${seed}"
    run_model_seed "$run_id" "$seed"
  done
done

write_current_task "completed" "" "" "" "" ""
write_summary
log "M1-M16 multi-seed queue finished."
