#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$PWD}"
PLAN_ROOT="${PLAN_ROOT:-outputs/experiments/811_fixed_split}"
RUN_ROOT_REL="${RUN_ROOT_REL:-$PLAN_ROOT/phase2_architecture_full_single_seed}"
SEED="${SEED:-20260515}"
GPU_DEVICES="${CUDA_GPUS:-0,1,2,3}"
PYTHON_BIN="${PYTHON_BIN:-python}"
WITH_HOLDOUT="${WITH_HOLDOUT:-1}"
PRECHECK_REQUIRED="${PRECHECK_REQUIRED:-1}"

STAGE1_BATCH_BACKBONE="${STAGE1_BATCH_BACKBONE:-128}"
STAGE1_REPLAY_BATCH_BACKBONE="${STAGE1_REPLAY_BATCH_BACKBONE:-32}"
STAGE2_BATCH_640_BACKBONE="${STAGE2_BATCH_640_BACKBONE:-160}"
STAGE2_BATCH_3840_BACKBONE="${STAGE2_BATCH_3840_BACKBONE:-8}"
STAGE2_EVAL_BATCH_640="${STAGE2_EVAL_BATCH_640:-80}"
STAGE2_EVAL_BATCH_3840="${STAGE2_EVAL_BATCH_3840:-1}"
BATCH_RETRY_ENABLE="${BATCH_RETRY_ENABLE:-1}"
STAGE1_BATCH_RETRY_PROFILES="${STAGE1_BATCH_RETRY_PROFILES:-192:48,128:32}"
STAGE2_BATCH_RETRY_PROFILES="${STAGE2_BATCH_RETRY_PROFILES:-200:10,160:8}"
NEXT_ROUND_RUNS="${NEXT_ROUND_RUNS:-m18,m19,m20,m21}"

CANONICAL_CONFIG="$PROJECT_DIR/configs/canonical_baseline.yaml"
CONFIG_DIR="$PROJECT_DIR/$RUN_ROOT_REL/configs"
LOG_DIR="$PROJECT_DIR/$RUN_ROOT_REL/logs"

cd "$PROJECT_DIR"
mkdir -p "$CONFIG_DIR" "$LOG_DIR"

run_logged() {
  run_logged_status "$@" || exit "$?"
}

run_logged_status() {
  local name="$1"
  shift

  local log_path="$LOG_DIR/${name}.log"
  local monitor_path="$LOG_DIR/${name}_gpu.csv"
  local monitor_pid=""

  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=timestamp,index,name,memory.used,memory.total,utilization.gpu \
      --format=csv,noheader,nounits -l 30 > "$monitor_path" 2>/dev/null &
    monitor_pid="$!"
  fi

  echo "[$(date '+%F %T')] start ${name}"
  if "$@" > "$log_path" 2>&1; then
    if [[ -n "$monitor_pid" ]]; then
      kill "$monitor_pid" 2>/dev/null || true
      wait "$monitor_pid" 2>/dev/null || true
    fi
    echo "[$(date '+%F %T')] done  ${name} | log: ${log_path}"
  else
    local status="$?"
    if [[ -n "$monitor_pid" ]]; then
      kill "$monitor_pid" 2>/dev/null || true
      wait "$monitor_pid" 2>/dev/null || true
    fi
    echo "[$(date '+%F %T')] fail  ${name} | log: ${log_path}" >&2
    tail -n 120 "$log_path" >&2 || true
    return "$status"
  fi
}

log_has_oom() {
  local log_path="$1"
  [[ -f "$log_path" ]] || return 1
  grep -Eiq \
    'CUDA out of memory|out of memory|OOM|CUBLAS_STATUS_ALLOC_FAILED|RuntimeError: CUDA|NCCL.*abort' \
    "$log_path"
}

append_profile() {
  local profiles_var="$1"
  local profile="$2"
  local current
  current="${!profiles_var}"
  if [[ ",${current}," != *",${profile},"* ]]; then
    printf -v "$profiles_var" '%s,%s' "$current" "$profile"
  fi
}

archive_incomplete_stage_dir() {
  local run_name="$1"
  local stage_name="$2"
  local reason="$3"
  local stage_dir="$PROJECT_DIR/$RUN_ROOT_REL/$run_name/$stage_name"

  [[ -d "$stage_dir" ]] || return 0
  if [[ -f "$stage_dir/best_${stage_name}.pt" || -f "$stage_dir/val_metrics.json" ]]; then
    echo "[$(date '+%F %T')] keep  ${run_name}_${stage_name} | good artifact exists"
    return 0
  fi
  if ! find "$stage_dir" -mindepth 1 -print -quit | grep -q .; then
    return 0
  fi

  local archive_dir="${stage_dir}_${reason}_$(date +%Y%m%d_%H%M%S)"
  mv "$stage_dir" "$archive_dir"
  echo "[$(date '+%F %T')] archive incomplete ${run_name}_${stage_name} -> ${archive_dir}"
}

update_config_batch_sizes() {
  local config_path="$1"
  local section="$2"
  local batch_640="$3"
  local batch_3840="$4"
  local replay_batch="${5:-}"

  "$PYTHON_BIN" - "$config_path" "$section" "$batch_640" "$batch_3840" "$replay_batch" <<'PY'
import sys
from pathlib import Path

import yaml

path = Path(sys.argv[1])
section = sys.argv[2]
batch_640 = int(sys.argv[3])
batch_3840 = int(sys.argv[4])
replay_batch = sys.argv[5]

data = yaml.safe_load(path.read_text(encoding="utf-8"))
if section == "stage1":
    data.setdefault("stage1", {})["batch_size"] = batch_640
    if replay_batch:
        data["stage1"]["stage1_replay_batch_size"] = int(replay_batch)
elif section == "stage2":
    batches = data.setdefault("stage2", {}).setdefault("batch_size_by_image_size", {})
    batches["640x640"] = batch_640
    batches["3840x2160"] = batch_3840
else:
    raise SystemExit(f"unknown batch section: {section}")

path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
PY
}

gpu_count() {
  local ids="$1"
  if [[ -z "$ids" ]]; then
    echo 0
    return
  fi
  awk -F',' '{print NF}' <<< "$ids"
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

write_next_config() {
  local run_name="$1"
  local model_name="$2"
  local model_variant="$3"
  local train_post_search="$4"
  local target_fpr="$5"
  local lambda_fpr="$6"
  local normal_fp_loss="$7"
  local normal_fp_topk="$8"
  local pos_weight="$9"
  local weight_decay="${10}"
  local random_normal_k="${11}"
  local hard_normal_ratio="${12}"
  local deep_supervision_enable="${13}"
  local boundary_aux_enable="${14}"
  local deep_supervision_weight="${15}"
  local boundary_aux_weight="${16}"
  local context_dropout="${17}"
  local config_path="$CONFIG_DIR/${run_name}.yaml"

  cat > "$config_path" <<EOF
extends: $CANONICAL_CONFIG
name: $run_name
version: "2026-05-26"
canonical: false

common:
  seed: $SEED

stage1:
  model_name: $model_name
  model_variant: $model_variant
  pretrained: true
  allow_pretrained_fallback: true
  batch_size: $STAGE1_BATCH_BACKBONE
  stage1_replay_batch_size: $STAGE1_REPLAY_BATCH_BACKBONE
  save_dir: $RUN_ROOT_REL/$run_name/stage1
  skip_attention_levels: ["d4", "d3", "d2"]
  skip_attention_gamma_init: 0.0
  context_rates: [1, 2, 4, 8]
  context_branch_channels: 128
  context_dropout: $context_dropout
  context_gamma_init: 0.0
  deep_supervision_enable: $deep_supervision_enable
  boundary_aux_enable: $boundary_aux_enable

stage2:
  model_name: $model_name
  model_variant: $model_variant
  stage1_checkpoint: "$RUN_ROOT_REL/$run_name/stage1/best_stage1.pt"
  stage1_load_strict: true
  auto_evaluate_after_train: false
  auto_evaluate_strict: false
  batch_size_by_image_size:
    640x640: $STAGE2_BATCH_640_BACKBONE
    3840x2160: $STAGE2_BATCH_3840_BACKBONE
  eval_batch_size_by_image_size:
    640x640: $STAGE2_EVAL_BATCH_640
    3840x2160: $STAGE2_EVAL_BATCH_3840
  save_dir: $RUN_ROOT_REL/$run_name/stage2
  skip_attention_levels: ["d4", "d3", "d2"]
  skip_attention_gamma_init: 0.0
  context_rates: [1, 2, 4, 8]
  context_branch_channels: 128
  context_dropout: $context_dropout
  context_gamma_init: 0.0
  deep_supervision_enable: $deep_supervision_enable
  boundary_aux_enable: $boundary_aux_enable
  deep_supervision_weight: $deep_supervision_weight
  deep_supervision_decay: 0.5
  boundary_aux_weight: $boundary_aux_weight
  boundary_width: 3
  train_eval_postprocess_search: $train_post_search
  target_normal_fpr: $target_fpr
  lambda_fpr_penalty: $lambda_fpr
  normal_fp_loss_weight: $normal_fp_loss
  normal_fp_topk_ratio: $normal_fp_topk
  pos_weight: $pos_weight
  weight_decay: $weight_decay
  random_normal_k_factor: $random_normal_k
  stage2_hard_normal_ratio: $hard_normal_ratio
  hard_normal_max_repeats_per_epoch: 2
  threshold_grid_start: 0.10
  threshold_grid_end: 0.95
  threshold_grid_step: 0.02
  min_area_grid: [0, 8, 16, 24, 32, 48, 64, 96]
  eval_threshold_grid_step: 0.02
  eval_min_area_grid: [0, 8, 16, 24, 32, 48, 64, 96]
  early_stop_patience: 12
EOF
}

summarize_results() {
  local summary_log="$LOG_DIR/summarize_results_next_round.log"
  if "$PYTHON_BIN" scripts/summarize_experiment_results.py \
    --run-root "$RUN_ROOT_REL" \
    --scope phase2_single \
    --baseline-profile full > "$summary_log" 2>&1; then
    echo "[$(date '+%F %T')] summary updated | log: ${summary_log}"
  else
    echo "[$(date '+%F %T')] warn  summary update failed | log: ${summary_log}" >&2
    tail -n 80 "$summary_log" >&2 || true
  fi

  local overfit_log="$LOG_DIR/analyze_overfit_next_round.log"
  if "$PYTHON_BIN" scripts/analyze_stage2_overfit.py --run-root "$RUN_ROOT_REL" > "$overfit_log" 2>&1; then
    echo "[$(date '+%F %T')] overfit summary updated | log: ${overfit_log}"
  else
    echo "[$(date '+%F %T')] warn  overfit update failed | log: ${overfit_log}" >&2
    tail -n 80 "$overfit_log" >&2 || true
  fi

  local decision_log="$LOG_DIR/check_innovation_queue_next_round.log"
  if "$PYTHON_BIN" scripts/check_innovation_queue.py --run-root "$RUN_ROOT_REL" --write > "$decision_log" 2>&1; then
    echo "[$(date '+%F %T')] innovation decision updated | log: ${decision_log}"
  else
    echo "[$(date '+%F %T')] warn  innovation decision failed | log: ${decision_log}" >&2
    tail -n 80 "$decision_log" >&2 || true
  fi
}

target_reached() {
  set +e
  "$PYTHON_BIN" - "$RUN_ROOT_REL/innovation_target_decision.json" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
if not path.exists():
    raise SystemExit(1)
decision = json.loads(path.read_text(encoding="utf-8"))
raise SystemExit(0 if decision.get("target_reached") else 1)
PY
}

preflight_decision() {
  local preflight_log="$LOG_DIR/preflight_next_round_m18_m21.log"

  {
    echo "[$(date '+%F %T')] preflight started."
    "$PYTHON_BIN" scripts/analyze_stage2_overfit.py --run-root "$RUN_ROOT_REL"
    "$PYTHON_BIN" scripts/check_innovation_queue.py --run-root "$RUN_ROOT_REL" --write
  } > "$preflight_log" 2>&1 || {
    echo "[$(date '+%F %T')] fail  preflight | log: ${preflight_log}" >&2
    tail -n 120 "$preflight_log" >&2 || true
    exit 1
  }

  "$PYTHON_BIN" - "$RUN_ROOT_REL/innovation_target_decision.json" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
decision = json.loads(path.read_text(encoding="utf-8"))

if decision.get("target_reached"):
    print("preflight: target already reached; no M18-M21 launch needed.")
    raise SystemExit(10)

if not decision.get("first_wave_complete") or not decision.get("second_wave_complete"):
    print("preflight: M12-M17 are not complete; refusing to launch M18-M21.")
    raise SystemExit(2)

next_action = decision.get("next_action")
allowed = {
    "design_next_round_or_request_more_gpu_time",
    "wait_for_next_round",
}
if next_action not in allowed:
    print(f"preflight: next_action={next_action!r} is not allowed for M18-M21 launch.")
    raise SystemExit(3)

print(f"preflight: ok, next_action={next_action}")
PY
  local status="$?"
  set -e
  if [[ "$status" -eq 10 ]]; then
    exit 0
  fi
  if [[ "$status" -ne 0 ]]; then
    exit "$status"
  fi
}

run_stage1_with_batch_retry() {
  local run_name="$1"
  local config_path="$2"
  local profiles="${STAGE1_BATCH_BACKBONE}:${STAGE1_REPLAY_BATCH_BACKBONE}"

  if [[ "$BATCH_RETRY_ENABLE" -eq 1 ]]; then
    local retry_profile
    IFS=',' read -r -a retry_profiles <<< "$STAGE1_BATCH_RETRY_PROFILES"
    for retry_profile in "${retry_profiles[@]}"; do
      [[ -n "$retry_profile" ]] || continue
      append_profile profiles "$retry_profile"
    done
  fi

  IFS=',' read -r -a batch_profiles <<< "$profiles"
  local attempt=0
  local total="${#batch_profiles[@]}"
  local last_status=0

  for profile in "${batch_profiles[@]}"; do
    attempt=$((attempt + 1))
    local batch_size="${profile%%:*}"
    local replay_batch="${profile##*:}"
    local log_name="${run_name}_stage1"
    if [[ "$attempt" -gt 1 ]]; then
      log_name="${run_name}_stage1_retry${attempt}_b${batch_size}_r${replay_batch}"
    fi

    update_config_batch_sizes "$config_path" "stage1" "$batch_size" 0 "$replay_batch"
    echo "[$(date '+%F %T')] stage1 attempt ${attempt}/${total} for ${run_name} | batch=${batch_size}, replay=${replay_batch}"

    if run_logged_status "$log_name" run_train scripts/train_stage1.py --config "$config_path"; then
      return 0
    fi

    last_status="$?"
    local log_path="$LOG_DIR/${log_name}.log"
    if ! log_has_oom "$log_path"; then
      exit "$last_status"
    fi

    echo "[$(date '+%F %T')] OOM detected in ${log_name}; lowering stage1 batch if another profile is available." >&2
    if [[ "$attempt" -lt "$total" ]]; then
      archive_incomplete_stage_dir "$run_name" "stage1" "oom_retry${attempt}"
      continue
    fi
    exit "$last_status"
  done
}

run_stage2_with_batch_retry() {
  local run_name="$1"
  local config_path="$2"
  local profiles="${STAGE2_BATCH_640_BACKBONE}:${STAGE2_BATCH_3840_BACKBONE}"

  if [[ "$BATCH_RETRY_ENABLE" -eq 1 ]]; then
    local retry_profile
    IFS=',' read -r -a retry_profiles <<< "$STAGE2_BATCH_RETRY_PROFILES"
    for retry_profile in "${retry_profiles[@]}"; do
      [[ -n "$retry_profile" ]] || continue
      append_profile profiles "$retry_profile"
    done
  fi

  IFS=',' read -r -a batch_profiles <<< "$profiles"
  local attempt=0
  local total="${#batch_profiles[@]}"
  local last_status=0

  for profile in "${batch_profiles[@]}"; do
    attempt=$((attempt + 1))
    local batch_640="${profile%%:*}"
    local batch_3840="${profile##*:}"
    local log_name="${run_name}_stage2"
    if [[ "$attempt" -gt 1 ]]; then
      log_name="${run_name}_stage2_retry${attempt}_b640_${batch_640}_b3840_${batch_3840}"
    fi

    update_config_batch_sizes "$config_path" "stage2" "$batch_640" "$batch_3840"
    echo "[$(date '+%F %T')] stage2 attempt ${attempt}/${total} for ${run_name} | 640=${batch_640}, 3840=${batch_3840}"

    if run_logged_status "$log_name" run_train scripts/train_stage2.py --config "$config_path"; then
      return 0
    fi

    last_status="$?"
    local log_path="$LOG_DIR/${log_name}.log"
    if ! log_has_oom "$log_path"; then
      exit "$last_status"
    fi

    echo "[$(date '+%F %T')] OOM detected in ${log_name}; lowering stage2 batch if another profile is available." >&2
    if [[ "$attempt" -lt "$total" ]]; then
      archive_incomplete_stage_dir "$run_name" "stage2" "oom_retry${attempt}"
      continue
    fi
    exit "$last_status"
  done
}

run_next_experiment() {
  local run_name="$1"
  local config_path="$CONFIG_DIR/${run_name}.yaml"

  if [[ -f "$PROJECT_DIR/$RUN_ROOT_REL/$run_name/stage1/best_stage1.pt" ]]; then
    echo "[$(date '+%F %T')] skip  ${run_name}_stage1 | checkpoint exists"
  else
    run_stage1_with_batch_retry "$run_name" "$config_path"
  fi

  if [[ -f "$PROJECT_DIR/$RUN_ROOT_REL/$run_name/stage2/best_stage2.pt" ]]; then
    echo "[$(date '+%F %T')] skip  ${run_name}_stage2 | checkpoint exists"
  else
    run_stage2_with_batch_retry "$run_name" "$config_path"
  fi

  if [[ -f "$PROJECT_DIR/$RUN_ROOT_REL/$run_name/stage2/val_metrics.json" ]]; then
    echo "[$(date '+%F %T')] skip  ${run_name}_val | metrics exist"
  else
    run_logged "${run_name}_val" \
      env CUDA_VISIBLE_DEVICES="$GPU_DEVICES" "$PYTHON_BIN" scripts/evaluate_val.py --config "$config_path"
  fi

  if [[ "$WITH_HOLDOUT" -eq 1 ]]; then
    if [[ -f "$PROJECT_DIR/$RUN_ROOT_REL/$run_name/stage2/holdout/holdout_metrics.json" ]]; then
      echo "[$(date '+%F %T')] skip  ${run_name}_holdout | metrics exist"
    else
      run_logged "${run_name}_holdout" \
        env CUDA_VISIBLE_DEVICES="$GPU_DEVICES" "$PYTHON_BIN" scripts/infer_holdout.py --config "$config_path"
    fi
  fi

  summarize_results
  if target_reached; then
    echo "[$(date '+%F %T')] target reached; stopping M18-M21 queue before launching more runs."
    exit 0
  fi
}

should_run_next_round() {
  local key="$1"
  [[ ",${NEXT_ROUND_RUNS}," == *",${key},"* ]]
}

if [[ "$PRECHECK_REQUIRED" -eq 1 ]]; then
  preflight_decision
fi

write_next_config \
  "811_m18_resnet50_postsearch_d4d3d2_s${SEED}" \
  "811_m18_resnet50_postsearch_d4d3d2" \
  "resnet50_skipgate_d4d3d2" \
  "true" \
  "0.15" \
  "1.5" \
  "0.0" \
  "0.10" \
  "12.0" \
  "2.0e-4" \
  "1.0" \
  "0.40" \
  "false" \
  "false" \
  "0.0" \
  "0.0" \
  "0.10"

write_next_config \
  "811_m19_resnet50_fpcal_d4d3d2_s${SEED}" \
  "811_m19_resnet50_fpcal_d4d3d2" \
  "resnet50_skipgate_d4d3d2" \
  "true" \
  "0.10" \
  "2.0" \
  "0.05" \
  "0.02" \
  "10.0" \
  "2.0e-4" \
  "1.5" \
  "0.55" \
  "false" \
  "false" \
  "0.0" \
  "0.0" \
  "0.10"

write_next_config \
  "811_m20_resnet50_context_d4d3d2_s${SEED}" \
  "811_m20_resnet50_context_d4d3d2" \
  "resnet50_skipgate_context_d4d3d2" \
  "true" \
  "0.15" \
  "1.5" \
  "0.02" \
  "0.05" \
  "11.0" \
  "2.0e-4" \
  "1.25" \
  "0.50" \
  "false" \
  "false" \
  "0.0" \
  "0.0" \
  "0.15"

write_next_config \
  "811_m21_resnet50_aux_d4d3d2_s${SEED}" \
  "811_m21_resnet50_aux_d4d3d2" \
  "resnet50_skipgate_aux_d4d3d2" \
  "true" \
  "0.15" \
  "1.5" \
  "0.02" \
  "0.05" \
  "11.0" \
  "2.0e-4" \
  "1.25" \
  "0.50" \
  "true" \
  "true" \
  "0.12" \
  "0.03" \
  "0.10"

if should_run_next_round "m18"; then
  run_next_experiment "811_m18_resnet50_postsearch_d4d3d2_s${SEED}"
fi
if should_run_next_round "m19"; then
  run_next_experiment "811_m19_resnet50_fpcal_d4d3d2_s${SEED}"
fi
if should_run_next_round "m20"; then
  run_next_experiment "811_m20_resnet50_context_d4d3d2_s${SEED}"
fi
if should_run_next_round "m21"; then
  run_next_experiment "811_m21_resnet50_aux_d4d3d2_s${SEED}"
fi

echo "[$(date '+%F %T')] selected next-round experiments finished: ${NEXT_ROUND_RUNS}"
