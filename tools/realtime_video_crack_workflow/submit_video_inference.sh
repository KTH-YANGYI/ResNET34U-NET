#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Submit one Alvis Slurm GPU job for server-side M16 video crack inference.

Required:
  --video PATH              Input video on the Alvis filesystem.

Common:
  --run-name NAME           Output run name under outputs/video_inference/.
  --mm-per-px VALUE         Physical scale in millimetres per pixel.
  --px-per-mm VALUE         Alternative scale in pixels per millimetre.
  --max-side VALUE          Max inference side, default 1280. Use 0 for original size.
  --preview-every VALUE     Write latest_overlay.jpg every N processed frames, default 10.
  --frame-limit VALUE       Optional smoke-test limit, e.g. 50.
  --alarm-length-mm VALUE   Alarm when max per-component crack length exceeds this value, default 5.0.
  --label-font-size VALUE   Overlay text font size. 0 means auto-size.
  --label-scale VALUE       Overlay auto font scale multiplier, default 1.0.
  --save-masks              Also save per-frame binary masks.

Slurm:
  --gres VALUE              GPU request, default gpu:1.
  --time VALUE              Wall time, default 02:00:00.
  --cpus-per-task VALUE     CPU cores, default 8.
  --mem VALUE               Optional memory request. Default is unset because Alvis rejects direct --mem.
  --partition VALUE         Partition, default alvis.
  --account VALUE           Slurm allocation (or set ACCOUNT/NAISS_ACCOUNT).
  --dry-run                 Write the job script and print sbatch command only.

Extra Python args supported:
  --config, --checkpoint, --threshold, --min-area, --frame-stride,
  --progress-every, --device, --overlay-alpha, --alarm-length-mm,
  --label-font-size, --label-scale, --no-save-video
USAGE
}

ACCOUNT="${ACCOUNT:-${NAISS_ACCOUNT:-}}"
PARTITION="${PARTITION:-alvis}"
GPU_GRES="${GPU_GRES:-gpu:1}"
CPUS_PER_TASK="${CPUS_PER_TASK:-8}"
MEMORY="${MEMORY:-}"
TIME_LIMIT="${TIME_LIMIT:-02:00:00}"
OUTPUT_ROOT="outputs/video_inference"
RUN_NAME=""
VIDEO=""
DRY_RUN=0
PY_ARGS=()

need_value() {
  local name="$1"
  local value="${2:-}"
  if [[ -z "$value" ]]; then
    echo "Missing value for ${name}" >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --help|-h)
      usage
      exit 0
      ;;
    --video)
      need_value "$1" "${2:-}"
      VIDEO="$2"
      PY_ARGS+=("$1" "$2")
      shift 2
      ;;
    --run-name)
      need_value "$1" "${2:-}"
      RUN_NAME="$2"
      shift 2
      ;;
    --output-root)
      need_value "$1" "${2:-}"
      OUTPUT_ROOT="$2"
      shift 2
      ;;
    --gres)
      need_value "$1" "${2:-}"
      GPU_GRES="$2"
      shift 2
      ;;
    --time)
      need_value "$1" "${2:-}"
      TIME_LIMIT="$2"
      shift 2
      ;;
    --cpus-per-task)
      need_value "$1" "${2:-}"
      CPUS_PER_TASK="$2"
      shift 2
      ;;
    --mem)
      need_value "$1" "${2:-}"
      MEMORY="$2"
      shift 2
      ;;
    --partition)
      need_value "$1" "${2:-}"
      PARTITION="$2"
      shift 2
      ;;
    --account|-A)
      need_value "$1" "${2:-}"
      ACCOUNT="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --mm-per-px|--px-per-mm|--max-side|--preview-every|--frame-limit|--config|--checkpoint|--threshold|--min-area|--frame-stride|--progress-every|--device|--overlay-alpha|--alarm-length-mm|--label-font-size|--label-scale)
      need_value "$1" "${2:-}"
      PY_ARGS+=("$1" "$2")
      shift 2
      ;;
    --save-masks|--no-save-video)
      PY_ARGS+=("$1")
      shift
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "$VIDEO" ]]; then
  echo "--video is required" >&2
  usage >&2
  exit 2
fi

if [[ -z "$ACCOUNT" ]]; then
  echo "Set --account, ACCOUNT, or NAISS_ACCOUNT to the Slurm allocation name" >&2
  exit 2
fi

if [[ -z "$RUN_NAME" ]]; then
  video_base="$(basename "$VIDEO")"
  video_stem="${video_base%.*}"
  RUN_NAME="${video_stem}_$(date +%Y%m%d_%H%M%S)"
fi

OUTPUT_DIR="${OUTPUT_ROOT%/}/${RUN_NAME}"
JOB_NAME_RAW="video_crack_${RUN_NAME}"
JOB_NAME="${JOB_NAME_RAW//[^A-Za-z0-9_.-]/_}"
mkdir -p outputs/slurm "$OUTPUT_DIR"

JOB_SCRIPT="${OUTPUT_DIR}/run_slurm.sh"
{
  printf '#!/usr/bin/env bash\n'
  printf 'set -euo pipefail\n'
  printf 'cd %q\n' "$(pwd)"
  printf 'module purge\n'
  printf 'module load PyTorch-bundle\n'
  printf 'if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then\n'
  printf '  module load FFmpeg/7.1.2-GCCcore-14.3.0\n'
  printf 'fi\n'
  printf 'export PYTHONUNBUFFERED=1\n'
  printf 'python tools/realtime_video_crack_workflow/run_video_inference.py'
  for arg in "${PY_ARGS[@]}"; do
    printf ' %q' "$arg"
  done
  printf ' --output-dir %q\n' "$OUTPUT_DIR"
} > "$JOB_SCRIPT"
chmod +x "$JOB_SCRIPT"

SBATCH_CMD=(
  sbatch
  -A "$ACCOUNT"
  --partition="$PARTITION"
  --nodes=1
  --ntasks=1
  --cpus-per-task="$CPUS_PER_TASK"
  --time="$TIME_LIMIT"
  --gres="$GPU_GRES"
  --job-name="$JOB_NAME"
  --output="outputs/slurm/${JOB_NAME}_%j.out"
  --error="outputs/slurm/${JOB_NAME}_%j.err"
  "$JOB_SCRIPT"
)

if [[ -n "$MEMORY" ]]; then
  SBATCH_CMD=("${SBATCH_CMD[@]:0:8}" --mem="$MEMORY" "${SBATCH_CMD[@]:8}")
fi

echo "Output directory: $OUTPUT_DIR"
echo "Job script: $JOB_SCRIPT"
printf 'Command:'
for arg in "${SBATCH_CMD[@]}"; do
  printf ' %q' "$arg"
done
printf '\n'

if [[ "$DRY_RUN" == "1" ]]; then
  echo "Dry run only; not submitting."
  exit 0
fi

"${SBATCH_CMD[@]}"
