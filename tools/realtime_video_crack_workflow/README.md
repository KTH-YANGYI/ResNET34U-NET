# Server-Side Video Crack Inference Workflow

This folder runs the existing M16 Stage2 best checkpoint on an input video on an
Alvis compute node. It does not run GPU inference on the login node and does not
modify training outputs or M0-M17 checkpoints.

## Files

- `run_video_inference.py`: FFmpeg-pipe video inference, overlay video, per-frame
  geometry CSV, `latest_overlay.jpg`, and optional masks.
- `submit_video_inference.sh`: one-shot Slurm submission wrapper for a single GPU.
- `README.md`: this guide.

## Default Model

The default model is M16:

```text
outputs/experiments/811_fixed_split/phase2_architecture_full_single_seed/configs/811_m16_resnet50_skipgate_d4d3d2_s20260515.yaml
outputs/experiments/811_fixed_split/phase2_architecture_full_single_seed/811_m16_resnet50_skipgate_d4d3d2_s20260515/stage2/best_stage2.pt
```

These defaults refer to existing local/server training artifacts, which are not
stored in Git. In a fresh clone, provide the available paths with `--config`
and `--checkpoint`.

`run_video_inference.py` reads `val_metrics.json` from the M16 Stage2 save
directory for `threshold` and `min_area`; if that file is missing it falls back
to `threshold=0.95` and `min_area=48`.

## Submit On Alvis

Run this from the remote project root:

```bash
cd <REMOTE_PROJECT_ROOT>

bash tools/realtime_video_crack_workflow/submit_video_inference.sh \
  --video /path/to/input.mp4 \
  --run-name demo_m16_video \
  --account <NAISS_PROJECT> \
  --mm-per-px 0.022817
```

The Slurm job loads:

```bash
module purge
module load PyTorch-bundle
module load FFmpeg/7.1.2-GCCcore-14.3.0  # only if PyTorch-bundle did not already provide ffmpeg/ffprobe
```

`PyTorch-bundle` is used because the M16 ResNet50 model needs `torchvision`.
On Alvis, `PyTorch-bundle` may already load a compatible FFmpeg module. The
submission script therefore checks for `ffmpeg` and `ffprobe` first, and only
loads the explicit FFmpeg module if they are missing. Video decode/encode uses
the FFmpeg CLI because Python `cv2` is not available on the server module stack.

## Useful Options

Smoke test the first 50 processed frames:

```bash
bash realtime_video_crack_workflow/submit_video_inference.sh \
  --video /path/to/input.mp4 \
  --run-name smoke_m16_video \
  --mm-per-px 0.022817 \
  --frame-limit 50
```

Use pixels only, with no physical scale:

```bash
bash realtime_video_crack_workflow/submit_video_inference.sh \
  --video /path/to/input.mp4 \
  --run-name px_only_m16_video
```

Run at original video size:

```bash
bash realtime_video_crack_workflow/submit_video_inference.sh \
  --video /path/to/input.mp4 \
  --run-name original_size_m16_video \
  --max-side 0
```

Request a specific GPU type if needed:

```bash
bash realtime_video_crack_workflow/submit_video_inference.sh \
  --video /path/to/input.mp4 \
  --run-name a100fat_video \
  --gres gpu:A100fat:1
```

## Output

Each run writes to:

```text
outputs/video_inference/<run_name>/
  overlay.mp4
  frame_metrics.csv
  alarm_frames.csv
  run_info.json
  latest_overlay.jpg
  latest_alarm.jpg
  progress.log
  run_slurm.sh
  snapshots/
  masks/          # only when --save-masks is used
```

`frame_metrics.csv` contains:

```text
frame_index,time_sec,component_count,total_area_px,total_area_mm2,
total_skeleton_length_px,total_skeleton_length_mm,
max_horizontal_length_px,max_horizontal_length_mm,
max_component_skeleton_length_px,max_component_skeleton_length_mm,
max_component_length_px,max_component_length_mm,
max_width_px,max_width_mm,
alarm,alarm_threshold_mm,alarm_metric_mm,
threshold,min_area,mm_per_px
```

If no scale is passed, all `_mm` columns and `mm_per_px` are left blank.

`alarm_frames.csv` contains only rows where `alarm=1`. The default alarm rule is:

```text
max_component_length_mm > 5.0
```

where `max_component_length` is the per-frame maximum over connected crack
components of `max(centerline skeleton length, horizontal span)`. The overlay
draws a red `ALARM` banner when this threshold is exceeded. Change the threshold
with `--alarm-length-mm`.

Overlay label text is auto-sized from video dimensions. For a larger or smaller
label, pass:

```bash
--label-font-size 52
# or
--label-scale 1.35
```

## Monitoring

Check Slurm:

```bash
squeue -u "$USER" -o '%i %T %j %P %D %R %b %M %l'
```

Follow progress:

```bash
tail -f outputs/video_inference/<run_name>/progress.log
```

Preview the latest processed frame:

```text
outputs/video_inference/<run_name>/latest_overlay.jpg
```

## Pull Results Back To The Mac

```bash
rsync -avz \
  "<ALVIS_USER>@<ALVIS_HOST>:<REMOTE_PROJECT_ROOT>/outputs/video_inference/<run_name>/" \
  "<LOCAL_PROJECT_ROOT>/outputs/video_inference/<run_name>/"
```

## Notes

- The workflow writes outputs while processing, so `latest_overlay.jpg`,
  `progress.log`, and `frame_metrics.csv` can be inspected before completion.
- `--max-side 1280` is the default to keep inference responsive. The predicted
  probability map is resized back to the original video frame before
  thresholding, connected-component filtering, overlay, and geometry measurement.
- Physical dimensions require a scale from manual calibration, for example
  `--mm-per-px 0.022817` or `--px-per-mm 43.827`.
