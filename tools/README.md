# Tools

Standalone utilities live here. Use the canonical paths under `tools/` in new
commands and documentation.

## Local-Only Scale Calibration Package

```text
tools/scale_calibration_tool_m16_selected/
```

Browser tool for manual two-point calibration. It lets the user select two
points, enter a physical length, and compute the pixel-to-physical scale.

The complete package, including its selected image assets, is a local delivery
artifact and is excluded from GitHub. This path may therefore exist in the
handoff workspace but not in a fresh clone.

## Server-Side Video Inference

```text
tools/realtime_video_crack_workflow/
```

Server-side video crack inference workflow. It uses an existing UNet checkpoint
on an Alvis compute node, writes overlay video, per-frame metrics, snapshots,
and alarm outputs.

Main files:

```text
run_video_inference.py
submit_video_inference.sh
README.md
```
