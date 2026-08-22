#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.datasets import normalize_image_tensor  # noqa: E402
from src.losses import get_primary_logits  # noqa: E402
from src.metrics import probs_to_binary_mask  # noqa: E402
from src.model import build_model_from_config  # noqa: E402
from src.trainer import amp_autocast, load_checkpoint  # noqa: E402
from src.utils import load_stage_config, read_json  # noqa: E402


DEFAULT_CONFIG = Path(
    "outputs/experiments/811_fixed_split/phase2_architecture_full_single_seed/"
    "configs/811_m16_resnet50_skipgate_d4d3d2_s20260515.yaml"
)
DEFAULT_CHECKPOINT = Path(
    "outputs/experiments/811_fixed_split/phase2_architecture_full_single_seed/"
    "811_m16_resnet50_skipgate_d4d3d2_s20260515/stage2/best_stage2.pt"
)
DEFAULT_THRESHOLD = 0.95
DEFAULT_MIN_AREA = 48

CSV_COLUMNS = [
    "frame_index",
    "time_sec",
    "component_count",
    "total_area_px",
    "total_area_mm2",
    "total_skeleton_length_px",
    "total_skeleton_length_mm",
    "max_horizontal_length_px",
    "max_horizontal_length_mm",
    "max_component_skeleton_length_px",
    "max_component_skeleton_length_mm",
    "max_component_length_px",
    "max_component_length_mm",
    "max_width_px",
    "max_width_mm",
    "alarm",
    "alarm_threshold_mm",
    "alarm_metric_mm",
    "threshold",
    "min_area",
    "mm_per_px",
]

ALL_NEIGHBORS = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)
FORWARD_NEIGHBORS = ((0, 1), (1, -1), (1, 0), (1, 1))

try:
    RESAMPLE_BILINEAR = Image.Resampling.BILINEAR
except AttributeError:  # pragma: no cover - old Pillow on clusters
    RESAMPLE_BILINEAR = Image.BILINEAR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run M16 Stage2 crack segmentation on a video through FFmpeg pipes. "
            "Designed for an Alvis compute-node GPU job."
        )
    )
    parser.add_argument("--video", required=True, help="Input video path.")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory. Defaults to outputs/video_inference/<video_stem>_<timestamp>.",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
        help="Stage2 config path. Default is the M16 config.",
    )
    parser.add_argument(
        "--checkpoint",
        default=str(DEFAULT_CHECKPOINT),
        help="Stage2 checkpoint path. Default is the M16 best checkpoint.",
    )
    parser.add_argument("--threshold", type=float, default=None, help="Override postprocess threshold.")
    parser.add_argument("--min-area", type=int, default=None, help="Override connected component min area.")
    parser.add_argument(
        "--mm-per-px",
        type=float,
        default=None,
        help="Physical scale in millimetres per pixel. If omitted, mm columns stay empty.",
    )
    parser.add_argument(
        "--px-per-mm",
        type=float,
        default=None,
        help="Alternative scale in pixels per millimetre.",
    )
    parser.add_argument(
        "--max-side",
        type=int,
        default=1280,
        help="Resize each frame for inference so max(H,W)<=this value. Use 0 for original size.",
    )
    parser.add_argument(
        "--preview-every",
        type=int,
        default=10,
        help="Write latest_overlay.jpg and snapshots every N processed frames.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=10,
        help="Append progress log every N processed frames.",
    )
    parser.add_argument("--frame-limit", type=int, default=0, help="Stop after this many processed frames.")
    parser.add_argument("--frame-stride", type=int, default=1, help="Process every Nth decoded frame.")
    parser.add_argument("--save-masks", action="store_true", help="Save each predicted binary mask as PNG.")
    parser.add_argument("--no-save-video", action="store_true", help="Do not encode overlay.mp4.")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Inference device.")
    parser.add_argument("--overlay-alpha", type=float, default=0.45, help="Red mask alpha in overlay.")
    parser.add_argument(
        "--alarm-length-mm",
        type=float,
        default=5.0,
        help="Raise per-frame alarm when max per-component crack length exceeds this many mm. Default 5.0.",
    )
    parser.add_argument(
        "--label-font-size",
        type=int,
        default=0,
        help="Overlay label font size in pixels. 0 means auto-size from video dimensions.",
    )
    parser.add_argument(
        "--label-scale",
        type=float,
        default=1.0,
        help="Scale multiplier for automatic overlay label size.",
    )
    return parser.parse_args()


def resolve_path(path_text: str | Path) -> Path:
    path = Path(path_text)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def format_float(value: float | int | None, digits: int = 6) -> str:
    if value is None:
        return ""
    value = float(value)
    if not math.isfinite(value):
        return ""
    return f"{value:.{digits}f}"


def ratio_to_float(value: str | None) -> float:
    if not value:
        return 0.0
    text = str(value).strip()
    if "/" in text:
        numerator, denominator = text.split("/", 1)
        denominator_value = float(denominator)
        if denominator_value == 0:
            return 0.0
        return float(numerator) / denominator_value
    return float(text)


def run_json_command(cmd: list[str]) -> dict[str, Any]:
    result = subprocess.run(cmd, check=True, text=True, capture_output=True)
    return json.loads(result.stdout)


def probe_video(video_path: Path) -> dict[str, Any]:
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise RuntimeError("ffprobe not found on PATH. Load the FFmpeg module first.")

    data = run_json_command(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate,r_frame_rate,nb_frames,duration",
            "-of",
            "json",
            str(video_path),
        ]
    )
    streams = data.get("streams", [])
    if not streams:
        raise RuntimeError(f"No video stream found in {video_path}")

    stream = streams[0]
    fps = ratio_to_float(stream.get("avg_frame_rate")) or ratio_to_float(stream.get("r_frame_rate"))
    duration = float(stream["duration"]) if stream.get("duration") not in {None, "N/A"} else None
    frame_count: int | None = None
    if stream.get("nb_frames") not in {None, "N/A"}:
        try:
            frame_count = int(stream["nb_frames"])
        except ValueError:
            frame_count = None
    if frame_count is None and duration and fps:
        frame_count = int(round(duration * fps))

    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": float(fps) if fps else 0.0,
        "duration": duration,
        "frame_count": frame_count,
    }


def build_decode_process(video_path: Path) -> subprocess.Popen[bytes]:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found on PATH. Load the FFmpeg module first.")

    return subprocess.Popen(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-vsync",
            "0",
            "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def build_encode_process(output_path: Path, width: int, height: int, fps: float) -> subprocess.Popen[bytes]:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found on PATH. Load the FFmpeg module first.")

    fps_text = f"{max(fps, 1e-6):.6f}"
    return subprocess.Popen(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            fps_text,
            "-i",
            "-",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(output_path),
        ],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def iter_video_frames(process: subprocess.Popen[bytes], width: int, height: int):
    if process.stdout is None:
        raise RuntimeError("ffmpeg decode stdout is not available")

    frame_size = int(width) * int(height) * 3
    while True:
        raw = process.stdout.read(frame_size)
        if not raw:
            break
        if len(raw) != frame_size:
            raise RuntimeError(f"Truncated raw frame: got {len(raw)} bytes, expected {frame_size}")
        yield np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).copy()


def read_process_stderr(process: subprocess.Popen[bytes]) -> str:
    if process.stderr is None:
        return ""
    try:
        data = process.stderr.read()
    except Exception:
        return ""
    return data.decode("utf-8", errors="replace").strip()


def infer_resize_shape(height: int, width: int, max_side: int) -> tuple[int, int]:
    if int(max_side) <= 0:
        return int(height), int(width)
    longest = max(int(height), int(width))
    if longest <= int(max_side):
        return int(height), int(width)
    scale = float(max_side) / float(longest)
    return max(1, int(round(height * scale))), max(1, int(round(width * scale)))


def image_to_tensor(image: np.ndarray, use_imagenet_normalize: bool) -> torch.Tensor:
    tensor = torch.from_numpy(image.astype(np.float32).transpose(2, 0, 1) / 255.0)
    return normalize_image_tensor(tensor, use_imagenet_normalize=use_imagenet_normalize)


def resize_rgb(image: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    target_h, target_w = target_hw
    if image.shape[0] == target_h and image.shape[1] == target_w:
        return image
    return np.asarray(Image.fromarray(image).resize((target_w, target_h), RESAMPLE_BILINEAR))


def resize_prob_map(prob_map: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    target_h, target_w = target_hw
    if prob_map.shape[0] == target_h and prob_map.shape[1] == target_w:
        return prob_map.astype(np.float32, copy=False)
    image = Image.fromarray(np.clip(prob_map, 0.0, 1.0).astype(np.float32), mode="F")
    resized = image.resize((target_w, target_h), RESAMPLE_BILINEAR)
    return np.asarray(resized, dtype=np.float32)


def build_device(device_text: str) -> torch.device:
    requested = str(device_text).strip().lower()
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false.")
        return torch.device("cuda")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raise ValueError(f"Unsupported device: {device_text}")


def load_postprocess_params(
    cfg: dict[str, Any],
    threshold_override: float | None,
    min_area_override: int | None,
) -> tuple[float, int, str]:
    threshold = threshold_override
    min_area = min_area_override
    source = "cli"

    save_dir = resolve_path(cfg["save_dir"])
    metrics_path = save_dir / "val_metrics.json"
    if (threshold is None or min_area is None) and metrics_path.exists():
        metrics = read_json(metrics_path)
        if threshold is None and metrics.get("threshold") is not None:
            threshold = float(metrics["threshold"])
        if min_area is None and metrics.get("min_area") is not None:
            min_area = int(metrics["min_area"])
        source = str(metrics_path)

    if threshold is None:
        threshold = DEFAULT_THRESHOLD
        source = "default" if source == "cli" else source
    if min_area is None:
        min_area = DEFAULT_MIN_AREA
        source = "default" if source == "cli" else source

    return float(threshold), int(min_area), source


def resolve_scale(mm_per_px: float | None, px_per_mm: float | None) -> float | None:
    if mm_per_px is not None and px_per_mm is not None:
        raise ValueError("Use either --mm-per-px or --px-per-mm, not both.")
    if mm_per_px is not None:
        if mm_per_px <= 0:
            raise ValueError("--mm-per-px must be positive.")
        return float(mm_per_px)
    if px_per_mm is not None:
        if px_per_mm <= 0:
            raise ValueError("--px-per-mm must be positive.")
    return 1.0 / float(px_per_mm)
    return None


def connected_components(mask: np.ndarray, min_area: int) -> list[dict[str, Any]]:
    visited = np.zeros(mask.shape, dtype=bool)
    components: list[dict[str, Any]] = []
    foreground_y, foreground_x = np.nonzero(mask)
    height, width = mask.shape

    for start_y, start_x in zip(foreground_y.tolist(), foreground_x.tolist(), strict=False):
        if visited[start_y, start_x]:
            continue

        queue: deque[tuple[int, int]] = deque([(start_y, start_x)])
        visited[start_y, start_x] = True
        ys: list[int] = []
        xs: list[int] = []

        while queue:
            y, x = queue.popleft()
            ys.append(y)
            xs.append(x)

            for dy, dx in ALL_NEIGHBORS:
                ny = y + dy
                nx = x + dx
                if (
                    0 <= ny < height
                    and 0 <= nx < width
                    and mask[ny, nx]
                    and not visited[ny, nx]
                ):
                    visited[ny, nx] = True
                    queue.append((ny, nx))

        if len(ys) < int(min_area):
            continue

        y_array = np.asarray(ys, dtype=np.int32)
        x_array = np.asarray(xs, dtype=np.int32)
        components.append(
            {
                "ys": y_array,
                "xs": x_array,
                "area": int(y_array.size),
                "bbox": (
                    int(y_array.min()),
                    int(x_array.min()),
                    int(y_array.max()),
                    int(x_array.max()),
                ),
            }
        )

    return components


def zhang_suen_skeleton(mask: np.ndarray) -> np.ndarray:
    skeleton = mask.astype(bool, copy=True)
    if not skeleton.any():
        return skeleton

    changed = True
    while changed:
        changed = False
        for step in (0, 1):
            padded = np.pad(skeleton, 1, mode="constant", constant_values=False)
            p2 = padded[:-2, 1:-1]
            p3 = padded[:-2, 2:]
            p4 = padded[1:-1, 2:]
            p5 = padded[2:, 2:]
            p6 = padded[2:, 1:-1]
            p7 = padded[2:, :-2]
            p8 = padded[1:-1, :-2]
            p9 = padded[:-2, :-2]

            neighbor_count = (
                p2.astype(np.uint8)
                + p3.astype(np.uint8)
                + p4.astype(np.uint8)
                + p5.astype(np.uint8)
                + p6.astype(np.uint8)
                + p7.astype(np.uint8)
                + p8.astype(np.uint8)
                + p9.astype(np.uint8)
            )
            transitions = (
                (~p2 & p3).astype(np.uint8)
                + (~p3 & p4).astype(np.uint8)
                + (~p4 & p5).astype(np.uint8)
                + (~p5 & p6).astype(np.uint8)
                + (~p6 & p7).astype(np.uint8)
                + (~p7 & p8).astype(np.uint8)
                + (~p8 & p9).astype(np.uint8)
                + (~p9 & p2).astype(np.uint8)
            )

            if step == 0:
                removable = (
                    skeleton
                    & (neighbor_count >= 2)
                    & (neighbor_count <= 6)
                    & (transitions == 1)
                    & ~(p2 & p4 & p6)
                    & ~(p4 & p6 & p8)
                )
            else:
                removable = (
                    skeleton
                    & (neighbor_count >= 2)
                    & (neighbor_count <= 6)
                    & (transitions == 1)
                    & ~(p2 & p4 & p8)
                    & ~(p2 & p6 & p8)
                )

            if removable.any():
                skeleton[removable] = False
                changed = True

    return skeleton


def skeleton_length_px(skeleton: np.ndarray) -> float:
    ys, xs = np.nonzero(skeleton)
    if ys.size == 0:
        return 0.0

    height, width = skeleton.shape
    length = 0.0
    for dy, dx in FORWARD_NEIGHBORS:
        ny = ys + dy
        nx = xs + dx
        valid = (ny >= 0) & (ny < height) & (nx >= 0) & (nx < width)
        count = int(np.count_nonzero(skeleton[ny[valid], nx[valid]]))
        length += count * (math.sqrt(2.0) if dy and dx else 1.0)
    return float(length)


def distance_to_background(mask_with_border: np.ndarray, y: int, x: int) -> float:
    height, width = mask_with_border.shape
    radius = 1
    max_radius = max(height, width)

    while radius <= max_radius:
        y0 = max(0, y - radius)
        y1 = min(height, y + radius + 1)
        x0 = max(0, x - radius)
        x1 = min(width, x + radius + 1)
        window = mask_with_border[y0:y1, x0:x1]

        if not bool(window.all()):
            bg_y, bg_x = np.nonzero(~window)
            dy = bg_y + y0 - y
            dx = bg_x + x0 - x
            return float(np.sqrt(np.min(dy * dy + dx * dx)))

        radius *= 2

    return 0.0


def width_values_for_skeleton(
    mask_with_border: np.ndarray,
    skeleton: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ys, xs = np.nonzero(skeleton)
    if ys.size == 0:
        return ys, xs, np.zeros((0,), dtype=np.float32)

    widths = np.empty(ys.size, dtype=np.float32)
    for index, (y, x) in enumerate(zip(ys.tolist(), xs.tolist(), strict=False)):
        widths[index] = 2.0 * distance_to_background(mask_with_border, y, x)
    return ys, xs, widths


def compute_geometry(mask: np.ndarray) -> dict[str, float | int]:
    mask_bool = np.asarray(mask > 0, dtype=bool)
    components = connected_components(mask_bool, min_area=1)
    if not components:
        return {
            "component_count": 0,
            "total_area_px": 0,
            "total_skeleton_length_px": 0.0,
            "max_horizontal_length_px": 0,
            "max_component_skeleton_length_px": 0.0,
            "max_component_length_px": 0.0,
            "max_width_px": 0.0,
        }

    total_area = 0
    total_skeleton_length = 0.0
    max_horizontal = 0
    max_component_skeleton_length = 0.0
    max_width = 0.0

    for component in components:
        ys = component["ys"]
        xs = component["xs"]
        ymin, xmin, ymax, xmax = component["bbox"]
        total_area += int(component["area"])
        max_horizontal = max(max_horizontal, int(xmax - xmin + 1))

        crop = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=bool)
        crop[ys - ymin, xs - xmin] = True
        padded_crop = np.pad(crop, 1, mode="constant", constant_values=False)
        padded_skeleton = zhang_suen_skeleton(padded_crop)
        skeleton_crop = padded_skeleton[1:-1, 1:-1] & crop
        component_skeleton_length = skeleton_length_px(skeleton_crop)
        total_skeleton_length += component_skeleton_length
        max_component_skeleton_length = max(max_component_skeleton_length, component_skeleton_length)

        skeleton_y, skeleton_x, width_values = width_values_for_skeleton(padded_crop, padded_skeleton)
        inside = (
            (skeleton_y > 0)
            & (skeleton_y <= crop.shape[0])
            & (skeleton_x > 0)
            & (skeleton_x <= crop.shape[1])
        )
        if np.any(inside):
            max_width = max(max_width, float(width_values[inside].max()))

    return {
        "component_count": len(components),
        "total_area_px": int(total_area),
        "total_skeleton_length_px": float(total_skeleton_length),
        "max_horizontal_length_px": int(max_horizontal),
        "max_component_skeleton_length_px": float(max_component_skeleton_length),
        "max_component_length_px": float(max(max_component_skeleton_length, max_horizontal)),
        "max_width_px": float(max_width),
    }


def overlay_mask(image: np.ndarray, mask: np.ndarray, alpha: float) -> np.ndarray:
    output = image.astype(np.float32, copy=True)
    mask_bool = mask > 0
    color = np.asarray([255.0, 0.0, 0.0], dtype=np.float32)
    output[mask_bool] = (1.0 - alpha) * output[mask_bool] + alpha * color
    return np.clip(output, 0, 255).astype(np.uint8)


def load_overlay_font(font_size: int) -> ImageFont.ImageFont:
    candidates = [
        "DejaVuSans-Bold.ttf",
        "DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf",
        "/Library/Fonts/Arial.ttf",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=max(8, int(font_size)))
        except Exception:
            continue
    return ImageFont.load_default()


def auto_font_size(image_shape: tuple[int, int, int], requested_size: int, label_scale: float) -> int:
    if int(requested_size) > 0:
        return int(requested_size)
    height, width = image_shape[:2]
    return max(32, int(min(height, width) * 0.038 * max(0.1, float(label_scale))))


def draw_overlay_text(
    image: np.ndarray,
    frame_index: int,
    time_sec: float,
    metrics: dict[str, Any],
    mm_per_px: float | None,
    alarm: bool,
    alarm_threshold_mm: float,
    label_font_size: int,
    label_scale: float,
) -> np.ndarray:
    pil_image = Image.fromarray(image)
    draw = ImageDraw.Draw(pil_image)
    font_size = auto_font_size(image.shape, requested_size=label_font_size, label_scale=label_scale)
    font = load_overlay_font(font_size)
    line_height = int(font_size * 1.28)

    max_length_px = float(metrics["max_component_length_px"])
    max_width_px = float(metrics["max_width_px"])
    if mm_per_px is None:
        length_text = f"{max_length_px:.1f}px"
        width_text = f"{max_width_px:.1f}px"
    else:
        length_text = f"{max_length_px * mm_per_px:.2f}mm ({max_length_px:.0f}px)"
        width_text = f"{max_width_px * mm_per_px:.2f}mm ({max_width_px:.1f}px)"

    lines = [
        f"frame {frame_index} | {time_sec:.2f}s",
        f"components {metrics['component_count']} | area {metrics['total_area_px']} px",
        f"max crack {length_text} | max width {width_text}",
    ]
    pad = max(10, int(font_size * 0.35))
    box_width = max(text_width(draw, line, font=font) for line in lines) + pad * 2 if lines else 0
    box_height = line_height * len(lines) + pad * 2
    draw.rectangle([(8, 8), (8 + box_width, 8 + box_height)], fill=(0, 0, 0))
    for index, line in enumerate(lines):
        draw.text((8 + pad, 8 + pad + index * line_height), line, fill=(255, 255, 255), font=font)

    if alarm:
        alarm_text = f"ALARM crack > {alarm_threshold_mm:.1f} mm"
        alarm_font_size = max(font_size + 6, int(font_size * 1.22))
        alarm_font = load_overlay_font(alarm_font_size)
        alarm_pad = max(12, int(alarm_font_size * 0.35))
        alarm_width = text_width(draw, alarm_text, font=alarm_font) + alarm_pad * 2
        alarm_height = int(alarm_font_size * 1.35) + alarm_pad * 2
        x0 = 8
        y0 = 8 + box_height + 10
        draw.rectangle([(x0, y0), (x0 + alarm_width, y0 + alarm_height)], fill=(210, 0, 0))
        draw.rectangle([(x0, y0), (x0 + alarm_width, y0 + alarm_height)], outline=(255, 255, 0), width=4)
        draw.text((x0 + alarm_pad, y0 + alarm_pad), alarm_text, fill=(255, 255, 255), font=alarm_font)
    return np.asarray(pil_image)


def text_width(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont | None = None) -> int:
    if hasattr(draw, "textlength"):
        return int(draw.textlength(text, font=font))
    bbox = draw.textbbox((0, 0), text, font=font) if hasattr(draw, "textbbox") else None
    if bbox is not None:
        return int(bbox[2] - bbox[0])
    return int(draw.textsize(text, font=font)[0])


def build_alarm_info(
    metrics: dict[str, Any],
    mm_per_px: float | None,
    alarm_length_mm: float,
) -> dict[str, Any]:
    if mm_per_px is None:
        return {
            "alarm": False,
            "alarm_metric_mm": None,
            "alarm_metric_px": float(metrics["max_component_length_px"]),
        }
    alarm_metric_px = float(metrics["max_component_length_px"])
    alarm_metric_mm = alarm_metric_px * float(mm_per_px)
    return {
        "alarm": bool(alarm_metric_mm > float(alarm_length_mm)),
        "alarm_metric_mm": alarm_metric_mm,
        "alarm_metric_px": alarm_metric_px,
    }


def metric_row(
    frame_index: int,
    time_sec: float,
    metrics: dict[str, Any],
    threshold: float,
    min_area: int,
    mm_per_px: float | None,
    alarm_info: dict[str, Any],
    alarm_length_mm: float,
) -> dict[str, Any]:
    def scaled(value: float, power: int = 1) -> str:
        if mm_per_px is None:
            return ""
        return format_float(float(value) * (mm_per_px**power), digits=6)

    return {
        "frame_index": int(frame_index),
        "time_sec": format_float(time_sec, digits=6),
        "component_count": int(metrics["component_count"]),
        "total_area_px": int(metrics["total_area_px"]),
        "total_area_mm2": scaled(float(metrics["total_area_px"]), power=2),
        "total_skeleton_length_px": format_float(float(metrics["total_skeleton_length_px"]), digits=6),
        "total_skeleton_length_mm": scaled(float(metrics["total_skeleton_length_px"])),
        "max_horizontal_length_px": int(metrics["max_horizontal_length_px"]),
        "max_horizontal_length_mm": scaled(float(metrics["max_horizontal_length_px"])),
        "max_component_skeleton_length_px": format_float(
            float(metrics["max_component_skeleton_length_px"]), digits=6
        ),
        "max_component_skeleton_length_mm": scaled(float(metrics["max_component_skeleton_length_px"])),
        "max_component_length_px": format_float(float(metrics["max_component_length_px"]), digits=6),
        "max_component_length_mm": scaled(float(metrics["max_component_length_px"])),
        "max_width_px": format_float(float(metrics["max_width_px"]), digits=6),
        "max_width_mm": scaled(float(metrics["max_width_px"])),
        "alarm": 1 if bool(alarm_info["alarm"]) else 0,
        "alarm_threshold_mm": format_float(alarm_length_mm, digits=6),
        "alarm_metric_mm": format_float(alarm_info["alarm_metric_mm"], digits=6),
        "threshold": format_float(threshold, digits=6),
        "min_area": int(min_area),
        "mm_per_px": "" if mm_per_px is None else format_float(mm_per_px, digits=9),
    }


def write_run_info(path: Path, info: dict[str, Any]) -> None:
    def convert(value: Any) -> Any:
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, (np.integer, np.floating)):
            return value.item()
        return value

    with path.open("w", encoding="utf-8") as handle:
        json.dump(info, handle, indent=2, sort_keys=True, default=convert)
        handle.write("\n")


def open_progress_log(output_dir: Path):
    return (output_dir / "progress.log").open("a", encoding="utf-8", buffering=1)


def log_line(handle, text: str) -> None:
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    handle.write(f"[{timestamp}] {text}\n")
    handle.flush()


def infer_frame(
    model: torch.nn.Module,
    frame: np.ndarray,
    device: torch.device,
    use_imagenet_normalize: bool,
    max_side: int,
    amp_enabled: bool,
) -> np.ndarray:
    original_h, original_w = frame.shape[:2]
    infer_h, infer_w = infer_resize_shape(original_h, original_w, max_side)
    frame_for_model = resize_rgb(frame, (infer_h, infer_w))
    image_tensor = image_to_tensor(frame_for_model, use_imagenet_normalize=use_imagenet_normalize)
    batch = image_tensor.unsqueeze(0).to(device, non_blocking=True)

    with torch.no_grad(), amp_autocast(device, enabled=amp_enabled):
        output = model(batch)
        logits = get_primary_logits(output)
        probs = torch.sigmoid(logits).detach().float().cpu().numpy()[0, 0]

    return resize_prob_map(probs, (original_h, original_w))


def main() -> int:
    args = parse_args()
    video_path = resolve_path(args.video)
    config_path = resolve_path(args.config)
    checkpoint_path = resolve_path(args.checkpoint)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_dir = (
        resolve_path(args.output_dir)
        if args.output_dir is not None
        else PROJECT_ROOT / "outputs" / "video_inference" / f"{video_path.stem}_{timestamp}"
    )

    if not video_path.exists():
        raise FileNotFoundError(f"Input video not found: {video_path}")
    if not config_path.exists():
        raise FileNotFoundError(f"M16 config not found: {config_path}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"M16 checkpoint not found: {checkpoint_path}")

    ensure_dir(output_dir)
    ensure_dir(output_dir / "snapshots")
    if args.save_masks:
        ensure_dir(output_dir / "masks")

    progress = open_progress_log(output_dir)
    decode_process: subprocess.Popen[bytes] | None = None
    encode_process: subprocess.Popen[bytes] | None = None
    csv_handle = None
    alarm_csv_handle = None

    try:
        video_meta = probe_video(video_path)
        cfg = load_stage_config(config_path, "stage2")
        threshold, min_area, postprocess_source = load_postprocess_params(cfg, args.threshold, args.min_area)
        mm_per_px = resolve_scale(args.mm_per_px, args.px_per_mm)
        device = build_device(args.device)
        use_imagenet_normalize = bool(cfg.get("use_imagenet_normalize", False))
        amp_enabled = bool(cfg.get("amp", True)) and device.type == "cuda"

        model = build_model_from_config(cfg)
        model.to(device)
        load_checkpoint(checkpoint_path, model, map_location=device)
        model.eval()

        output_fps = float(video_meta["fps"] or 25.0) / max(1, int(args.frame_stride))
        overlay_video_path = output_dir / "overlay.mp4"
        csv_path = output_dir / "frame_metrics.csv"
        alarm_csv_path = output_dir / "alarm_frames.csv"

        run_info: dict[str, Any] = {
            "status": "running",
            "video": video_path,
            "config": config_path,
            "checkpoint": checkpoint_path,
            "output_dir": output_dir,
            "overlay_video": overlay_video_path if not args.no_save_video else None,
            "frame_metrics_csv": csv_path,
            "latest_overlay": output_dir / "latest_overlay.jpg",
            "latest_alarm": output_dir / "latest_alarm.jpg",
            "alarm_frames_csv": alarm_csv_path,
            "alarm_length_mm": float(args.alarm_length_mm),
            "alarm_metric": "max per-component crack length: max(centerline skeleton length, horizontal span)",
            "threshold": threshold,
            "min_area": min_area,
            "postprocess_source": postprocess_source,
            "mm_per_px": mm_per_px,
            "px_per_mm": None if mm_per_px is None else 1.0 / mm_per_px,
            "max_side": int(args.max_side),
            "frame_stride": int(args.frame_stride),
            "frame_limit": int(args.frame_limit),
            "device": str(device),
            "amp_enabled": amp_enabled,
            "use_imagenet_normalize": use_imagenet_normalize,
            "video_metadata": video_meta,
        }
        write_run_info(output_dir / "run_info.json", run_info)

        log_line(progress, f"video={video_path}")
        log_line(progress, f"output_dir={output_dir}")
        log_line(progress, f"device={device} amp={amp_enabled}")
        log_line(progress, f"threshold={threshold:.4f} min_area={min_area} source={postprocess_source}")
        if mm_per_px is None:
            log_line(progress, "alarm disabled: no --mm-per-px or --px-per-mm scale was provided")
        else:
            log_line(progress, f"alarm_length_mm={float(args.alarm_length_mm):.3f}")

        decode_process = build_decode_process(video_path)
        if not args.no_save_video:
            encode_process = build_encode_process(
                overlay_video_path,
                width=int(video_meta["width"]),
                height=int(video_meta["height"]),
                fps=output_fps,
            )

        csv_handle = csv_path.open("w", encoding="utf-8", newline="", buffering=1)
        writer = csv.DictWriter(csv_handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        alarm_csv_handle = alarm_csv_path.open("w", encoding="utf-8", newline="", buffering=1)
        alarm_writer = csv.DictWriter(alarm_csv_handle, fieldnames=CSV_COLUMNS)
        alarm_writer.writeheader()

        processed = 0
        decoded = 0
        alarm_frame_count = 0
        max_alarm_metric_mm = 0.0
        start_time = time.monotonic()
        preview_every = max(1, int(args.preview_every))
        progress_every = max(1, int(args.progress_every))
        frame_stride = max(1, int(args.frame_stride))
        frame_limit = max(0, int(args.frame_limit))

        for decoded_index, frame in enumerate(
            iter_video_frames(decode_process, int(video_meta["width"]), int(video_meta["height"]))
        ):
            decoded += 1
            if decoded_index % frame_stride != 0:
                continue
            if frame_limit and processed >= frame_limit:
                break

            prob_map = infer_frame(
                model=model,
                frame=frame,
                device=device,
                use_imagenet_normalize=use_imagenet_normalize,
                max_side=int(args.max_side),
                amp_enabled=amp_enabled,
            )
            mask = probs_to_binary_mask(prob_map, threshold=threshold, min_area=min_area)
            metrics = compute_geometry(mask)
            frame_time = decoded_index / float(video_meta["fps"] or output_fps or 1.0)
            alarm_info = build_alarm_info(metrics, mm_per_px, float(args.alarm_length_mm))
            row = metric_row(
                decoded_index,
                frame_time,
                metrics,
                threshold,
                min_area,
                mm_per_px,
                alarm_info=alarm_info,
                alarm_length_mm=float(args.alarm_length_mm),
            )
            writer.writerow(row)
            if bool(alarm_info["alarm"]):
                alarm_writer.writerow(row)
                alarm_frame_count += 1
                max_alarm_metric_mm = max(max_alarm_metric_mm, float(alarm_info["alarm_metric_mm"] or 0.0))

            overlay = draw_overlay_text(
                overlay_mask(frame, mask, alpha=float(args.overlay_alpha)),
                frame_index=decoded_index,
                time_sec=frame_time,
                metrics=metrics,
                mm_per_px=mm_per_px,
                alarm=bool(alarm_info["alarm"]),
                alarm_threshold_mm=float(args.alarm_length_mm),
                label_font_size=int(args.label_font_size),
                label_scale=float(args.label_scale),
            )
            if encode_process is not None and encode_process.stdin is not None:
                encode_process.stdin.write(overlay.tobytes())

            if args.save_masks:
                Image.fromarray((mask > 0).astype(np.uint8) * 255, mode="L").save(
                    output_dir / "masks" / f"frame_{decoded_index:06d}.png"
                )

            if processed % preview_every == 0:
                preview = Image.fromarray(overlay)
                preview.save(output_dir / "latest_overlay.jpg", quality=92)
                preview.save(output_dir / "snapshots" / f"frame_{decoded_index:06d}.jpg", quality=92)
            if bool(alarm_info["alarm"]):
                Image.fromarray(overlay).save(output_dir / "latest_alarm.jpg", quality=92)

            processed += 1
            if processed % progress_every == 0:
                elapsed = max(1e-6, time.monotonic() - start_time)
                speed = processed / elapsed
                log_line(
                    progress,
                    (
                        f"processed={processed} decoded={decoded} frame={decoded_index} "
                        f"time_sec={frame_time:.2f} speed={speed:.2f}fps "
                        f"components={metrics['component_count']} "
                        f"area_px={metrics['total_area_px']} "
                        f"max_len_mm={row['max_component_length_mm'] or 'NA'} "
                        f"skeleton_px={metrics['total_skeleton_length_px']:.1f} "
                        f"max_width_px={metrics['max_width_px']:.1f} "
                        f"alarm={row['alarm']}"
                    ),
                )

        if decode_process.stdout is not None:
            decode_process.stdout.close()
        decode_return = decode_process.wait(timeout=30)
        decode_stderr = read_process_stderr(decode_process)
        if decode_return not in (0, None) and processed == 0:
            raise RuntimeError(f"ffmpeg decode failed with code {decode_return}: {decode_stderr}")

        if encode_process is not None:
            if encode_process.stdin is not None:
                encode_process.stdin.close()
            encode_return = encode_process.wait(timeout=120)
            encode_stderr = read_process_stderr(encode_process)
            if encode_return != 0:
                raise RuntimeError(f"ffmpeg encode failed with code {encode_return}: {encode_stderr}")

        elapsed = max(1e-6, time.monotonic() - start_time)
        run_info.update(
            {
                "status": "completed",
                "processed_frames": processed,
                "decoded_frames": decoded,
                "alarm_frame_count": alarm_frame_count,
                "max_alarm_metric_mm": max_alarm_metric_mm,
                "elapsed_sec": elapsed,
                "processing_fps": processed / elapsed,
                "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
        )
        write_run_info(output_dir / "run_info.json", run_info)
        log_line(progress, f"completed processed={processed} elapsed_sec={elapsed:.1f}")
        print(json.dumps({"output_dir": str(output_dir), "processed_frames": processed}, indent=2))
        return 0

    except Exception as exc:
        try:
            write_run_info(
                output_dir / "run_info.json",
                {
                    "status": "failed",
                    "error": str(exc),
                    "video": video_path,
                    "output_dir": output_dir,
                    "failed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                },
            )
            log_line(progress, f"failed: {exc}")
        finally:
            if decode_process is not None and decode_process.poll() is None:
                decode_process.terminate()
            if encode_process is not None and encode_process.poll() is None:
                encode_process.terminate()
        raise
    finally:
        if csv_handle is not None:
            csv_handle.close()
        if alarm_csv_handle is not None:
            alarm_csv_handle.close()
        progress.close()


if __name__ == "__main__":
    raise SystemExit(main())
