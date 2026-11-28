"""Run the original thesis M4 checkpoint on the supplied videos.

This is an evaluation/visualisation runner, not a training script.  It keeps
the original model implementation in the local ``src`` directory and records
three auditable stages: model loading, raw-logit inference, and rendered
probability/mask/overlay outputs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets import image_to_tensor, normalize_image_tensor, read_image_rgb  # noqa: E402
from src.metrics import logits_to_probs, probs_to_binary_mask  # noqa: E402
from src.model import build_model_from_config, collect_model_diagnostics  # noqa: E402
from src.trainer import load_checkpoint  # noqa: E402


def args_parse():
    p = argparse.ArgumentParser(description="Direct M4 inference on A/B view videos")
    p.add_argument("--video-root", required=True)
    p.add_argument("--output-dir", default="outputs")
    p.add_argument("--config", default="config/m4_video.yaml")
    p.add_argument("--checkpoint", default="models/m4_best_stage2.pt")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--frame-stride", type=int, default=30, help="1=every frame; 30 is about 1 fps for these videos")
    p.add_argument("--max-frames", type=int, default=0, help="0 means no per-video limit")
    p.add_argument("--max-videos", type=int, default=0, help="0 means all videos")
    p.add_argument("--max-side", type=int, default=512, help="Resize long side before inference; 0 keeps native size")
    p.add_argument("--save-every", type=int, default=1, help="Save visual outputs for every Nth selected frame")
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--min-area", type=int, default=None)
    return p.parse_args()


def read_config(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def ensure(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    return path


def safe_tag(path: Path):
    return "_".join(path.with_suffix("").parts).replace(" ", "_")


def resize_for_model(rgb: np.ndarray, max_side: int):
    h, w = rgb.shape[:2]
    if max_side <= 0 or max(h, w) <= max_side:
        return rgb
    scale = float(max_side) / float(max(h, w))
    return cv2.resize(rgb, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)


def colour_probability(prob: np.ndarray):
    p = np.clip(prob * 255.0, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(p, cv2.COLORMAP_JET)


def make_overlay(rgb: np.ndarray, mask: np.ndarray):
    out = rgb.astype(np.float32).copy()
    fg = mask > 0
    out[fg] = 0.50 * out[fg] + 0.50 * np.asarray([255, 40, 40], dtype=np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def make_panel(rgb, prob, mask, overlay, title):
    panels = [rgb, colour_probability(prob)[:, :, ::-1], cv2.cvtColor(mask * 255, cv2.COLOR_GRAY2RGB), overlay]
    names = ["input", "probability", "binary mask", "overlay"]
    target_h = max(x.shape[0] for x in panels)
    rendered = []
    for name, item in zip(names, panels):
        if item.shape[0] != target_h:
            ratio = target_h / item.shape[0]
            item = cv2.resize(item, (round(item.shape[1] * ratio), target_h), interpolation=cv2.INTER_NEAREST)
        canvas = item.copy()
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1] - 1, 34), (255, 255, 255), -1)
        cv2.putText(canvas, name, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2, cv2.LINE_AA)
        rendered.append(canvas)
    panel = cv2.hconcat(rendered)
    cv2.putText(panel, title, (12, panel.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    return panel


def write_load_visual(path: Path, report):
    image = Image.new("RGB", (1500, 520), (247, 249, 252))
    draw = ImageDraw.Draw(image)
    draw.text((36, 25), "Stage2 M4 loading verification", fill=(25, 35, 50))
    boxes = [
        (45, 130, 340, 370, "1. config", [report["model_variant"], "ImageNet normalize"]),
        (420, 130, 715, 370, "2. network", ["ResNet34-U-Net", "d4 + d3 skip gates"]),
        (795, 130, 1090, 370, "3. checkpoint", ["strict=True", report["checkpoint_sha256"][:16]]),
        (1170, 130, 1455, 370, "4. ready", [report["status"], report["device"]]),
    ]
    for i, (x0, y0, x1, y1, title, lines) in enumerate(boxes):
        fill = (216, 243, 225) if i == 3 else (214, 232, 250)
        draw.rounded_rectangle((x0, y0, x1, y1), radius=16, fill=fill, outline=(62, 93, 126), width=3)
        draw.text((x0 + 18, y0 + 24), title, fill=(25, 35, 50))
        for j, line in enumerate(lines):
            draw.text((x0 + 18, y0 + 86 + j * 35), str(line), fill=(80, 90, 105))
        if i < len(boxes) - 1:
            draw.line((x1 + 8, 250, x1 + 65, 250), fill=(62, 93, 126), width=5)
            draw.polygon([(x1 + 65, 250), (x1 + 48, 239), (x1 + 48, 261)], fill=(62, 93, 126))
    draw.text((45, 440), "This image records model construction and strict checkpoint loading. Raw logits are recorded in 02_infer.", fill=(80, 90, 105))
    ensure(path.parent)
    image.save(path)


def load_model(config_path: Path, checkpoint_path: Path, device_name: str, verification_dir: Path):
    cfg = read_config(config_path)
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this Python environment")
    cfg["pretrained"] = False
    cfg["allow_pretrained_fallback"] = False
    model = build_model_from_config(cfg).to(device)
    checkpoint = load_checkpoint(checkpoint_path, model, map_location=device, strict=True)
    state = torch.load(checkpoint_path, map_location="cpu")
    report = {
        "stage": "01_load",
        "status": "passed",
        "model_name": cfg.get("model_name"),
        "model_variant": cfg.get("model_variant"),
        "device": str(device),
        "config": str(config_path),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "checkpoint_epoch": state.get("epoch"),
        "checkpoint_keys": sorted(state.keys()),
        "model_parameter_tensors": len(state.get("model_state_dict", {})),
        "model_diagnostics": collect_model_diagnostics(model),
        "message": "M4 architecture was built and its model_state_dict loaded with strict=True.",
    }
    ensure(verification_dir / "01_load")
    (verification_dir / "01_load" / "load_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_load_visual(verification_dir / "01_load" / "load_visualization.png", report)
    model.eval()
    return cfg, device, model, checkpoint, report


def infer_frame(model, device, cfg, rgb, max_side, threshold, min_area):
    prepared = resize_for_model(rgb, max_side)
    tensor = image_to_tensor(prepared)
    tensor = normalize_image_tensor(tensor, use_imagenet_normalize=bool(cfg.get("use_imagenet_normalize", False)))
    with torch.no_grad():
        output = model(tensor.unsqueeze(0).to(device))
    if isinstance(output, dict):
        output = output.get("logits", output.get("main_logits", next(iter(output.values()))))
    logits = output.detach().cpu()
    probs = np.asarray(logits_to_probs(logits)).squeeze().astype(np.float32)
    mask = probs_to_binary_mask(probs, threshold=threshold, min_area=min_area).astype(np.uint8)
    return prepared, logits.squeeze().numpy().astype(np.float32), probs, mask


def write_csv(path: Path, rows, fields):
    ensure(path.parent)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_video(video: Path, root: Path, output_root: Path, model, device, cfg, threshold, min_area, args):
    tag = safe_tag(video.relative_to(root))
    out = ensure(output_root / tag)
    dirs = {name: ensure(out / name) for name in ("probability_maps", "masks", "overlays", "panels", "raw_logits")}
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return {"video": str(video), "tag": tag, "status": "failed_to_open"}
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    rows = []
    selected = 0
    saved = 0
    frame_index = 0
    start = time.perf_counter()
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if frame_index % max(1, args.frame_stride) != 0:
            frame_index += 1
            continue
        if args.max_frames > 0 and selected >= args.max_frames:
            break
        selected += 1
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        tick = time.perf_counter()
        prepared, logits, probs, mask = infer_frame(model, device, cfg, rgb, args.max_side, threshold, min_area)
        elapsed_ms = (time.perf_counter() - tick) * 1000.0
        foreground = int(mask.sum())
        save_now = ((selected - 1) % max(1, args.save_every)) == 0
        stem = f"frame_{frame_index:07d}"
        if save_now:
            overlay = make_overlay(prepared, mask)
            cv2.imwrite(str(dirs["probability_maps"] / f"{stem}.png"), colour_probability(probs))
            cv2.imwrite(str(dirs["masks"] / f"{stem}.png"), mask * 255)
            cv2.imwrite(str(dirs["overlays"] / f"{stem}.jpg"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
            panel = make_panel(prepared, probs, mask, overlay, f"{video.name} | frame={frame_index} | pmax={probs.max():.3f}")
            cv2.imwrite(str(dirs["panels"] / f"{stem}.jpg"), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
            if saved == 0:
                np.savez_compressed(dirs["raw_logits"] / f"{stem}.npz", logits=logits)
            saved += 1
        rows.append({
            "video": str(video), "tag": tag, "group": video.parts[-3] if len(video.parts) >= 3 else "",
            "sample": video.parent.name, "view": video.stem, "frame_index": frame_index,
            "time_sec": round(frame_index / fps, 4) if fps > 0 else "",
            "fps": fps, "total_frames": total, "input_height": rgb.shape[0], "input_width": rgb.shape[1],
            "model_height": prepared.shape[0], "model_width": prepared.shape[1],
            "threshold": threshold, "min_area": min_area, "max_probability": float(probs.max()),
            "mean_probability": float(probs.mean()), "foreground_pixels": foreground,
            "foreground_ratio": float(foreground / max(1, mask.size)), "runtime_ms": round(elapsed_ms, 3),
        })
        frame_index += 1
    cap.release()
    elapsed = time.perf_counter() - start
    fields = list(rows[0].keys()) if rows else ["video", "tag", "status"]
    write_csv(out / "frame_metrics.csv", rows, fields)
    summary = {
        "video": str(video), "tag": tag, "sample": video.parent.name, "view": video.stem,
        "status": "completed", "fps": fps, "total_frames": total, "selected_frames": selected,
        "saved_visual_frames": saved, "frame_stride": args.frame_stride, "max_side": args.max_side,
        "threshold": threshold, "min_area": min_area, "elapsed_sec": round(elapsed, 3),
        "positive_frame_fraction": float(sum(r["foreground_pixels"] > 0 for r in rows) / max(1, len(rows))),
        "max_probability": float(max((r["max_probability"] for r in rows), default=0.0)),
        "max_foreground_pixels": int(max((r["foreground_pixels"] for r in rows), default=0)),
    }
    (out / "video_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main():
    args = args_parse()
    root = Path(args.video_root).resolve()
    output_root = Path(args.output_dir)
    if not output_root.is_absolute():
        output_root = ROOT / output_root
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = ROOT / checkpoint_path
    cfg, device, model, checkpoint, load_report = load_model(
        config_path, checkpoint_path, args.device, output_root / "verification"
    )
    del checkpoint
    threshold = float(cfg.get("threshold", 0.90) if args.threshold is None else args.threshold)
    min_area = int(cfg.get("min_area", 0) if args.min_area is None else args.min_area)
    videos = sorted(root.rglob("*.mp4"))
    if args.max_videos > 0:
        videos = videos[: args.max_videos]
    ensure(output_root / "verification" / "02_infer")
    ensure(output_root / "verification" / "03_output")
    infer_report = {
        "stage": "02_infer", "status": "running", "model_variant": load_report["model_variant"],
        "video_count": len(videos), "frame_stride": args.frame_stride, "max_side": args.max_side,
        "raw_logits_note": "The first saved frame of each video has a raw logits NPZ file.",
    }
    (output_root / "verification" / "02_infer" / "inference_report.json").write_text(json.dumps(infer_report, ensure_ascii=False, indent=2), encoding="utf-8")
    summaries = []
    for index, video in enumerate(videos, start=1):
        print(f"[{index}/{len(videos)}] {video}", flush=True)
        summaries.append(run_video(video, root, output_root / "videos", model, device, cfg, threshold, min_area, args))
    infer_report.update({"status": "passed", "completed_videos": len(summaries), "summaries": summaries})
    (output_root / "verification" / "02_infer" / "inference_report.json").write_text(json.dumps(infer_report, ensure_ascii=False, indent=2), encoding="utf-8")
    fields = sorted({key for row in summaries for key in row.keys()}) if summaries else ["status"]
    write_csv(output_root / "stage2_summary.csv", summaries, fields)
    output_report = {
        "stage": "03_output", "status": "passed", "video_count": len(summaries),
        "output_root": str(output_root / "videos"), "summary_csv": str(output_root / "stage2_summary.csv"),
        "message": "Probability maps, binary masks, overlays, panels, raw logits and CSV summaries were written.",
    }
    (output_root / "verification" / "03_output" / "output_report.json").write_text(json.dumps(output_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "passed", "videos": len(summaries), "output": str(output_root)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
