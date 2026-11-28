"""Compare original and fine-tuned M4 on one explicit manifest split."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw

STAGE3_ROOT = Path(__file__).resolve().parents[1]
STAGE2_ROOT = STAGE3_ROOT.parents[1] / "Stage2" / "V1"
sys.path.insert(0, str(STAGE3_ROOT))
sys.path.insert(0, str(STAGE2_ROOT))

from scripts.run_stage2_video import infer_frame  # noqa: E402
from src.model import build_model_from_config  # noqa: E402
from src.trainer import load_checkpoint  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--fine-tuned-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--max-side", type=int, default=512)
    return parser.parse_args()


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def make_overlay(rgb, mask, color):
    base = rgb.astype(np.float32)
    tint = np.empty_like(base)
    tint[:] = color
    return np.where(mask[:, :, None], base * 0.4 + tint * 0.6, base).clip(0, 255).astype(np.uint8)


def compare_mask(target, prediction):
    target = target.astype(bool)
    prediction = prediction.astype(bool)
    intersection = int(np.count_nonzero(target & prediction))
    target_count = int(target.sum())
    prediction_count = int(prediction.sum())
    union = target_count + prediction_count - intersection
    dice = 2 * intersection / (target_count + prediction_count) if target_count + prediction_count else 1.0
    iou = intersection / union if union else 1.0
    return dice, iou, target_count, prediction_count


def main():
    args = parse_args()
    manifest_path = args.manifest.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    manifest_rows = list(csv.DictReader(manifest_path.open(encoding="utf-8-sig", newline="")))
    if not manifest_rows:
        raise ValueError("The manifest contains no samples")
    if any(row.get("split") != "test" for row in manifest_rows):
        raise ValueError("Comparison only accepts a manifest whose every row has split=test")
    specimens = {row.get("specimen", "") for row in manifest_rows}
    if "" in specimens:
        raise ValueError("Every test row must include a specimen ID")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this Python environment")
    config_path = STAGE2_ROOT / "config" / "m4_video.yaml"
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    cfg["pretrained"] = False
    cfg["allow_pretrained_fallback"] = False
    threshold = float(cfg["threshold"])
    min_area = int(cfg["min_area"])
    baseline_path = STAGE2_ROOT / "models" / "m4_best_stage2.pt"
    tuned_path = args.fine_tuned_checkpoint.resolve()

    baseline = build_model_from_config(cfg).to(device)
    load_checkpoint(baseline_path, baseline, map_location=device, strict=True)
    baseline.eval()
    tuned = build_model_from_config(cfg).to(device)
    load_checkpoint(tuned_path, tuned, map_location=device, strict=True)
    tuned.eval()

    comparison_dir = output_dir / "comparisons"
    comparison_dir.mkdir()
    results = []
    for row in manifest_rows:
        with Image.open(row["image_path"]) as image_file:
            image = image_file.convert("RGB")
        rgb = np.asarray(image)
        with Image.open(row["mask_path"]) as mask_file:
            target = np.asarray(mask_file.convert("L")) > 0
        if target.shape != rgb.shape[:2]:
            raise ValueError(f"Mask/image dimensions differ for {row['sample_id']}")
        baseline_mask = infer_frame(baseline, device, cfg, rgb, args.max_side, threshold, min_area)[3]
        tuned_mask = infer_frame(tuned, device, cfg, rgb, args.max_side, threshold, min_area)[3]
        if baseline_mask.shape != target.shape:
            baseline_mask = cv2.resize(baseline_mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        if tuned_mask.shape != target.shape:
            tuned_mask = cv2.resize(tuned_mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        base_dice, base_iou, target_pixels, base_pixels = compare_mask(target, baseline_mask)
        tuned_dice, tuned_iou, _, tuned_pixels = compare_mask(target, tuned_mask)

        panels = [rgb, make_overlay(rgb, target, (38, 224, 145)),
                  make_overlay(rgb, baseline_mask.astype(bool), (255, 95, 66)),
                  make_overlay(rgb, tuned_mask.astype(bool), (65, 145, 255))]
        resized = []
        for panel in panels:
            image_panel = Image.fromarray(panel)
            image_panel.thumbnail((400, 650))
            resized.append(image_panel)
        width, height = resized[0].size
        canvas = Image.new("RGB", (width * 4, height + 26), "white")
        draw = ImageDraw.Draw(canvas)
        for index, (panel, title) in enumerate(zip(resized, ("Input", "Manual mask", "Original M4", "Fine-tuned M4"))):
            draw.text((index * width + 8, 7), title, fill="black")
            canvas.paste(panel, (index * width, 26))
        canvas.save(comparison_dir / f"{row['sample_id']}.png")

        results.append({
            "sample_id": row["sample_id"], "specimen": row["specimen"], "view": row.get("view", ""),
            "decision": row.get("decision", ""), "target_pixels": target_pixels,
            "original_m4_pixels": base_pixels, "fine_tuned_pixels": tuned_pixels,
            "original_m4_dice": base_dice, "original_m4_iou": base_iou,
            "fine_tuned_dice": tuned_dice, "fine_tuned_iou": tuned_iou,
            "dice_change": tuned_dice - base_dice, "iou_change": tuned_iou - base_iou,
        })

    with (output_dir / "per_frame.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    crack = [item for item in results if item["decision"] == "crack"]
    normal = [item for item in results if item["decision"] == "empty"]
    independent = all(row.get("annotation_mode") == "independent" for row in manifest_rows)
    report = {
        "status": "passed", "manifest": str(manifest_path), "rows": len(results),
        "specimens": sorted(specimens), "threshold": threshold, "min_area": min_area,
        "max_side": args.max_side, "device": str(device),
        "baseline_checkpoint": str(baseline_path), "baseline_sha256": sha256(baseline_path),
        "fine_tuned_checkpoint": str(tuned_path), "fine_tuned_sha256": sha256(tuned_path),
        "crack_frames": len(crack), "normal_frames": len(normal),
        "original_m4_mean_crack_dice": float(np.mean([item["original_m4_dice"] for item in crack])) if crack else None,
        "fine_tuned_mean_crack_dice": float(np.mean([item["fine_tuned_dice"] for item in crack])) if crack else None,
        "original_m4_mean_crack_iou": float(np.mean([item["original_m4_iou"] for item in crack])) if crack else None,
        "fine_tuned_mean_crack_iou": float(np.mean([item["fine_tuned_iou"] for item in crack])) if crack else None,
        "original_m4_normal_frame_fpr": sum(item["original_m4_pixels"] > 0 for item in normal) / len(normal) if normal else None,
        "fine_tuned_normal_frame_fpr": sum(item["fine_tuned_pixels"] > 0 for item in normal) / len(normal) if normal else None,
        "annotation_mode": "independent" if independent else "pilot",
        "note": ("The annotation page served original frames without M4 proposals."
                 if independent else "M4 proposals were visible while these pilot labels were corrected."),
    }
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
