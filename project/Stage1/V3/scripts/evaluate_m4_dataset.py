"""Evaluate the saved M4 Stage2 checkpoint on the local 8/1/1 dataset.

This script follows the native-size evaluation path used by the project.  It
reads source files only and writes metrics and visualizations below V2.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def find_default_dataset_root() -> Path:
    """Find the shared CV_Railway/source directory from V2 or Stage1/V2."""
    candidates = [parent / "source" / "dataset_crack_normal_unet_811" for parent in [PROJECT_ROOT, *PROJECT_ROOT.parents]]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return PROJECT_ROOT.parents[1] / "source" / "dataset_crack_normal_unet_811"


DEFAULT_DATASET_ROOT = find_default_dataset_root()
DEFAULT_CHECKPOINT = PROJECT_ROOT / "weights" / "m4_best_stage2.pt"
DEFAULT_CONFIG = PROJECT_ROOT / "reference" / "m4_resolved_config.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "m4_dataset_eval"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import (  # noqa: E402
    ROIDataset,
    build_same_size_batch_sampler,
    build_stage2_eval_transform,
    stage2_batch_size_by_image_size,
)
from src.metrics import evaluate_prob_maps, logits_to_probs  # noqa: E402
from src.model import build_model_from_config  # noqa: E402
from src.models import collect_model_diagnostics  # noqa: E402
from src.trainer import load_checkpoint, predict_on_loader  # noqa: E402
from src.utils import write_csv_rows  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate M4 on dataset_crack_normal_unet_811")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--split", choices=["train", "val", "test", "all"], default="val")
    parser.add_argument("--device", choices=["auto", "cpu"], default="auto")
    parser.add_argument("--batch-size-640", type=int, default=4)
    parser.add_argument("--batch-size-large", type=int, default=1)
    parser.add_argument("--only-size", type=str, default="", help="Optional HxW filter, e.g. 1408x2560")
    parser.add_argument("--max-samples", type=int, default=0, help="0 means all rows")
    parser.add_argument("--threshold", type=float, default=0.90)
    parser.add_argument("--min-area", type=int, default=0)
    parser.add_argument("--raw-threshold", type=float, default=0.50)
    parser.add_argument("--visualize-count", type=int, default=6)
    return parser.parse_args()


def path_from_manifest(root: Path, relative: str) -> Path:
    return (root / str(relative).replace("/", "\\")).resolve()


def load_rows(dataset_root: Path, split: str, max_samples: int, only_size: str = ""):
    manifest_path = dataset_root / "manifest.csv"
    rows = []
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            row_split = str(row.get("split", "")).strip().lower()
            if split != "all" and row_split != split:
                continue
            label = str(row.get("label", "")).strip().lower()
            declared_size = f"{row.get('image_height', '')}x{row.get('image_width', '')}"
            declared_size_wh = f"{row.get('image_width', '')}x{row.get('image_height', '')}"
            requested_size = only_size.strip().lower()
            if requested_size and requested_size not in {declared_size, declared_size_wh}:
                continue
            image_path = path_from_manifest(dataset_root, row["image_relative_path"])
            mask_path = path_from_manifest(dataset_root, row["mask_relative_path"])
            rows.append(
                {
                    "sample_id": f"{row_split}_{row.get('dataset_index', len(rows) + 1)}",
                    "image_name": row.get("image_file", image_path.name),
                    "image_path": str(image_path),
                    "mask_path": str(mask_path),
                    "sample_type": "normal" if label == "normal" else "defect",
                    "source_split": row_split,
                    "device": row.get("source_dataset", ""),
                    "defect_class": label if label == "crack" else "",
                    "is_labeled": True,
                    "source_video_name": row.get("source_video_name", ""),
                    "source_frame": row.get("source_frame", ""),
                    "image_width": row.get("image_width", ""),
                    "image_height": row.get("image_height", ""),
                }
            )
    rows.sort(key=lambda row: (row["source_split"], row["sample_id"]))
    if max_samples > 0:
        rows = rows[:max_samples]
    if not rows:
        raise ValueError(f"No rows selected for split={split}")
    return rows


def build_config(config_path: Path, args):
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    cfg["device"] = "cpu"
    cfg["image_size"] = "native"
    cfg["stage2_native_size"] = True
    cfg["use_imagenet_normalize"] = True
    cfg["model_name"] = "811_m4_skip_d4d3"
    cfg["model_variant"] = "skipgate_d4d3"
    cfg["pretrained"] = False
    cfg["allow_pretrained_fallback"] = False
    cfg["batch_size_by_image_size"] = {"640x640": args.batch_size_640, "1408x2560": args.batch_size_large}
    return cfg


def make_panel(image_path: Path, gt_mask: np.ndarray, prob: np.ndarray, pred_mask: np.ndarray, output_path: Path, title: str):
    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    if gt_mask.shape != (height, width):
        gt_mask = np.array(Image.fromarray((gt_mask > 0).astype(np.uint8) * 255).resize((width, height), Image.Resampling.NEAREST)) > 0
    if prob.shape != (height, width):
        prob = np.array(Image.fromarray(np.clip(prob * 255, 0, 255).astype(np.uint8)).resize((width, height), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    if pred_mask.shape != (height, width):
        pred_mask = np.array(Image.fromarray((pred_mask > 0).astype(np.uint8) * 255).resize((width, height), Image.Resampling.NEAREST)) > 0

    max_side = 720
    scale = min(1.0, max_side / max(width, height))
    target_size = (max(1, int(width * scale)), max(1, int(height * scale)))
    image = image.resize(target_size, Image.Resampling.BILINEAR)
    gt = Image.fromarray((gt_mask.astype(np.uint8) * 255), mode="L").resize(target_size, Image.Resampling.NEAREST).convert("RGB")
    heat = np.clip(prob * 255.0, 0, 255).astype(np.uint8)
    heat_rgb = np.stack([heat, np.zeros_like(heat), 255 - heat], axis=-1)
    heat_image = Image.fromarray(heat_rgb.astype(np.uint8), mode="RGB").resize(target_size, Image.Resampling.BILINEAR)
    overlay = image.copy()
    red = Image.new("RGB", target_size, (255, 35, 35))
    pred_small = Image.fromarray((pred_mask.astype(np.uint8) * 255), mode="L").resize(target_size, Image.Resampling.NEAREST)
    overlay = Image.composite(red, overlay, pred_small.point(lambda value: int(value * 0.45)))

    label_h = 30
    panel_w, panel_h = target_size
    canvas = Image.new("RGB", (panel_w * 2, (panel_h + label_h) * 2), "white")
    draw = ImageDraw.Draw(canvas)
    panels = [(image, "1 input"), (gt, "2 ground truth mask"), (heat_image, "3 probability"), (overlay, "4 prediction overlay")]
    for index, (panel, label) in enumerate(panels):
        x = (index % 2) * panel_w
        y = (index // 2) * (panel_h + label_h)
        canvas.paste(panel, (x, y + label_h))
        draw.text((x + 6, y + 7), label, fill="black")
    canvas.save(output_path)


def compact_metrics(result):
    keys = [
        "defect_count", "normal_count", "defect_dice", "defect_iou", "defect_image_recall",
        "normal_fpr", "normal_fp_count", "pixel_f1_labeled_micro", "component_f1_3px",
        "boundary_f1_3px", "threshold", "min_area",
    ]
    return {key: result.get(key) for key in keys}


def main():
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    output_dir = args.output_dir.resolve() / args.split
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(dataset_root, args.split, args.max_samples, args.only_size)
    cfg = build_config(args.config.resolve(), args)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu")
    cfg["device"] = str(device)

    dataset = ROIDataset(rows, image_size=None, transform=build_stage2_eval_transform(None, cfg=cfg))
    sampler = build_same_size_batch_sampler(
        rows=rows,
        cfg=cfg,
        default_batch_size=args.batch_size_640,
        batch_size_by_image_size=cfg["batch_size_by_image_size"],
        shuffle=False,
        seed=int(cfg.get("seed", 20260515)),
    )
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=0, pin_memory=False)

    model = build_model_from_config(cfg).to(device)
    checkpoint = load_checkpoint(args.checkpoint.resolve(), model, map_location=device, strict=True)
    model.eval()
    predictions = predict_on_loader(model, loader, device, progress_desc=f"M4 {args.split}", amp_enabled=False)

    rows_by_id = {row["sample_id"]: row for row in rows}
    ordered_rows = [rows_by_id[str(item["sample_id"])] for item in predictions]
    prob_maps = [logits_to_probs(item["logits"]).squeeze() for item in predictions]
    gt_masks = [item["mask"].squeeze().numpy() for item in predictions]
    sample_types = [item.get("sample_type", "") for item in predictions]
    image_names = [item.get("image_name", "") for item in predictions]

    raw = evaluate_prob_maps(prob_maps, gt_masks, sample_types, image_names=image_names, threshold=args.raw_threshold, min_area=0, include_expensive_metrics=True)
    selected = evaluate_prob_maps(prob_maps, gt_masks, sample_types, image_names=image_names, threshold=args.threshold, min_area=args.min_area, include_expensive_metrics=True)
    for result in (raw, selected):
        result.pop("pred_masks", None)

    per_image_rows = []
    for item, metric_row in zip(predictions, selected["per_image_rows"]):
        enriched = dict(metric_row)
        source_row = rows_by_id[str(item["sample_id"])]
        enriched.update({
            "sample_id": source_row["sample_id"],
            "source_split": source_row["source_split"],
            "source_dataset": source_row["device"],
            "label": "normal" if source_row["sample_type"] == "normal" else "crack",
            "image_path": source_row["image_path"],
            "mask_path": source_row["mask_path"],
        })
        per_image_rows.append(enriched)
    write_csv_rows(output_dir / "per_image.csv", per_image_rows, list(per_image_rows[0].keys()))
    (output_dir / "metrics.json").write_text(json.dumps(compact_metrics(selected), ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "metrics_full.json").write_text(json.dumps({"selected": selected, "raw": raw}, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    metadata = {
        "dataset_root": str(dataset_root),
        "split": args.split,
        "row_count": len(rows),
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": __import__("hashlib").sha256(args.checkpoint.resolve().read_bytes()).hexdigest(),
        "checkpoint_keys": sorted(checkpoint.keys()),
        "device": str(device),
        "model_diagnostics": collect_model_diagnostics(model),
        "sampler": sampler.summary(),
        "config": cfg,
        "raw_metrics": compact_metrics(raw),
        "selected_metrics": compact_metrics(selected),
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=float), encoding="utf-8")

    visual_dir = output_dir / "visualizations"
    visual_dir.mkdir(parents=True, exist_ok=True)
    count = min(max(0, args.visualize_count), len(predictions))
    for index in range(count):
        row = ordered_rows[index]
        pred_binary = (prob_maps[index] >= float(args.threshold)).astype(np.uint8)
        make_panel(
            Path(row["image_path"]),
            gt_masks[index],
            prob_maps[index],
            pred_binary,
            visual_dir / f"{index:03d}_{row['sample_id']}_{Path(row['image_name']).stem}.png",
            row["image_name"],
        )

    print(json.dumps({"split": args.split, "row_count": len(rows), "raw": compact_metrics(raw), "selected": compact_metrics(selected), "output_dir": str(output_dir)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
