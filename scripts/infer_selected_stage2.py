import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.datasets import (  # noqa: E402
    ROIDataset,
    build_same_size_batch_sampler,
    build_stage2_eval_transform,
    read_image_rgb,
    read_mask_binary,
    resolve_stage2_image_size,
    resize_mask,
    stage2_uses_native_size,
)
from src.metrics import (  # noqa: E402
    dice_score,
    iou_score,
    largest_component_area,
    logits_to_probs,
    probs_to_binary_mask,
)
from src.model import build_model_from_config  # noqa: E402
from src.trainer import load_checkpoint, predict_on_loader  # noqa: E402
from src.utils import ensure_dir, load_stage_config, read_json, save_json  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="Run a Stage2 checkpoint on selected full-size images.")
    parser.add_argument("--config", required=True, help="Path to the experiment config.")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint path. Defaults to <save_dir>/best_stage2.pt.")
    parser.add_argument("--dataset-root", required=True, help="Dataset root containing train/test images and masks.")
    parser.add_argument("--output-dir", required=True, help="Directory for masks, probability maps, overlays, and CSV.")
    parser.add_argument("--image", action="append", required=True, help="Relative image path under dataset root.")
    parser.add_argument("--threshold", type=float, default=None, help="Override threshold. Defaults to val_metrics.json.")
    parser.add_argument("--min-area", type=int, default=None, help="Override min area. Defaults to val_metrics.json.")
    parser.add_argument("--batch-size", type=int, default=1, help="Fallback batch size for fixed-size configs.")
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def resolve_path(path_text):
    path = Path(path_text)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def safe_stem(value):
    text = str(value).strip() or "sample"
    for char in ["/", "\\", " ", ":", "|"]:
        text = text.replace(char, "_")
    return text


def infer_device_from_path(path_text):
    parts = {part.lower() for part in Path(path_text).parts}
    for candidate in ("camera", "dphone", "phone"):
        if candidate in parts:
            return candidate
    return ""


def infer_sample_type_from_path(path_text):
    parts = {part.lower() for part in Path(path_text).parts}
    if "normal" in parts:
        return "normal"
    if "crack" in parts:
        return "defect"
    return ""


def mask_path_for_image(dataset_root, relative_image):
    rel = Path(relative_image)
    parts = list(rel.parts)
    if "images" in parts:
        parts[parts.index("images")] = "masks"
    mask_rel = Path(*parts).with_suffix(".png")
    mask_path = dataset_root / mask_rel
    return mask_path if mask_path.exists() else None


def build_rows(dataset_root, image_paths):
    rows = []
    for relative_image in image_paths:
        rel = Path(relative_image)
        image_path = dataset_root / rel
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        mask_path = mask_path_for_image(dataset_root, rel)
        split = rel.parts[0] if rel.parts else ""
        defect_class = "crack" if "crack" in {part.lower() for part in rel.parts} else ""
        sample_id = safe_stem(rel.with_suffix(""))
        rows.append(
            {
                "sample_id": sample_id,
                "image_name": rel.name,
                "image_path": str(image_path),
                "mask_path": str(mask_path) if mask_path is not None else "",
                "sample_type": infer_sample_type_from_path(str(rel)),
                "source_split": split,
                "device": infer_device_from_path(str(rel)),
                "defect_class": defect_class,
                "holdout_reason": "selected_manual_inference",
                "is_labeled": mask_path is not None,
            }
        )
    return rows


def load_postprocess_params(cfg, save_dir, threshold_override, min_area_override):
    threshold = threshold_override
    min_area = min_area_override
    source = "cli"

    if threshold is None or min_area is None:
        metrics_path = save_dir / "val_metrics.json"
        if metrics_path.exists():
            metrics = read_json(metrics_path)
            if threshold is None:
                threshold = float(metrics["threshold"])
            if min_area is None:
                min_area = int(metrics.get("min_area", 0))
            source = str(metrics_path)

    if threshold is None:
        threshold = float(cfg.get("threshold", 0.5))
        source = "config"
    if min_area is None:
        min_area = 0
        source = "config" if source == "cli" else source

    return float(threshold), int(min_area), source


def build_device(cfg):
    device_text = str(cfg.get("device", "auto")).strip().lower()
    if device_text == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available() and device_text in {"auto", "cuda"}:
        return torch.device("cuda")
    if device_text == "cuda":
        raise ValueError("CUDA was requested but is not available")
    return torch.device(device_text)


def save_grayscale(path, array, scale=255.0):
    ensure_dir(Path(path).parent)
    image = np.asarray(array, dtype=np.float32)
    image = np.clip(image * scale, 0, 255).astype(np.uint8)
    Image.fromarray(image, mode="L").save(path)


def color_overlay(image, gt_mask, pred_mask, alpha=0.45):
    base = image.astype(np.float32)
    gt_mask = gt_mask > 0
    pred_mask = pred_mask > 0
    gt_only = gt_mask & ~pred_mask
    pred_only = pred_mask & ~gt_mask
    overlap = gt_mask & pred_mask
    output = base.copy()
    colors = {
        "gt_only": np.asarray([0.0, 255.0, 0.0], dtype=np.float32),
        "pred_only": np.asarray([255.0, 0.0, 0.0], dtype=np.float32),
        "overlap": np.asarray([255.0, 220.0, 0.0], dtype=np.float32),
    }
    output[gt_only] = (1.0 - alpha) * output[gt_only] + alpha * colors["gt_only"]
    output[pred_only] = (1.0 - alpha) * output[pred_only] + alpha * colors["pred_only"]
    output[overlap] = (1.0 - alpha) * output[overlap] + alpha * colors["overlap"]
    return np.clip(output, 0, 255).astype(np.uint8)


def render_panel(image, gt_mask, pred_mask, prob_map, title):
    overlay = color_overlay(image, gt_mask, pred_mask)
    prob_rgb = np.zeros((*prob_map.shape, 3), dtype=np.uint8)
    prob_rgb[..., 0] = np.clip(prob_map * 255.0, 0, 255).astype(np.uint8)
    prob_rgb[..., 1] = np.clip((1.0 - np.abs(prob_map - 0.5) * 2.0) * 90.0, 0, 255).astype(np.uint8)
    prob_rgb[..., 2] = np.clip((1.0 - prob_map) * 90.0, 0, 255).astype(np.uint8)

    parts = [Image.fromarray(image), Image.fromarray(overlay), Image.fromarray(prob_rgb)]
    width = sum(part.width for part in parts)
    height = max(part.height for part in parts) + 34
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 9), title, fill=(0, 0, 0))
    x = 0
    for part in parts:
        canvas.paste(part, (x, 34))
        x += part.width
    return canvas


def write_csv(path, rows, fieldnames):
    ensure_dir(Path(path).parent)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    cfg = load_stage_config(resolve_path(args.config), "stage2")
    dataset_root = resolve_path(args.dataset_root)
    output_dir = resolve_path(args.output_dir)
    ensure_dir(output_dir)

    save_dir = resolve_path(cfg["save_dir"])
    checkpoint_path = resolve_path(args.checkpoint) if args.checkpoint else save_dir / "best_stage2.pt"
    threshold, min_area, postprocess_source = load_postprocess_params(
        cfg,
        save_dir,
        threshold_override=args.threshold,
        min_area_override=args.min_area,
    )

    rows = build_rows(dataset_root, args.image)
    image_size = resolve_stage2_image_size(cfg)
    device = build_device(cfg)
    dataset = ROIDataset(rows, image_size=image_size, transform=build_stage2_eval_transform(image_size, cfg=cfg))

    if stage2_uses_native_size(cfg):
        loader = DataLoader(
            dataset,
            batch_sampler=build_same_size_batch_sampler(
                rows=rows,
                cfg=cfg,
                default_batch_size=1,
                shuffle=False,
                seed=int(cfg.get("seed", 42)),
            ),
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )
    else:
        loader = DataLoader(
            dataset,
            batch_size=max(1, int(args.batch_size)),
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )

    model = build_model_from_config(cfg)
    model.to(device)
    load_checkpoint(checkpoint_path, model, map_location=device)

    predictions = predict_on_loader(
        model,
        loader,
        device,
        progress_desc="Selected inference",
        amp_enabled=bool(cfg.get("amp", True)),
    )

    row_by_sample = {row["sample_id"]: row for row in rows}
    summary_rows = []
    for item in predictions:
        sample_id = str(item["sample_id"])
        row = row_by_sample[sample_id]
        raw_image = read_image_rgb(row["image_path"])
        gt_mask = read_mask_binary(row["mask_path"]) if row["mask_path"] else np.zeros(raw_image.shape[:2], dtype=np.uint8)
        if image_size is not None:
            gt_mask = resize_mask(gt_mask, image_size)
            image_for_overlay = np.asarray(Image.fromarray(raw_image).resize((gt_mask.shape[1], gt_mask.shape[0]), Image.BILINEAR))
        else:
            image_for_overlay = raw_image

        prob_map = logits_to_probs(item["logits"]).squeeze()
        pred_mask = probs_to_binary_mask(prob_map, threshold=threshold, min_area=min_area)
        is_labeled = bool(row["mask_path"])
        dice = dice_score(pred_mask, gt_mask) if is_labeled else None
        iou = iou_score(pred_mask, gt_mask) if is_labeled else None
        pred_pixels = int(pred_mask.sum())
        gt_pixels = int(gt_mask.sum()) if is_labeled else 0
        largest_area = int(largest_component_area(pred_mask))
        max_prob = float(np.max(prob_map))
        stem = safe_stem(sample_id)

        mask_path = output_dir / "masks" / f"{stem}.png"
        prob_path = output_dir / "prob_maps" / f"{stem}.png"
        overlay_path = output_dir / "overlays" / f"{stem}.png"
        panel_path = output_dir / "panels" / f"{stem}.png"

        save_grayscale(mask_path, pred_mask)
        save_grayscale(prob_path, prob_map)
        ensure_dir(overlay_path.parent)
        ensure_dir(panel_path.parent)
        Image.fromarray(color_overlay(image_for_overlay, gt_mask, pred_mask)).save(overlay_path)
        render_panel(
            image_for_overlay,
            gt_mask,
            pred_mask,
            prob_map,
            f"{sample_id} dice={dice if dice is not None else 'NA'} maxp={max_prob:.3f}",
        ).save(panel_path)

        summary_rows.append(
            {
                "sample_id": sample_id,
                "image_path": row["image_path"],
                "mask_path": row["mask_path"],
                "sample_type": row["sample_type"],
                "source_split": row["source_split"],
                "device": row["device"],
                "threshold": threshold,
                "min_area": min_area,
                "gt_pixels": gt_pixels,
                "pred_pixels": pred_pixels,
                "largest_component_area": largest_area,
                "max_prob": max_prob,
                "dice": "" if dice is None else float(dice),
                "iou": "" if iou is None else float(iou),
                "mask_output": str(mask_path),
                "prob_output": str(prob_path),
                "overlay_output": str(overlay_path),
                "panel_output": str(panel_path),
            }
        )

    fieldnames = [
        "sample_id",
        "image_path",
        "mask_path",
        "sample_type",
        "source_split",
        "device",
        "threshold",
        "min_area",
        "gt_pixels",
        "pred_pixels",
        "largest_component_area",
        "max_prob",
        "dice",
        "iou",
        "mask_output",
        "prob_output",
        "overlay_output",
        "panel_output",
    ]
    write_csv(output_dir / "summary.csv", summary_rows, fieldnames)
    save_json(
        output_dir / "run_info.json",
        {
            "config": str(resolve_path(args.config)),
            "checkpoint": str(checkpoint_path),
            "dataset_root": str(dataset_root),
            "output_dir": str(output_dir),
            "threshold": threshold,
            "min_area": min_area,
            "postprocess_source": postprocess_source,
            "device": str(device),
            "images": args.image,
        },
    )
    print(
        {
            "output_dir": str(output_dir),
            "summary": str(output_dir / "summary.csv"),
            "threshold": threshold,
            "min_area": min_area,
            "count": len(summary_rows),
        }
    )


if __name__ == "__main__":
    main()
