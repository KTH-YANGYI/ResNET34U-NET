"""Evaluate the original M4 on the annotation page's submitted frames."""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from run_stage2_video import ROOT, infer_frame, load_model

ANNOTATION = ROOT / "annotation" / "meeting_pilot"


def manual_mask(size, regions):
    mask = Image.new("L", size)
    draw = ImageDraw.Draw(mask)
    for region in regions:
        draw.polygon([tuple(point) for point in region], fill=255)
    return mask


def comparison_image(rgb, reference, prediction):
    base = Image.fromarray(rgb)
    layers = [base]
    for mask, color in ((reference, (38, 224, 145)), (prediction, (255, 95, 66))):
        tinted = Image.blend(base, Image.new("RGB", base.size, color), 0.6)
        layers.append(Image.composite(tinted, base, Image.fromarray(mask.astype("uint8") * 255)))
    for layer in layers:
        layer.thumbnail((400, 650))
    width, height = layers[0].size
    panel = Image.new("RGB", (width * 3, height + 26), "white")
    draw = ImageDraw.Draw(panel)
    for index, (layer, title) in enumerate(zip(layers, ("Input", "Manual mask", "M4 prediction"))):
        panel.paste(layer, (index * width, 26))
        draw.text((index * width + 8, 7), title, fill="black")
    return panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotation-root", type=Path, default=ANNOTATION)
    parser.add_argument("--frames-root", type=Path)
    parser.add_argument("--submission", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-side", type=int, default=0, help="0 uses the full image")
    args = parser.parse_args()
    submission_path = args.submission or args.annotation_root / "annotation_store" / "submitted.json"
    if args.max_side < 0:
        parser.error("--max-side must be nonnegative")
    if not submission_path.is_file():
        parser.error("No submitted annotations. Choose Finish review on the annotation page.")
    submission = json.loads(submission_path.read_text(encoding="utf-8"))
    with (args.annotation_root / "frame_index.csv").open(encoding="utf-8-sig", newline="") as handle:
        index = {row["sample_id"]: row for row in csv.DictReader(handle)}
    confirmed = [(key, label) for key, label in submission["frames"].items() if label["decision"] in ("crack", "empty")]
    if not confirmed:
        parser.error("No evaluable frames. All submitted frames are flagged for review.")
    output = args.output or ROOT / "outputs" / ("reviewed_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    output.mkdir(parents=True)
    for name in ("manual_masks", "predicted_masks", "comparisons"):
        (output / name).mkdir()
    (output / "submission.json").write_text(json.dumps(submission, indent=2, ensure_ascii=False), encoding="utf-8")
    cfg, device, model, _, model_report = load_model(
        ROOT / "config" / "m4_video.yaml", ROOT / "models" / "m4_best_stage2.pt", "cpu", output / "verification"
    )
    threshold = float(cfg.get("threshold", 0.90))
    min_area = int(cfg.get("min_area", 0))
    results = []
    for key, label in confirmed:
        row = index[key]
        with Image.open((args.frames_root or args.annotation_root) / row["image"]) as source:
            image = source.convert("RGB")
        size = (int(row["width"]), int(row["height"]))
        if image.size != size:
            raise ValueError(f"Frame dimensions changed: {key}")
        manual = manual_mask(size, label["regions"])
        reference = np.asarray(manual) > 0
        rgb = np.asarray(image)
        _, _, _, mask = infer_frame(model, device, cfg, rgb, args.max_side, threshold, min_area)
        prediction = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST) > 0 if mask.shape != reference.shape else mask > 0
        ref_pixels, pred_pixels = int(reference.sum()), int(prediction.sum())
        overlap = int(np.count_nonzero(reference & prediction))
        manual.save(output / "manual_masks" / row["mask_filename"])
        Image.fromarray(prediction.astype("uint8") * 255).save(output / "predicted_masks" / row["mask_filename"])
        comparison_image(rgb, reference, prediction).save(output / "comparisons" / row["mask_filename"])
        results.append({
            **{field: row[field] for field in ("sample_id", "specimen", "view", "frame_index", "time_seconds", "video")},
            "decision": label["decision"], "manual_pixels": ref_pixels, "predicted_pixels": pred_pixels,
            "dice": 2 * overlap / (ref_pixels + pred_pixels) if ref_pixels else None,
            "iou": overlap / (ref_pixels + pred_pixels - overlap) if ref_pixels else None,
            "missed_pixels": ref_pixels - overlap, "extra_pixels": pred_pixels - overlap,
        })
        print(f"Evaluated {key}", flush=True)
    with (output / "per_frame.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    positive = [row for row in results if row["decision"] == "crack"]
    normal = [row for row in results if row["decision"] == "empty"]
    stats = {
        "reviewed_frames": len(results), "specimens": len({row["specimen"] for row in results}),
        "flagged_frames": sum(label["decision"] == "review" for label in submission["frames"].values()),
        "crack_frames": len(positive), "normal_frames": len(normal),
        "mean_crack_dice": float(np.mean([row["dice"] for row in positive])) if positive else None,
        "mean_crack_iou": float(np.mean([row["iou"] for row in positive])) if positive else None,
        "normal_frames_with_prediction": sum(row["predicted_pixels"] > 0 for row in normal),
        "normal_frame_false_positive_rate": sum(row["predicted_pixels"] > 0 for row in normal) / len(normal) if normal else None,
        "threshold": threshold, "min_area": min_area, "max_side": args.max_side,
        "checkpoint_sha256": model_report["checkpoint_sha256"], "submission_revision": submission["revision"],
    }
    (output / "metrics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
