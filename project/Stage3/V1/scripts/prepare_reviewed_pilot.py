"""Export reviewed Stage 2 polygons and assign an explicit specimen split."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
INDEPENDENT_SPLIT = ROOT.parents[1] / "Stage2/V1/annotation/independent_review/specimen_split.csv"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--frame-index", type=Path, required=True)
    parser.add_argument("--frames-root", type=Path, required=True)
    parser.add_argument("--specimen-split", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--test-only", action="store_true", help="Export a test batch saved by independent review")
    return parser.parse_args()


def main():
    args = parse_args()
    out = args.output_dir.resolve()
    masks_dir = out / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)

    annotations = json.loads(args.annotations.read_text(encoding="utf-8"))
    with args.frame_index.open(encoding="utf-8-sig", newline="") as handle:
        frame_index = {row["sample_id"]: row for row in csv.DictReader(handle)}
    with args.specimen_split.open(encoding="utf-8-sig", newline="") as handle:
        split_rows = list(csv.DictReader(handle))
    specimen_splits = {row["specimen"]: row["split"] for row in split_rows}
    if len(specimen_splits) != len(split_rows):
        raise ValueError("Each specimen must appear exactly once in the split file")
    if set(specimen_splits.values()) - {"train", "val", "test"}:
        raise ValueError("Specimen split values must be train, val, or test")
    if args.test_only:
        if set(specimen_splits.values()) != {"test"}:
            raise ValueError("An independent test batch requires a test-only specimen split")
        if not annotations.get("submitted_at") or annotations.get("frames", {}).keys() != frame_index.keys():
            raise ValueError("Submit a decision for every frame in the independent review before exporting")
    if INDEPENDENT_SPLIT.is_file():
        with INDEPENDENT_SPLIT.open(encoding="utf-8-sig", newline="") as handle:
            reserved = {row["specimen"] for row in csv.DictReader(handle)}
        if any(specimen_splits.get(specimen) in {"train", "val"} for specimen in reserved):
            raise ValueError("Keep independent-review specimens out of training and validation")

    rows = []
    flagged = []
    for sample_id, label in annotations["frames"].items():
        index_row = frame_index.get(sample_id)
        if index_row is None:
            raise ValueError(f"Frame is missing from the index: {sample_id}")
        specimen = index_row["specimen"]
        if specimen not in specimen_splits:
            raise ValueError(f"Specimen is missing from the split file: {specimen}")
        decision = label["decision"]
        if decision == "review":
            flagged.append({"sample_id": sample_id, "specimen": specimen, "note": label.get("note", "")})
            continue
        if decision not in {"crack", "empty"}:
            raise ValueError(f"Unexpected annotation decision for {sample_id}: {decision}")
        if decision == "crack" and not label.get("regions"):
            raise ValueError(f"Crack frame has no polygon regions: {sample_id}")

        image_path = (args.frames_root / index_row["image"]).resolve()
        with Image.open(image_path) as image_file:
            image = image_file.convert("RGB")
        expected_size = (int(index_row["width"]), int(index_row["height"]))
        if image.size != expected_size:
            raise ValueError(f"Image size does not match index for {sample_id}: {image.size}")
        mask = Image.new("L", image.size, 0)
        draw = ImageDraw.Draw(mask)
        for region in label.get("regions", []):
            if len(region) < 3:
                raise ValueError(f"Polygon has fewer than 3 points: {sample_id}")
            if any(x < 0 or y < 0 or x >= image.width or y >= image.height for x, y in region):
                raise ValueError(f"Polygon is outside image bounds: {sample_id}")
            draw.polygon([tuple(point) for point in region], fill=255)
        if decision == "crack" and not mask.getbbox():
            raise ValueError(f"Crack annotation produced an empty mask: {sample_id}")
        if decision == "empty" and mask.getbbox():
            raise ValueError(f"Normal annotation produced a non-empty mask: {sample_id}")

        mask_path = masks_dir / f"{sample_id}.png"
        mask.save(mask_path)
        rows.append({
            "sample_id": sample_id,
            "image_path": str(image_path),
            "image_name": image_path.name,
            "mask_path": str(mask_path),
            "is_labeled": True,
            "sample_type": "defect" if decision == "crack" else "normal",
            "specimen": specimen,
            "view": index_row["view"],
            "split": specimen_splits[specimen],
            "decision": decision,
            "video": index_row["video"],
            "frame_index": index_row["frame_index"],
            "time_seconds": index_row["time_seconds"],
        })
        if args.test_only:
            rows[-1]["annotation_mode"] = "independent"

    if not rows:
        raise ValueError("No decided annotations were available")
    row_fields = list(rows[0])
    with (out / "manifest_all.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=row_fields)
        writer.writeheader()
        writer.writerows(rows)
    if not args.test_only:
        train_val = [row for row in rows if row["split"] in {"train", "val"}]
        with (out / "manifest_train_val.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=row_fields)
            writer.writeheader()
            writer.writerows(train_val)
    for split in (("test",) if args.test_only else ("train", "val", "test")):
        selected = [row for row in rows if row["split"] == split]
        if split != "test" and not selected:
            raise ValueError(f"The {split} specimen group has no decided annotations")
        with (out / f"manifest_{split}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=row_fields)
            writer.writeheader()
            writer.writerows(selected)
    with (out / "flagged_frames.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = ["sample_id", "specimen", "note"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(flagged)

    summary = {
        "source_revision": annotations.get("revision"),
        "decided_frames": len(rows),
        "flagged_frames": len(flagged),
        "specimens_by_split": {
            split: sorted(specimen for specimen, value in specimen_splits.items() if value == split)
            for split in ("train", "val", "test")
        },
        "rows_by_split": {
            split: sum(row["split"] == split for row in rows)
            for split in ("train", "val", "test")
        },
        "annotation_source": str(args.annotations.resolve()),
        "output_dir": str(out),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
