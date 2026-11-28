"""Read-only audit for dataset_crack_normal_unet_811.

The source dataset is never modified.  Reports are written under the V2
project output directory so the audit can be repeated outside Codex.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def find_default_dataset_root() -> Path:
    """Find the shared CV_Railway/source directory from V2 or Stage1/V2."""
    candidates = [parent / "source" / "dataset_crack_normal_unet_811" for parent in [PROJECT_ROOT, *PROJECT_ROOT.parents]]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return PROJECT_ROOT.parents[1] / "source" / "dataset_crack_normal_unet_811"


DEFAULT_DATASET_ROOT = find_default_dataset_root()
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "dataset_audit"


def parse_args():
    parser = argparse.ArgumentParser(description="Audit the 8/1/1 U-Net dataset without changing it")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def safe_dataset_path(root: Path, relative: str) -> Path:
    if not str(relative).strip():
        return Path()
    candidate = (root / str(relative).replace("/", "\\")).resolve()
    root_resolved = root.resolve()
    if candidate != root_resolved and root_resolved not in candidate.parents:
        raise ValueError(f"manifest path escapes dataset root: {relative}")
    return candidate


def main():
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    manifest_path = dataset_root / "manifest.csv"
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not dataset_root.is_dir():
        raise FileNotFoundError(dataset_root)
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)

    counts = Counter()
    source_counts = Counter()
    split_label_counts = Counter()
    dimensions = Counter()
    dimension_by_split = defaultdict(Counter)
    errors = []
    warnings = []
    rows_checked = 0
    mask_positive_pixels = []
    crack_annotation_count = 0
    normal_nonempty_masks = []

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "split", "label", "source_dataset", "image_relative_path",
            "mask_relative_path", "annotation_relative_path", "image_width", "image_height",
        }
        missing_columns = sorted(required - set(reader.fieldnames or []))
        if missing_columns:
            errors.append({"kind": "missing_columns", "columns": missing_columns})

        for line_number, row in enumerate(reader, start=2):
            rows_checked += 1
            split = str(row.get("split", "")).strip().lower()
            label = str(row.get("label", "")).strip().lower()
            source = str(row.get("source_dataset", "")).strip().lower()
            counts[split] += 1
            source_counts[source] += 1
            split_label_counts[f"{split}/{label}"] += 1

            try:
                declared_w = int(row.get("image_width", ""))
                declared_h = int(row.get("image_height", ""))
            except ValueError:
                errors.append({"line": line_number, "kind": "invalid_declared_dimensions"})
                continue

            try:
                image_path = safe_dataset_path(dataset_root, row.get("image_relative_path", ""))
                mask_path = safe_dataset_path(dataset_root, row.get("mask_relative_path", ""))
                annotation_path = safe_dataset_path(dataset_root, row.get("annotation_relative_path", ""))
            except ValueError as exc:
                errors.append({"line": line_number, "kind": "unsafe_path", "message": str(exc)})
                continue

            if not image_path.is_file():
                errors.append({"line": line_number, "kind": "missing_image", "path": str(image_path)})
                continue
            if not mask_path.is_file():
                errors.append({"line": line_number, "kind": "missing_mask", "path": str(mask_path)})
                continue

            try:
                with Image.open(image_path) as image:
                    image_w, image_h = image.size
                with Image.open(mask_path) as mask_image:
                    mask_w, mask_h = mask_image.size
                    mask = mask_image.convert("L")
                    positive_pixels = int((np.asarray(mask) > 0).sum())
            except Exception as exc:  # noqa: BLE001 - report corrupt files and continue
                errors.append({"line": line_number, "kind": "image_read_error", "message": repr(exc)})
                continue

            dimensions[f"{image_w}x{image_h}"] += 1
            dimension_by_split[split][f"{image_w}x{image_h}"] += 1
            mask_positive_pixels.append(positive_pixels)

            if (image_w, image_h) != (declared_w, declared_h):
                errors.append({
                    "line": line_number,
                    "kind": "image_dimension_mismatch",
                    "declared": [declared_w, declared_h],
                    "actual": [image_w, image_h],
                })
            if (mask_w, mask_h) != (image_w, image_h):
                errors.append({
                    "line": line_number,
                    "kind": "mask_dimension_mismatch",
                    "image": [image_w, image_h],
                    "mask": [mask_w, mask_h],
                })

            if label == "crack":
                if not annotation_path.is_file():
                    errors.append({"line": line_number, "kind": "missing_crack_annotation"})
                else:
                    crack_annotation_count += 1
                    try:
                        json.loads(annotation_path.read_text(encoding="utf-8"))
                    except Exception as exc:  # noqa: BLE001
                        errors.append({"line": line_number, "kind": "invalid_crack_annotation", "message": repr(exc)})
            elif label == "normal":
                if str(row.get("annotation_relative_path", "")).strip():
                    warnings.append({"line": line_number, "kind": "normal_has_annotation_path"})
                if positive_pixels > 0:
                    normal_nonempty_masks.append({"line": line_number, "positive_pixels": positive_pixels})
            else:
                warnings.append({"line": line_number, "kind": "unexpected_label", "label": label})

    declared_summary_path = dataset_root / "summary.json"
    declared_summary = {}
    if declared_summary_path.is_file():
        try:
            declared_summary = json.loads(declared_summary_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            warnings.append({"kind": "invalid_summary_json", "message": repr(exc)})

    report = {
        "dataset_root": str(dataset_root),
        "manifest": str(manifest_path),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "rows_checked": rows_checked,
        "split_counts": dict(sorted(counts.items())),
        "source_counts": dict(sorted(source_counts.items())),
        "split_label_counts": dict(sorted(split_label_counts.items())),
        "image_dimensions": dict(sorted(dimensions.items())),
        "image_dimensions_by_split": {key: dict(sorted(value.items())) for key, value in sorted(dimension_by_split.items())},
        "crack_annotation_count": crack_annotation_count,
        "normal_nonempty_mask_count": len(normal_nonempty_masks),
        "mask_positive_pixels_min": min(mask_positive_pixels) if mask_positive_pixels else None,
        "mask_positive_pixels_max": max(mask_positive_pixels) if mask_positive_pixels else None,
        "errors": errors,
        "warnings": warnings,
        "source_summary_json": declared_summary,
        "status": "PASS" if not errors and not normal_nonempty_masks else "FAIL",
    }

    report_path = output_dir / "audit.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    text_lines = [
        "dataset_crack_normal_unet_811 audit",
        f"dataset_root={dataset_root}",
        f"manifest={manifest_path}",
        f"manifest_sha256={report['manifest_sha256']}",
        f"rows_checked={rows_checked}",
        f"split_counts={dict(sorted(counts.items()))}",
        f"split_label_counts={dict(sorted(split_label_counts.items()))}",
        f"image_dimensions={dict(sorted(dimensions.items()))}",
        f"crack_annotation_count={crack_annotation_count}",
        f"normal_nonempty_mask_count={len(normal_nonempty_masks)}",
        f"errors={len(errors)}",
        f"warnings={len(warnings)}",
        f"status={report['status']}",
    ]
    (output_dir / "audit.txt").write_text("\n".join(text_lines) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("rows_checked", "split_counts", "split_label_counts", "errors", "warnings", "status")}, ensure_ascii=False, indent=2))

    if report["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
