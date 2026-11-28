from __future__ import annotations

import argparse
import csv
import math
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


COMPONENT_COLUMNS = [
    "image_name",
    "component_id",
    "bbox_xmin",
    "bbox_ymin",
    "bbox_xmax",
    "bbox_ymax",
    "area_px",
    "horizontal_max_length_px",
    "skeleton_length_px",
    "mean_width_px",
    "max_width_px",
    "skeleton_pixel_count",
]

IMAGE_COLUMNS = [
    "image_name",
    "component_count",
    "total_foreground_area_px",
    "image_max_horizontal_length_px",
    "image_max_width_px",
    "max_horizontal_length_component_id",
    "max_width_component_id",
    "total_skeleton_length_px",
]

SUMMARY_COLUMNS = [
    "sample_id",
    "image_path",
    "mask_path",
    "source_split",
    "threshold",
    "min_area",
    "gt_pixels",
    "pred_pixels",
    "dice",
    "iou",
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Measure geometry for binary inference masks. This is a dependency-light "
            "companion to ../segment/extract_skeleton_metrics.py for already predicted masks."
        )
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--summary-csv", type=Path, default=None)
    parser.add_argument("--mask-value", type=int, default=255)
    parser.add_argument("--min-component-area", type=int, default=48)
    return parser.parse_args()


def ensure_dirs(output_dir: Path) -> dict[str, Path]:
    dirs = {
        "root": output_dir,
        "skeleton": output_dir / "skeleton",
        "width_map": output_dir / "width_map",
        "preview": output_dir / "preview",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def find_masks(input_dir: Path) -> list[Path]:
    ignored = ("_skeleton.png", "_overlay.png")
    return sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() == ".png" and not path.name.endswith(ignored)
    )


def load_mask(path: Path, mask_value: int) -> np.ndarray:
    array = np.array(Image.open(path).convert("L"))
    return array == mask_value


def connected_components(mask: np.ndarray, min_area: int) -> list[dict[str, object]]:
    visited = np.zeros(mask.shape, dtype=bool)
    components: list[dict[str, object]] = []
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

        if len(ys) < min_area:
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


def width_values_for_skeleton(mask_with_border: np.ndarray, skeleton: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ys, xs = np.nonzero(skeleton)
    if ys.size == 0:
        return ys, xs, np.zeros((0,), dtype=np.float32)

    widths = np.empty(ys.size, dtype=np.float32)
    for index, (y, x) in enumerate(zip(ys.tolist(), xs.tolist(), strict=False)):
        widths[index] = 2.0 * distance_to_background(mask_with_border, y, x)
    return ys, xs, widths


def build_preview(mask: np.ndarray, skeleton: np.ndarray, component_rows: list[dict[str, object]]) -> Image.Image:
    base = np.zeros((*mask.shape, 3), dtype=np.uint8)
    base[mask] = (255, 255, 255)
    base[skeleton] = (255, 0, 0)
    image = Image.fromarray(base)
    draw = ImageDraw.Draw(image)

    for row in component_rows:
        xmin = int(row["bbox_xmin"])
        ymin = int(row["bbox_ymin"])
        xmax = int(row["bbox_xmax"])
        ymax = int(row["bbox_ymax"])
        component_id = int(row["component_id"])
        draw.rectangle([(xmin, ymin), (xmax, ymax)], outline=(0, 255, 0), width=1)
        draw.text((xmin, max(0, ymin - 10)), str(component_id), fill=(255, 255, 0))

    return image


def write_csv(path: Path, rows: list[dict[str, object]], columns: list[str]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def load_summary(summary_csv: Path | None) -> dict[str, dict[str, str]]:
    if summary_csv is None or not summary_csv.exists():
        return {}

    with summary_csv.open(newline="") as handle:
        rows = list(csv.DictReader(handle))

    by_name: dict[str, dict[str, str]] = {}
    for row in rows:
        if row.get("sample_id"):
            by_name[f"{row['sample_id']}.png"] = row
        if row.get("mask_output"):
            by_name[Path(row["mask_output"]).name] = row
    return by_name


def merge_summary(rows: list[dict[str, object]], summary_by_name: dict[str, dict[str, str]]) -> list[dict[str, object]]:
    merged: list[dict[str, object]] = []
    for row in rows:
        summary = summary_by_name.get(str(row["image_name"]), {})
        merged_row = dict(row)
        for column in SUMMARY_COLUMNS:
            merged_row[column] = summary.get(column, "")
        merged.append(merged_row)
    return merged


def process(input_dir: Path, output_dir: Path, summary_csv: Path | None, mask_value: int, min_area: int) -> None:
    dirs = ensure_dirs(output_dir)
    summary_by_name = load_summary(summary_csv)
    component_rows: list[dict[str, object]] = []
    image_rows: list[dict[str, object]] = []

    for mask_path in find_masks(input_dir):
        mask = load_mask(mask_path, mask_value)
        components = connected_components(mask, min_area)
        filtered_mask = np.zeros(mask.shape, dtype=bool)
        full_skeleton = np.zeros(mask.shape, dtype=bool)
        width_map = np.zeros(mask.shape, dtype=np.float32)
        per_image_rows: list[dict[str, object]] = []

        for component_id, component in enumerate(components, start=1):
            ys = component["ys"]
            xs = component["xs"]
            ymin, xmin, ymax, xmax = component["bbox"]

            filtered_mask[ys, xs] = True
            crop = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=bool)
            crop[ys - ymin, xs - xmin] = True
            padded_crop = np.pad(crop, 1, mode="constant", constant_values=False)
            padded_skeleton = zhang_suen_skeleton(padded_crop)
            skeleton_crop = padded_skeleton[1:-1, 1:-1] & crop

            skeleton_y, skeleton_x, width_values = width_values_for_skeleton(
                padded_crop, padded_skeleton
            )
            inside = (
                (skeleton_y > 0)
                & (skeleton_y <= crop.shape[0])
                & (skeleton_x > 0)
                & (skeleton_x <= crop.shape[1])
            )
            skeleton_y = skeleton_y[inside] - 1
            skeleton_x = skeleton_x[inside] - 1
            width_values = width_values[inside]

            global_y = skeleton_y + ymin
            global_x = skeleton_x + xmin
            full_skeleton[global_y, global_x] = True
            width_map[global_y, global_x] = width_values

            row = {
                "image_name": mask_path.name,
                "component_id": component_id,
                "bbox_xmin": xmin,
                "bbox_ymin": ymin,
                "bbox_xmax": xmax,
                "bbox_ymax": ymax,
                "area_px": int(component["area"]),
                "horizontal_max_length_px": int(xmax - xmin + 1),
                "skeleton_length_px": skeleton_length_px(skeleton_crop),
                "mean_width_px": float(width_values.mean()) if width_values.size else 0.0,
                "max_width_px": float(width_values.max()) if width_values.size else 0.0,
                "skeleton_pixel_count": int(skeleton_crop.sum()),
            }
            component_rows.append(row)
            per_image_rows.append(row)

        if per_image_rows:
            max_horizontal = max(
                per_image_rows,
                key=lambda row: (row["horizontal_max_length_px"], -row["component_id"]),
            )
            max_width = max(
                per_image_rows,
                key=lambda row: (row["max_width_px"], -row["component_id"]),
            )
            image_rows.append(
                {
                    "image_name": mask_path.name,
                    "component_count": len(per_image_rows),
                    "total_foreground_area_px": int(filtered_mask.sum()),
                    "image_max_horizontal_length_px": int(max_horizontal["horizontal_max_length_px"]),
                    "image_max_width_px": float(max_width["max_width_px"]),
                    "max_horizontal_length_component_id": int(max_horizontal["component_id"]),
                    "max_width_component_id": int(max_width["component_id"]),
                    "total_skeleton_length_px": float(
                        sum(float(row["skeleton_length_px"]) for row in per_image_rows)
                    ),
                }
            )
        else:
            image_rows.append(
                {
                    "image_name": mask_path.name,
                    "component_count": 0,
                    "total_foreground_area_px": 0,
                    "image_max_horizontal_length_px": 0,
                    "image_max_width_px": 0.0,
                    "max_horizontal_length_component_id": "",
                    "max_width_component_id": "",
                    "total_skeleton_length_px": 0.0,
                }
            )

        Image.fromarray(full_skeleton.astype(np.uint8) * 255, mode="L").save(
            dirs["skeleton"] / f"{mask_path.stem}_skeleton.png"
        )
        np.save(dirs["width_map"] / f"{mask_path.stem}_width.npy", width_map)
        build_preview(filtered_mask, full_skeleton, per_image_rows).save(
            dirs["preview"] / f"{mask_path.stem}_overlay.png"
        )

    write_csv(dirs["root"] / "component_metrics.csv", component_rows, COMPONENT_COLUMNS)
    write_csv(dirs["root"] / "image_metrics.csv", image_rows, IMAGE_COLUMNS)

    if summary_by_name:
        write_csv(
            dirs["root"] / "component_metrics_with_inference.csv",
            merge_summary(component_rows, summary_by_name),
            COMPONENT_COLUMNS + SUMMARY_COLUMNS,
        )
        write_csv(
            dirs["root"] / "image_metrics_with_inference.csv",
            merge_summary(image_rows, summary_by_name),
            IMAGE_COLUMNS + SUMMARY_COLUMNS,
        )


def main() -> int:
    args = parse_args()
    process(
        input_dir=args.input_dir.resolve(),
        output_dir=args.output_dir.resolve(),
        summary_csv=args.summary_csv.resolve() if args.summary_csv else None,
        mask_value=args.mask_value,
        min_area=args.min_component_area,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
