"""Generate editable Stage 2 review drafts using Yang's original M4."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import torch
from PIL import Image

from run_stage2_video import ROOT, infer_frame, load_model

SCREEN = ROOT / "outputs" / "cycle_screen_20261122"
REVIEW = ROOT / "annotation" / "cycle_review"


def editable_regions(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regions = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) < 1:
            break
        if len(contour) > 2000:
            contour = cv2.approxPolyDP(contour, 0.5, True)
        if len(contour) > 2000:
            raise ValueError("A proposal exceeds the editor's polygon vertex limit")
        if len(contour) >= 3 and cv2.contourArea(contour) >= 1:
            regions.append(contour[:, 0].tolist())
        if len(regions) == 100:
            break
    return regions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(6)
    cv2.setNumThreads(1)
    output = ROOT / "outputs" / "m4_review_proposals"
    cfg, device, model, _, report = load_model(
        ROOT / "config" / "m4_video.yaml", ROOT / "models" / "m4_best_stage2.pt",
        args.device, output / "verification",
    )
    threshold = float(cfg["threshold"])
    min_area = int(cfg["min_area"])
    with (SCREEN / "frames.csv").open(encoding="utf-8-sig", newline="") as handle:
        frames = list(csv.DictReader(handle))
    suggestions = {}
    for i, row in enumerate(frames, 1):
        path = SCREEN / row["image"]
        size = (int(row["width"]), int(row["height"]))
        with Image.open(path) as source:
            if source.size != size:
                raise ValueError(f"Unexpected frame dimensions: {path}")
            rgb = np.asarray(source.convert("RGB"))
        _, _, _, mask = infer_frame(model, device, cfg, rgb, 0, threshold, min_area)
        suggestions[path.stem] = {"regions": editable_regions(mask)}
        if i == 1 or i % 25 == 0 or i == len(frames):
            print(f"Generated {i}/{len(frames)} M4 drafts", flush=True)
    if len(suggestions) != len(frames) or not suggestions:
        raise ValueError("Expected one proposal per unique frame")
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=REVIEW, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(suggestions, handle, separators=(",", ":"))
            handle.close()
            temporary.replace(REVIEW / "suggestions.json")
        finally:
            temporary.unlink(missing_ok=True)
    summary = {
        "model": report["model_name"],
        "checkpoint_sha256": report["checkpoint_sha256"],
        "threshold": threshold,
        "min_area": min_area,
        "max_side": 0,
        "frames": len(frames),
        "frames_with_regions": sum(bool(entry["regions"]) for entry in suggestions.values()),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
