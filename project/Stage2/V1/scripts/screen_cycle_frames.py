"""Sample recurring, side-visible contact wire poses for human review."""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

PROJECT = Path(__file__).resolve().parents[1]
RAILWAY = PROJECT.parents[2]
VIDEO_ROOT = RAILWAY / "source/2/vedio"


def features(image):
    small = cv2.resize(image, (90, 160), interpolation=cv2.INTER_AREA)
    roi = small[29:144, 22:68]
    blue, green, red = roi.astype(np.float32).transpose(2, 0, 1)
    copper = np.clip((red - blue - 12) / 40, 0, 1) * (red > 42) * (green > 20)
    hit = (copper > 0.30).astype(np.uint8)
    connected = cv2.morphologyEx(hit, cv2.MORPH_CLOSE, np.ones((5, 3), np.uint8))
    _, _, stats, centers = cv2.connectedComponentsWithStats(connected)
    best = 0.0
    for (_, y, w, h, area), (cx, _) in zip(stats[1:], centers[1:]):
        if h < 30 or w < 3 or area < 90 or h / w < 1.55:
            continue
        center_weight = 1 - 0.45 * abs(cx - 22.5) / 22.5
        reaches_bend = min(1.0, (y + h) / 88)
        best = max(best, h / roi.shape[0] * math.sqrt(area / (w * h)) * center_weight * reaches_bend)
    white = np.mean(np.min(roi[65:108, 5:-5], axis=2) >= 220)
    signature = cv2.resize(copper.astype(np.float32), (10, 19), interpolation=cv2.INTER_AREA).ravel()
    return signature, best * (1 - min(0.6, 3 * white)), best, white


def estimate_period(signatures, step, fps, first, last):
    series = signatures[first:last]
    if len(series) < 36:
        return None
    centered = series - np.mean(series, axis=0)
    lo = max(2, round(0.75 * fps / step))
    hi = min(round(7.0 * fps / step), len(centered) // 3)
    scores = {}
    for k in range(lo - 1, hi + 2):
        early, late = centered[:-k], centered[k:]
        denom = float(np.linalg.norm(early) * np.linalg.norm(late))
        scores[k] = float(np.sum(early * late) / denom) if denom else 0
    peaks = [(k, scores[k]) for k in range(lo, hi + 1)
             if scores[k] >= scores[k - 1] and scores[k] > scores[k + 1]]
    if not peaks:
        return None
    best = max(value for _, value in peaks)
    choices = [(k, value) for k, value in peaks if value >= max(0.36, best - 0.11)]
    if not choices:
        return None
    lag, score = choices[0]
    left, middle, right = (scores[lag + offset] for offset in (-1, 0, 1))
    curvature = left - 2 * middle + right
    refined = lag + (0.5 * (left - right) / curvature if curvature else 0)
    return refined, score


def choose_frames(signatures, quality, fps, step, limit):
    # Use the middle of the clip to estimate the period, away from setup and removal.
    first, last = round(len(quality) * .18), round(len(quality) * .83)
    estimated = estimate_period(signatures, step, fps, first, last)
    if estimated is None:
        return None, [], "period_uncertain"
    period, strength = estimated
    active = np.arange(first, last)
    anchor = int(active[np.argmax(quality[active])])
    if quality[anchor] < .30:
        return (period, strength), [], "side_view_uncertain"
    anchor_signature = signatures[anchor]
    differences = np.mean((signatures - anchor_signature) ** 2, axis=1)
    radius = max(1, round(period * .18))
    bounds = (round(len(quality) * .12), round(len(quality) * .88))
    selected = []
    last_index = None
    start_cycle = math.ceil((bounds[0] - anchor) / period)
    end_cycle = math.floor((bounds[1] - anchor) / period)
    for cycle in range(start_cycle, end_cycle + 1):
        center = round(anchor + cycle * period)
        indices = np.arange(max(bounds[0], center - radius), min(bounds[1], center + radius + 1))
        if not len(indices):
            continue
        ranked = quality[indices] - 3.0 * differences[indices]
        point = int(indices[np.argmax(ranked)])
        if (quality[point] < max(.28, quality[anchor] * .67) or differences[point] > .085
                or (last_index is not None and point - last_index < period * .5)):
            continue
        selected.append((point, cycle, point - center, float(differences[point])))
        last_index = point
    if len(selected) < 3:
        return (period, strength), [], "pose_not_repeated"
    if len(selected) > limit:
        selected = [selected[i] for i in np.linspace(0, len(selected) - 1, limit).round().astype(int)]
    return (period, strength), selected, "screened"


def screen_video(video, out, maximum):
    steps = []
    capture = cv2.VideoCapture(str(video))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    sample, view, batch = video.parent.name, video.stem, video.parent.parent.name
    summary = {"specimen": sample, "view": view, "capture_set": batch,
               "video": video.relative_to(RAILWAY).as_posix(), "fps": round(fps, 4)}
    if not capture.isOpened() or not np.isfinite(fps) or fps <= 0:
        capture.release()
        return {**summary, "status": "unreadable", "selected": 0}, []
    step = max(1, round(fps / 10))
    i = 0
    while capture.grab():
        if i % step == 0:
            ok, image = capture.retrieve()
            if not ok:
                break
            steps.append(features(image))
        i += 1
    capture.release()
    summary["decoded_frames"] = i
    if not steps:
        return {**summary, "status": "unreadable", "selected": 0}, []
    signatures = np.asarray([x[0] for x in steps])
    quality = np.asarray([x[1] for x in steps])
    estimated, chosen, status = choose_frames(signatures, quality, fps, step, maximum)
    period, score = estimated if estimated else (0.0, 0.0)
    summary.update(status=status, period_seconds=round(period * step / fps, 3) if estimated else "",
                   repeat_correlation=round(score, 3) if estimated else "", selected=0)
    results = []
    if chosen:
        capture = cv2.VideoCapture(str(video))
        for point, cycle, offset, distance in chosen:
            frame_index = point * step
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok or abs(capture.get(cv2.CAP_PROP_POS_FRAMES) - (frame_index + 1)) > 0.5:
                summary["status"] = "partial_frame_read"
                continue
            image_name = f"{batch}_{sample}_{view}_f{frame_index:07d}.jpg"
            image_path = out / "frames" / image_name
            if not cv2.imwrite(str(image_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise OSError(f"Could not write {image_path}")
            results.append({
                **{key: summary[key] for key in ("specimen", "view", "capture_set", "video", "fps", "period_seconds", "repeat_correlation")},
                "image": f"frames/{image_name}", "frame_index": frame_index, "time_seconds": round(frame_index / fps, 3),
                "cycle_offset_from_reference": cycle, "adjustment_frames": offset * step, "pose_distance": round(distance, 4),
                "side_score": round(float(quality[point]), 3), "width": frame.shape[1], "height": frame.shape[0],
                "review": "unreviewed",
            })
        capture.release()
    summary["selected"] = len(results)
    return summary, results


def write_csv(path, records, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def make_sheets(out, records):
    font_path = Path("C:/Windows/Fonts/calibri.ttf")
    font = ImageFont.truetype(str(font_path), 16) if font_path.is_file() else ImageFont.load_default()
    sheet_dir = out / "previews"
    sheet_dir.mkdir()
    for start in range(0, len(records), 20):
        page = records[start:start + 20]
        canvas = Image.new("RGB", (1150, math.ceil(len(page) / 5) * 236), "#f4f6f5")
        draw = ImageDraw.Draw(canvas)
        for index, row in enumerate(page):
            x, y = index % 5 * 230, index // 5 * 236
            with Image.open(out / row["image"]) as frame:
                preview = ImageOps.contain(frame, (220, 196))
                canvas.paste(preview, (x + (230 - preview.width) // 2, y))
            draw.text((x + 9, y + 199), f"{row['specimen']} {row['view']}  {row['time_seconds']:.2f}s", font=font, fill="#1a3431")
            draw.text((x + 9, y + 216), f"Frame {row['frame_index']}  |  Cycle {row['cycle_offset_from_reference']:+d}", font=font, fill="#40504d")
        canvas.save(sheet_dir / f"sheet_{start // 20 + 1:03d}.jpg", quality=92)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--specimens", nargs="+")
    parser.add_argument("--per-video", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.per_video < 3 or args.workers < 1:
        parser.error("Use at least three candidates per video and at least one worker.")
    videos = sorted(path for path in VIDEO_ROOT.rglob("*.mp4")
                    if args.specimens is None or path.parent.name in args.specimens)
    if not videos:
        parser.error("No source videos match.")
    out = args.out.resolve()
    if not out.is_relative_to(PROJECT / "outputs"):
        parser.error("Use a new directory under the Stage 2 outputs folder.")
    out.mkdir(parents=True)
    (out / "frames").mkdir()
    cv2.setNumThreads(1)
    summaries, records = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for summary, frames in pool.map(lambda video: screen_video(video, out, args.per_video), videos):
            print(summary["specimen"], summary["view"], summary["status"], summary.get("period_seconds"), len(frames), flush=True)
            summaries.append(summary)
            records.extend(frames)
    write_csv(out / "videos.csv", summaries, list(dict.fromkeys(key for row in summaries for key in row)))
    write_csv(out / "frames.csv", records, list(dict.fromkeys(key for row in records for key in row)) or ["image"])
    make_sheets(out, records)
    print(Counter(row["status"] for row in summaries), f"{len(records)} frames", flush=True)


if __name__ == "__main__":
    main()
