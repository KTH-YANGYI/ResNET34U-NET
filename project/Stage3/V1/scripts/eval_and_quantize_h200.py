"""Portable H200/Linux evaluation + Static INT8 PTQ script.

Evaluates Original M4 FP32, Fine-tuned M4 FP32, Fine-tuned M4 INT8 (MinMax & Entropy)
on BOTH:
  1. New 70:30 Independent Test Set (143 frames, 18 held-out specimens) -- with skeleton geometry errors
  2. Yang Yi Old Test Set (80 frames) -- regression check
Calibration uses ONLY the 262 train frames (zero specimen overlap with test).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image

BUNDLE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUNDLE_ROOT / "code"))

from src.metrics import logits_to_probs, probs_to_binary_mask  # noqa: E402
from src.model import build_model_from_config  # noqa: E402
from src.trainer import load_checkpoint  # noqa: E402

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
FORWARD_NEIGHBORS = ((0, 1), (1, -1), (1, 0), (1, 1))


class LogitsOnlyWrapper(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)
        if isinstance(out, dict):
            return out.get("logits", out.get("main_logits", next(iter(out.values()))))
        return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def resize_for_model(rgb: np.ndarray, max_side: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    if max_side and max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        nh = max(32, int(round(h * scale / 32.0)) * 32)
        nw = max(32, int(round(w * scale / 32.0)) * 32)
    else:
        nh = max(32, int(round(h / 32.0)) * 32)
        nw = max(32, int(round(w / 32.0)) * 32)
    if (nh, nw) != (h, w):
        return cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return rgb


def preprocess_image(image_path: Path, max_side: int) -> tuple[np.ndarray, np.ndarray]:
    with Image.open(image_path) as img:
        rgb = np.asarray(img.convert("RGB"))
    prepared = resize_for_model(rgb, max_side)
    arr = ((prepared.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None, ...]
    return rgb, np.ascontiguousarray(arr, dtype=np.float32)


class ManifestCalibrationReader(CalibrationDataReader):
    def __init__(self, rows: list[dict], manifest_dir: Path, max_side: int, input_name: str):
        self.rows = rows
        self.manifest_dir = manifest_dir
        self.max_side = max_side
        self.input_name = input_name
        self._iter = None

    def get_next(self):
        if self._iter is None:
            self._iter = iter(self.rows)
        row = next(self._iter, None)
        if row is None:
            return None
        _, arr = preprocess_image((self.manifest_dir / row["image_path"]).resolve(), self.max_side)
        return {self.input_name: arr}

    def rewind(self):
        self._iter = None


def export_to_onnx(ckpt_path: Path, out_onnx: Path, dummy_h: int = 512, dummy_w: int = 288) -> None:
    cfg = {
        "model_variant": "skipgate_d4d3",
        "pretrained": False,
        "allow_pretrained_fallback": False,
        "use_imagenet_normalize": True,
        "skip_attention_levels": ["d4", "d3"],
        "skip_attention_gamma_init": 0.0,
    }
    model = build_model_from_config(cfg).cpu()
    load_checkpoint(ckpt_path, model, map_location="cpu", strict=True)
    model.eval()
    wrapper = LogitsOnlyWrapper(model).eval()
    dummy = torch.randn(1, 3, dummy_h, dummy_w, dtype=torch.float32)
    export_kwargs = {
        "input_names": ["input"],
        "output_names": ["logits"],
        "dynamic_axes": {"input": {0: "batch", 2: "height", 3: "width"}, "logits": {0: "batch", 2: "height", 3: "width"}},
        "opset_version": 17,
        "do_constant_folding": True,
    }
    import inspect
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    torch.onnx.export(wrapper, dummy, str(out_onnx), **export_kwargs)
    onnx.checker.check_model(str(out_onnx))


def build_ort_session(onnx_path: Path, num_threads: int = 4) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = num_threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def compare_mask(target: np.ndarray, pred: np.ndarray) -> tuple[float, float, int, int]:
    t = target.astype(bool)
    p = pred.astype(bool)
    inter = int(np.count_nonzero(t & p))
    t_sum = int(t.sum())
    p_sum = int(p.sum())
    union = t_sum + p_sum - inter
    dice = 2.0 * inter / (t_sum + p_sum) if (t_sum + p_sum) else 1.0
    iou = inter / union if union else 1.0
    return dice, iou, t_sum, p_sum


def zhang_suen_skeleton_cropped(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return np.zeros_like(mask, dtype=bool)
    h, w = mask.shape
    y0, y1 = max(0, int(ys.min()) - 2), min(h, int(ys.max()) + 3)
    x0, x1 = max(0, int(xs.min()) - 2), min(w, int(xs.max()) + 3)
    skel = mask[y0:y1, x0:x1].astype(bool, copy=True)

    changed = True
    while changed:
        changed = False
        for step in (0, 1):
            padded = np.pad(skel, 1, mode="constant", constant_values=False)
            p2 = padded[:-2, 1:-1]
            p3 = padded[:-2, 2:]
            p4 = padded[1:-1, 2:]
            p5 = padded[2:, 2:]
            p6 = padded[2:, 1:-1]
            p7 = padded[2:, :-2]
            p8 = padded[1:-1, :-2]
            p9 = padded[:-2, :-2]
            nb = (
                p2.astype(np.uint8) + p3.astype(np.uint8) + p4.astype(np.uint8) + p5.astype(np.uint8)
                + p6.astype(np.uint8) + p7.astype(np.uint8) + p8.astype(np.uint8) + p9.astype(np.uint8)
            )
            tr = (
                (~p2 & p3).astype(np.uint8) + (~p3 & p4).astype(np.uint8)
                + (~p4 & p5).astype(np.uint8) + (~p5 & p6).astype(np.uint8)
                + (~p6 & p7).astype(np.uint8) + (~p7 & p8).astype(np.uint8)
                + (~p8 & p9).astype(np.uint8) + (~p9 & p2).astype(np.uint8)
            )
            if step == 0:
                rem = skel & (nb >= 2) & (nb <= 6) & (tr == 1) & ~(p2 & p4 & p6) & ~(p4 & p6 & p8)
            else:
                rem = skel & (nb >= 2) & (nb <= 6) & (tr == 1) & ~(p2 & p4 & p8) & ~(p2 & p6 & p8)
            if rem.any():
                skel[rem] = False
                changed = True
    out = np.zeros_like(mask, dtype=bool)
    out[y0:y1, x0:x1] = skel
    return out


def skeleton_length_px(skel: np.ndarray) -> float:
    ys, xs = np.nonzero(skel)
    if ys.size == 0:
        return 0.0
    h, w = skel.shape
    length = 0.0
    for dy, dx in FORWARD_NEIGHBORS:
        ny, nx = ys + dy, xs + dx
        valid = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
        cnt = int(np.count_nonzero(skel[ny[valid], nx[valid]]))
        length += cnt * (math.sqrt(2.0) if (dy and dx) else 1.0)
    return float(length)


def measure_mask_geometry(mask: np.ndarray, min_component_area: int = 10) -> dict[str, float]:
    binary = mask.astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    cleaned = np.zeros_like(binary, dtype=np.uint8)
    max_span = 0.0
    total_area = 0.0
    for cid in range(1, num_labels):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < min_component_area:
            continue
        cleaned[labels == cid] = 1
        total_area += area
        span = float(stats[cid, cv2.CC_STAT_WIDTH])
        if span > max_span:
            max_span = span
    if total_area == 0.0:
        return {"area_px": 0.0, "max_span_px": 0.0, "skeleton_length_px": 0.0, "mean_width_px": 0.0, "max_width_px": 0.0}
    skel = zhang_suen_skeleton_cropped(cleaned > 0)
    skel_len = skeleton_length_px(skel)
    dist = cv2.distanceTransform(cleaned, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    widths = 2.0 * dist[skel]
    return {
        "area_px": total_area,
        "max_span_px": max_span,
        "skeleton_length_px": skel_len,
        "mean_width_px": float(np.mean(widths)) if widths.size else 0.0,
        "max_width_px": float(np.max(widths)) if widths.size else 0.0,
    }


def summarize_geometry_errors(gt_list: list[dict[str, float]], pred_list: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    keys = ("area_px", "max_span_px", "skeleton_length_px", "mean_width_px", "max_width_px")
    summary = {}
    for k in keys:
        abs_errs, rel_errs = [], []
        for g, p in zip(gt_list, pred_list):
            gv, pv = g[k], p[k]
            ae = abs(pv - gv)
            abs_errs.append(ae)
            if gv > 0:
                rel_errs.append(100.0 * ae / gv)
        summary[k] = {
            "n": len(abs_errs),
            "mae": round(float(np.mean(abs_errs)), 2) if abs_errs else 0.0,
            "median_are_pct": round(float(np.median(rel_errs)), 2) if rel_errs else 0.0,
            "q1_are_pct": round(float(np.percentile(rel_errs, 25)), 2) if rel_errs else 0.0,
            "q3_are_pct": round(float(np.percentile(rel_errs, 75)), 2) if rel_errs else 0.0,
        }
    return summary


def evaluate_session(
    sess: ort.InferenceSession,
    rows: list[dict],
    manifest_dir: Path,
    max_side: int,
    threshold: float,
    compute_geometry: bool = False,
) -> tuple[dict, list[dict]]:
    input_name = sess.get_inputs()[0].name
    per_frame, latencies_ms, gt_geos, pred_geos = [], [], [], []
    if rows:
        _, warm_arr = preprocess_image((manifest_dir / rows[0]["image_path"]).resolve(), max_side)
        for _ in range(2):
            sess.run(None, {input_name: warm_arr})

    for row in rows:
        img_path = (manifest_dir / row["image_path"]).resolve()
        mask_path = (manifest_dir / row["mask_path"]).resolve()
        _, arr = preprocess_image(img_path, max_side)
        with Image.open(mask_path) as mf:
            target = np.asarray(mf.convert("L")) > 0

        t0 = time.perf_counter()
        logits = sess.run(None, {input_name: arr})[0]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        probs = logits_to_probs(logits[0, 0])
        pred_small = probs_to_binary_mask(probs, threshold=threshold, min_area=0)
        if pred_small.shape != target.shape:
            pred = cv2.resize(pred_small.astype(np.uint8), (target.shape[1], target.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        else:
            pred = pred_small > 0

        dice, iou, t_px, p_px = compare_mask(target, pred)
        is_crack = row["sample_type"] == "defect"
        grp = "A" if row.get("specimen", "").startswith("A_") else ("B" if row.get("specimen", "").startswith("B_") else row.get("source_dataset", ""))
        rec = {
            "sample_id": row["sample_id"],
            "specimen": row.get("specimen", ""),
            "group": grp,
            "sample_type": row["sample_type"],
            "target_pixels": t_px,
            "pred_pixels": p_px,
            "dice": round(dice, 6),
            "iou": round(iou, 6),
            "latency_ms": round(dt_ms, 2),
        }
        if compute_geometry and is_crack:
            g_geo = measure_mask_geometry(target, min_component_area=10)
            p_geo = measure_mask_geometry(pred, min_component_area=10)
            gt_geos.append(g_geo)
            pred_geos.append(p_geo)
            for k, v in g_geo.items():
                rec[f"gt_{k}"] = round(v, 2)
            for k, v in p_geo.items():
                rec[f"pred_{k}"] = round(v, 2)
        per_frame.append(rec)

    def subset_stats(items: list[dict]) -> dict:
        c = [r for r in items if r["sample_type"] == "defect"]
        n = [r for r in items if r["sample_type"] == "normal"]
        return {
            "total": len(items),
            "crack_count": len(c),
            "normal_count": len(n),
            "defect_dice": round(float(np.mean([r["dice"] for r in c])), 4) if c else None,
            "defect_iou": round(float(np.mean([r["iou"] for r in c])), 4) if c else None,
            "defect_image_recall": round(sum(r["pred_pixels"] > 0 for r in c) / len(c), 4) if c else None,
            "defect_detected": f"{sum(r['pred_pixels'] > 0 for r in c)}/{len(c)}",
            "normal_fpr": round(sum(r["pred_pixels"] > 0 for r in n) / len(n), 4) if n else None,
            "normal_fp_frames": f"{sum(r['pred_pixels'] > 0 for r in n)}/{len(n)}",
            "normal_retained_pixels": int(sum(r["pred_pixels"] for r in n)),
        }

    out = subset_stats(per_frame)
    out["latency_p50_ms"] = round(float(np.median(latencies_ms)), 2) if latencies_ms else None
    out["latency_p95_ms"] = round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else None
    groups = sorted({r["group"] for r in per_frame if r["group"]})
    if len(groups) > 1:
        out["by_group"] = {g: subset_stats([r for r in per_frame if r["group"] == g]) for g in groups}
    if compute_geometry and gt_geos:
        out["geometry_errors"] = summarize_geometry_errors(gt_geos, pred_geos)
    return out, per_frame


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train-manifest", type=Path, required=True)
    p.add_argument("--test-new-manifest", type=Path, required=True)
    p.add_argument("--test-yang-manifest", type=Path, required=True)
    p.add_argument("--orig-ckpt", type=Path, required=True)
    p.add_argument("--tuned-ckpt", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--max-side", type=int, default=512)
    p.add_argument("--threshold", type=float, default=0.90)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--reuse-onnx", action="store_true", help="Reuse existing exported/quantized ONNX files if present")
    p.add_argument("--reuse-onnx-dir", type=Path, default=None, help="Directory containing pre-exported FP32/INT8 ONNX files to reuse")
    p.add_argument("--skip-entropy", action="store_true", help="Skip entropy INT8 variant when identical to minmax")
    args = p.parse_args()

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = list(csv.DictReader(args.train_manifest.open(encoding="utf-8-sig", newline="")))
    test_new_rows = list(csv.DictReader(args.test_new_manifest.open(encoding="utf-8-sig", newline="")))
    test_yang_rows = list(csv.DictReader(args.test_yang_manifest.open(encoding="utf-8-sig", newline="")))

    assert {r["specimen"] for r in train_rows}.isdisjoint({r["specimen"] for r in test_new_rows}), "Train/test specimen overlap!"

    onnx_dir = args.reuse_onnx_dir.resolve() if args.reuse_onnx_dir else out_dir
    orig_onnx = onnx_dir / "original_m4_fp32.onnx"
    tuned_onnx = onnx_dir / "finetuned_m4_fp32.onnx"
    tuned_prep = onnx_dir / "finetuned_m4_prep.onnx"
    int8_minmax = onnx_dir / "finetuned_m4_int8_minmax.onnx"
    int8_entropy = onnx_dir / "finetuned_m4_int8_entropy.onnx"

    req_onnx = (orig_onnx, tuned_onnx, int8_minmax) if args.skip_entropy else (orig_onnx, tuned_onnx, int8_minmax, int8_entropy)
    if (args.reuse_onnx or args.reuse_onnx_dir) and all(p.is_file() for p in req_onnx):
        print(f"[1-2/4] Reusing existing ONNX FP32 and Static INT8 models from {onnx_dir} ...", flush=True)
    else:
        print("[1/4] Exporting Original M4 and Fine-tuned M4 to ONNX FP32 ...", flush=True)
        export_to_onnx(args.orig_ckpt, orig_onnx)
        export_to_onnx(args.tuned_ckpt, tuned_onnx)

        print(f"[2/4] Running Static INT8 PTQ (calibrated on {len(train_rows)} train frames) ...", flush=True)
        # Prevent ONNXRuntime's internal calibration session from spawning 288+ threads on GH200 cgroups
        _orig_so = ort.SessionOptions
        def _capped_so():
            so = _orig_so()
            so.intra_op_num_threads = args.threads
            so.inter_op_num_threads = 1
            return so
        ort.SessionOptions = _capped_so

        quant_pre_process(str(tuned_onnx), str(tuned_prep), skip_symbolic_shape=False)
        for mname, menum, dst in (("minmax", CalibrationMethod.MinMax, int8_minmax), ("entropy", CalibrationMethod.Entropy, int8_entropy)):
            reader = ManifestCalibrationReader(train_rows, args.train_manifest.parent, args.max_side, "input")
            quantize_static(
                model_input=str(tuned_prep),
                model_output=str(dst),
                calibration_data_reader=reader,
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                per_channel=True,
                calibrate_method=menum,
            )
            print(f"  INT8 ({mname}): {dst.name} ({dst.stat().st_size / 1e6:.2f} MB)", flush=True)

    models = {
        "original_m4_fp32": orig_onnx,
        "finetuned_m4_fp32": tuned_onnx,
        "finetuned_m4_int8_minmax": int8_minmax,
    }
    if not args.skip_entropy:
        models["finetuned_m4_int8_entropy"] = int8_entropy
    report = {
        "threshold": args.threshold,
        "max_side": args.max_side,
        "calibration_frames": len(train_rows),
        "new_test_frames": len(test_new_rows),
        "yang_test_frames": len(test_yang_rows),
        "model_sizes_mb": {k: round(v.stat().st_size / 1e6, 2) for k, v in models.items()},
        "checkpoints": {"orig_sha256": sha256_file(args.orig_ckpt), "tuned_sha256": sha256_file(args.tuned_ckpt)},
        "new_independent_test_143": {},
        "yang_old_test_80": {},
    }

    print(f"[3/4] Evaluating on New Independent Test Set ({len(test_new_rows)} frames, with skeleton geometry) ...", flush=True)
    for name, path in models.items():
        sess = build_ort_session(path, num_threads=args.threads)
        stats, rows_out = evaluate_session(sess, test_new_rows, args.test_new_manifest.parent, args.max_side, args.threshold, compute_geometry=True)
        report["new_independent_test_143"][name] = stats
        with (out_dir / f"per_frame_new143_{name}.csv").open("w", encoding="utf-8", newline="") as f:
            fieldnames = list(dict.fromkeys(k for r in rows_out for k in r.keys()))
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows_out)
        print(f"  [New 143] {name}: Dice={stats['defect_dice']}, IoU={stats['defect_iou']}, Recall={stats['defect_image_recall']}, FPR={stats['normal_fpr']}, P50={stats['latency_p50_ms']}ms", flush=True)

    print(f"[4/4] Evaluating on Yang Yi Old Test Set ({len(test_yang_rows)} frames) ...", flush=True)
    for name, path in models.items():
        sess = build_ort_session(path, num_threads=args.threads)
        stats, rows_out = evaluate_session(sess, test_yang_rows, args.test_yang_manifest.parent, args.max_side, args.threshold, compute_geometry=False)
        report["yang_old_test_80"][name] = stats
        with (out_dir / f"per_frame_yang80_{name}.csv").open("w", encoding="utf-8", newline="") as f:
            fieldnames = list(dict.fromkeys(k for r in rows_out for k in r.keys()))
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows_out)
        print(f"  [Yang 80] {name}: Dice={stats['defect_dice']}, IoU={stats['defect_iou']}, Recall={stats['defect_image_recall']}, FPR={stats['normal_fpr']}, P50={stats['latency_p50_ms']}ms", flush=True)

    (out_dir / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("ALL_EVAL_AND_QUANT_DONE", flush=True)


if __name__ == "__main__":
    main()
