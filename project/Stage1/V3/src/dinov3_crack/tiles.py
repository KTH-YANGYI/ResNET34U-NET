import random
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from torch.utils.data import Dataset

from src.datasets import (
    build_empty_mask,
    image_to_tensor,
    mask_to_tensor,
    normalize_image_tensor,
    read_image_rgb,
    read_mask_binary,
)


def _to_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _image_hw(path):
    with Image.open(path) as image:
        width, height = image.size
    return int(height), int(width)


def _positions(length, tile_size, stride):
    length = int(length)
    tile_size = int(tile_size)
    stride = int(stride)
    if length <= tile_size:
        return [0]

    values = list(range(0, max(1, length - tile_size + 1), stride))
    last = length - tile_size
    if values[-1] != last:
        values.append(last)
    return values


def make_tile_windows(height, width, tile_size, overlap):
    tile_size = int(tile_size)
    overlap = int(overlap)
    if tile_size <= 0:
        raise ValueError("tile_size must be positive")
    if overlap < 0 or overlap >= tile_size:
        raise ValueError("tile_overlap must be >= 0 and < tile_size")

    stride = tile_size - overlap
    ys = _positions(int(height), tile_size, stride)
    xs = _positions(int(width), tile_size, stride)
    windows = []
    for y in ys:
        for x in xs:
            valid_h = min(tile_size, int(height) - int(y))
            valid_w = min(tile_size, int(width) - int(x))
            windows.append(
                {
                    "tile_x": int(x),
                    "tile_y": int(y),
                    "valid_h": int(valid_h),
                    "valid_w": int(valid_w),
                }
            )
    return windows


def _is_defect_row(row):
    sample_type = str(row.get("sample_type", "")).strip().lower()
    defect_class = str(row.get("defect_class", "")).strip().lower()
    label = str(row.get("label", "")).strip().lower()
    return sample_type == "defect" or defect_class == "crack" or label == "crack"


def _row_key(row):
    return (
        str(row.get("sample_id", "")).strip(),
        str(row.get("image_name", "")).strip(),
        str(row.get("image_path", "")).strip(),
    )


def _stable_int(value):
    return int(zlib.crc32(str(value).encode("utf-8")) & 0xFFFFFFFF)


def _sample_specs(specs, k, seed):
    specs = list(specs)
    k = min(max(0, int(k)), len(specs))
    if k >= len(specs):
        return specs
    rng = random.Random(int(seed))
    return rng.sample(specs, k)


def build_tile_specs_for_rows(rows, cfg, mode="train", seed=42):
    rows = list(rows)
    tile_size = int(cfg.get("tile_size", 1024))
    overlap = int(cfg.get("tile_overlap", 256))
    min_positive_pixels = int(cfg.get("tile_min_positive_pixels", 1))
    include_all_defect_tiles = _to_bool(cfg.get("tile_train_include_all_defect_tiles", True))
    empty_defect_ratio = float(cfg.get("tile_empty_defect_ratio", 1.0))
    normal_ratio = float(cfg.get("tile_normal_ratio", 1.0))
    max_tiles_per_image = int(cfg.get("tile_max_tiles_per_image", 0))

    positive_specs = []
    empty_defect_specs = []
    normal_specs = []
    all_specs = []

    for row in rows:
        image_path = Path(row["image_path"])
        height, width = _image_hw(image_path)
        windows = make_tile_windows(height=height, width=width, tile_size=tile_size, overlap=overlap)
        if max_tiles_per_image > 0 and mode == "train" and len(windows) > max_tiles_per_image:
            rng = random.Random(int(seed) + _stable_int(_row_key(row)) % 1000003)
            windows = rng.sample(windows, max_tiles_per_image)
            windows.sort(key=lambda item: (item["tile_y"], item["tile_x"]))

        is_defect = _is_defect_row(row)
        mask = None
        if is_defect:
            mask_path = str(row.get("mask_path", "")).strip()
            mask = read_mask_binary(mask_path) if mask_path else build_empty_mask(height, width)

        for tile_index, window in enumerate(windows):
            x = int(window["tile_x"])
            y = int(window["tile_y"])
            valid_h = int(window["valid_h"])
            valid_w = int(window["valid_w"])
            positive_pixels = 0
            if mask is not None:
                positive_pixels = int(mask[y:y + valid_h, x:x + valid_w].sum())

            spec = {
                **dict(row),
                "source_sample_id": str(row.get("sample_id", "")).strip(),
                "tile_id": f"{row.get('sample_id', Path(row['image_path']).stem)}__y{y:05d}_x{x:05d}",
                "tile_index": int(tile_index),
                "tile_x": x,
                "tile_y": y,
                "valid_h": valid_h,
                "valid_w": valid_w,
                "orig_h": int(height),
                "orig_w": int(width),
                "tile_size": tile_size,
                "tile_positive_pixels": positive_pixels,
                "tile_has_positive": positive_pixels >= min_positive_pixels,
            }

            all_specs.append(spec)
            if is_defect:
                if positive_pixels >= min_positive_pixels:
                    positive_specs.append(spec)
                else:
                    empty_defect_specs.append(spec)
            else:
                normal_specs.append(spec)

    if mode != "train":
        return all_specs, summarize_tile_specs(all_specs)

    if include_all_defect_tiles:
        selected_defect = positive_specs + empty_defect_specs
    else:
        empty_k = int(round(len(positive_specs) * max(0.0, empty_defect_ratio)))
        selected_defect = positive_specs + _sample_specs(empty_defect_specs, empty_k, int(seed) + 17)

    normal_k = int(round(max(1, len(selected_defect)) * max(0.0, normal_ratio)))
    selected = selected_defect + _sample_specs(normal_specs, normal_k, int(seed) + 31)
    rng = random.Random(int(seed) + 53)
    rng.shuffle(selected)
    return selected, summarize_tile_specs(selected)


def summarize_tile_specs(specs):
    specs = list(specs)
    by_device = Counter(str(spec.get("device", "")).strip() or "unknown" for spec in specs)
    by_sample_type = Counter(str(spec.get("sample_type", "")).strip() or "unknown" for spec in specs)
    positive_count = sum(1 for spec in specs if bool(spec.get("tile_has_positive", False)))
    normal_count = sum(1 for spec in specs if not _is_defect_row(spec))
    return {
        "tile_count": len(specs),
        "positive_tile_count": int(positive_count),
        "empty_tile_count": int(len(specs) - positive_count),
        "normal_tile_count": int(normal_count),
        "by_device": dict(sorted(by_device.items())),
        "by_sample_type": dict(sorted(by_sample_type.items())),
    }


def _pad_tile(array, tile_size, fill_value=0):
    tile_size = int(tile_size)
    if array.ndim == 2:
        output = np.full((tile_size, tile_size), fill_value, dtype=array.dtype)
        output[: array.shape[0], : array.shape[1]] = array
        return output
    output = np.full((tile_size, tile_size, array.shape[2]), fill_value, dtype=array.dtype)
    output[: array.shape[0], : array.shape[1], :] = array
    return output


def _apply_tile_augment(image, mask, valid_mask, cfg):
    image_pil = Image.fromarray(image)
    mask_pil = Image.fromarray((mask > 0).astype(np.uint8) * 255)
    valid_pil = Image.fromarray((valid_mask > 0).astype(np.uint8) * 255)

    if float(cfg.get("augment_hflip_p", 0.0)) > 0.0 and random.random() < float(cfg.get("augment_hflip_p", 0.0)):
        image_pil = ImageOps.mirror(image_pil)
        mask_pil = ImageOps.mirror(mask_pil)
        valid_pil = ImageOps.mirror(valid_pil)

    if float(cfg.get("augment_vflip_p", 0.0)) > 0.0 and random.random() < float(cfg.get("augment_vflip_p", 0.0)):
        image_pil = ImageOps.flip(image_pil)
        mask_pil = ImageOps.flip(mask_pil)
        valid_pil = ImageOps.flip(valid_pil)

    rotate_deg = float(cfg.get("augment_rotate_deg", 0.0))
    if rotate_deg > 0.0:
        angle = random.uniform(-rotate_deg, rotate_deg)
        image_pil = image_pil.rotate(angle, resample=Image.BILINEAR)
        mask_pil = mask_pil.rotate(angle, resample=Image.NEAREST)
        valid_pil = valid_pil.rotate(angle, resample=Image.NEAREST)

    brightness = float(cfg.get("augment_brightness", 0.0))
    if brightness > 0.0:
        image_pil = ImageEnhance.Brightness(image_pil).enhance(1.0 + random.uniform(-brightness, brightness))

    contrast = float(cfg.get("augment_contrast", 0.0))
    if contrast > 0.0:
        image_pil = ImageEnhance.Contrast(image_pil).enhance(1.0 + random.uniform(-contrast, contrast))

    image_np = np.array(image_pil)
    gamma = float(cfg.get("augment_gamma", 0.0))
    if gamma > 0.0:
        gamma_value = max(0.05, 1.0 + random.uniform(-gamma, gamma))
        image_np = np.clip((image_np.astype(np.float32) / 255.0) ** gamma_value, 0.0, 1.0)
        image_np = (image_np * 255.0).astype(np.uint8)

    blur_p = float(cfg.get("augment_blur_p", 0.0))
    if blur_p > 0.0 and random.random() < blur_p:
        image_np = np.array(Image.fromarray(image_np).filter(ImageFilter.GaussianBlur(radius=random.uniform(0.2, 1.2))))

    noise_std = float(cfg.get("augment_noise_std", 0.0))
    if noise_std > 0.0:
        noise = np.random.normal(loc=0.0, scale=noise_std, size=image_np.shape).astype(np.float32)
        image_np = np.clip(image_np.astype(np.float32) / 255.0 + noise, 0.0, 1.0)
        image_np = (image_np * 255.0).astype(np.uint8)

    return (
        image_np,
        (np.array(mask_pil) > 0).astype(np.uint8),
        (np.array(valid_pil) > 0).astype(np.uint8),
    )


class DINOv3TileDataset(Dataset):
    def __init__(self, tile_specs, cfg, train=False):
        self.tile_specs = list(tile_specs)
        self.cfg = dict(cfg)
        self.train = bool(train)
        self.tile_size = int(self.cfg.get("tile_size", 1024))
        self.use_imagenet_normalize = _to_bool(self.cfg.get("use_imagenet_normalize", True))
        self._image_cache = {}
        self._mask_cache = {}
        self.cache_enabled = _to_bool(self.cfg.get("tile_cache_images", False))
        self.cache_max_items = int(self.cfg.get("tile_cache_max_items", 0))

    def __len__(self):
        return len(self.tile_specs)

    def _read_cached(self, cache, key, read_fn):
        if not self.cache_enabled:
            return read_fn(key)
        key = str(key)
        if key in cache:
            return cache[key]
        value = read_fn(key)
        if self.cache_max_items <= 0 or len(cache) < self.cache_max_items:
            cache[key] = value
        return value

    def __getitem__(self, index):
        spec = self.tile_specs[index]
        image = self._read_cached(self._image_cache, spec["image_path"], read_image_rgb)
        mask_path = str(spec.get("mask_path", "")).strip()
        if mask_path:
            mask = self._read_cached(self._mask_cache, mask_path, read_mask_binary)
        else:
            mask = build_empty_mask(int(spec["orig_h"]), int(spec["orig_w"]))

        x = int(spec["tile_x"])
        y = int(spec["tile_y"])
        valid_h = int(spec["valid_h"])
        valid_w = int(spec["valid_w"])
        image_tile = image[y:y + valid_h, x:x + valid_w]
        mask_tile = mask[y:y + valid_h, x:x + valid_w]
        valid_mask = np.ones((valid_h, valid_w), dtype=np.uint8)

        image_tile = _pad_tile(image_tile, self.tile_size, fill_value=0)
        mask_tile = _pad_tile(mask_tile, self.tile_size, fill_value=0)
        valid_mask = _pad_tile(valid_mask, self.tile_size, fill_value=0)

        if self.train and _to_bool(self.cfg.get("augment_enable", False)):
            image_tile, mask_tile, valid_mask = _apply_tile_augment(image_tile, mask_tile, valid_mask, self.cfg)

        image_tensor = image_to_tensor(image_tile)
        image_tensor = normalize_image_tensor(image_tensor, use_imagenet_normalize=self.use_imagenet_normalize)
        mask_tensor = mask_to_tensor(mask_tile)
        valid_tensor = torch.from_numpy(valid_mask.astype(np.float32)[None, :, :])

        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "valid_mask": valid_tensor,
            "sample_id": str(spec.get("source_sample_id", spec.get("sample_id", ""))),
            "tile_id": str(spec.get("tile_id", "")),
            "image_name": str(spec.get("image_name", "")),
            "sample_type": str(spec.get("sample_type", "")),
            "device": str(spec.get("device", "")),
            "tile_x": int(spec["tile_x"]),
            "tile_y": int(spec["tile_y"]),
            "valid_h": int(spec["valid_h"]),
            "valid_w": int(spec["valid_w"]),
            "orig_h": int(spec["orig_h"]),
            "orig_w": int(spec["orig_w"]),
            "tile_has_positive": bool(spec.get("tile_has_positive", False)),
        }


def make_blend_weight(height, width, mode="uniform", min_weight=0.05):
    height = int(height)
    width = int(width)
    if str(mode).strip().lower() != "cosine" or height <= 2 or width <= 2:
        return np.ones((height, width), dtype=np.float32)

    y = np.hanning(height).astype(np.float32)
    x = np.hanning(width).astype(np.float32)
    weight = np.outer(y, x)
    weight = np.maximum(weight, float(min_weight)).astype(np.float32)
    return weight
