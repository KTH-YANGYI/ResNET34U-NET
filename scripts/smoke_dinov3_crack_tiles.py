import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from scripts.train_dinov3_crack_tiles import (  # noqa: E402
    build_tile_loader,
    train_tile_epoch,
    validate_tiles,
)
from src.dinov3_crack import DINOv3CrackLoss, build_dinov3_crack_model  # noqa: E402
from src.dinov3_crack.tiles import build_tile_specs_for_rows  # noqa: E402
from src.trainer import build_amp_grad_scaler  # noqa: E402


def write_image(path, shape, seed):
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 255, size=shape, dtype=np.uint8)
    Image.fromarray(image).save(path)


def write_mask(path, height, width, defect=False):
    mask = np.zeros((height, width), dtype=np.uint8)
    if defect:
        mask[24:44, 40:96] = 255
    Image.fromarray(mask).save(path)


def main():
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        image_a = tmp / "a.png"
        mask_a = tmp / "a_mask.png"
        image_b = tmp / "b.png"
        mask_b = tmp / "b_mask.png"
        write_image(image_a, (96, 128, 3), seed=1)
        write_mask(mask_a, 96, 128, defect=True)
        write_image(image_b, (96, 128, 3), seed=2)
        write_mask(mask_b, 96, 128, defect=False)

        rows = [
            {
                "sample_id": "defect_a",
                "image_name": "a.png",
                "image_path": str(image_a),
                "mask_path": str(mask_a),
                "sample_type": "defect",
                "device": "smoke",
                "defect_class": "crack",
            },
            {
                "sample_id": "normal_b",
                "image_name": "b.png",
                "image_path": str(image_b),
                "mask_path": str(mask_b),
                "sample_type": "normal",
                "device": "smoke",
                "defect_class": "normal",
            },
        ]
        cfg = {
            "device": "cpu",
            "amp": False,
            "seed": 7,
            "tile_size": 64,
            "tile_overlap": 16,
            "tile_batch_size": 2,
            "tile_eval_batch_size": 2,
            "num_workers": 0,
            "tile_blend_mode": "cosine",
            "use_imagenet_normalize": True,
            "dinov3_backend": "mock",
            "dinov3_feature_dim": 64,
            "dinov3_feature_layers": [0, 1, 2, 3],
            "dinov3_patch_size": 16,
            "dinov3_freeze_backbone": True,
            "dinov3_decoder": "fpn",
            "dinov3_decoder_channels": 32,
            "dinov3_image_gate": True,
            "bce_weight": 0.5,
            "dice_weight": 0.5,
            "pos_weight": 2.0,
            "normal_fp_loss_weight": 0.1,
            "normal_fp_topk_ratio": 0.02,
            "dinov3_image_gate_loss_weight": 0.1,
            "train_eval_postprocess_search": False,
            "threshold": 0.5,
            "min_area": 0,
        }
        tile_specs, summary = build_tile_specs_for_rows(rows, cfg, mode="train", seed=7)
        loader = build_tile_loader(tile_specs, cfg, torch.device("cpu"), train=True, seed=7)
        val_loader = build_tile_loader(tile_specs, cfg, torch.device("cpu"), train=False, seed=8)
        model = build_dinov3_crack_model(cfg)
        criterion = DINOv3CrackLoss(
            bce_weight=0.5,
            dice_weight=0.5,
            pos_weight=2.0,
            normal_fp_loss_weight=0.1,
            image_gate_loss_weight=0.1,
        )
        optimizer = torch.optim.AdamW(model.decoder_parameters(), lr=1e-3)
        scaler = build_amp_grad_scaler(torch.device("cpu"), enabled=False)
        train_stats = train_tile_epoch(
            model=model,
            loader=loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=torch.device("cpu"),
            cfg=cfg,
            progress_desc="smoke train",
        )
        val_stats = validate_tiles(
            model=model,
            loader=val_loader,
            tile_specs=tile_specs,
            cfg=cfg,
            device=torch.device("cpu"),
            progress_desc="smoke val",
        )
        print("tile_summary", summary)
        print("train_loss", round(float(train_stats["loss"]), 6))
        print("val_dice", round(float(val_stats["defect_dice"]), 6))
        print("val_iou", round(float(val_stats["defect_iou"]), 6))


if __name__ == "__main__":
    main()
