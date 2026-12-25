"""H200-adapted Stage 3 fine-tuning of M4 on NAISS Arrhenius.

Upgrades over laptop baseline:
- Aspect-ratio-preserving high-resolution training (default max_side=1024 -> 576x1024 for 1080x1920)
- Optional native/high-res BF16 mixed precision on H200
- Supports both decoder-only and full-parameter (layered LR: encoder 0.2x, decoder 1.0x) fine-tuning
- Selects best checkpoint using Yang Yi's thesis validation score:
    S_val = defect_dice - 2.0 * max(0, normal_fpr - 0.10)
- Portable relative-path manifests (works identically on Windows & Linux)
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

BUNDLE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUNDLE_ROOT / "code"))

from src.losses import BCEDiceLoss  # noqa: E402
from src.metrics import dice_score, iou_score, probs_to_binary_mask  # noqa: E402
from src.model import build_model_from_config  # noqa: E402
from src.trainer import load_checkpoint  # noqa: E402

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resize_aspect_div32(img: np.ndarray, mask: np.ndarray, max_side: int) -> tuple[np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    if max_side and max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        nh = max(32, int(round(h * scale / 32.0)) * 32)
        nw = max(32, int(round(w * scale / 32.0)) * 32)
    else:
        nh = max(32, int(round(h / 32.0)) * 32)
        nw = max(32, int(round(w / 32.0)) * 32)
    if (nh, nw) != (h, w):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
    return img, mask


class PortableCrackDataset(Dataset):
    def __init__(self, rows: list[dict], manifest_dir: Path, max_side: int, augment: bool):
        self.rows = rows
        self.manifest_dir = manifest_dir
        self.max_side = max_side
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        img_path = (self.manifest_dir / row["image_path"]).resolve()
        mask_path = (self.manifest_dir / row["mask_path"]).resolve()
        with Image.open(img_path) as im:
            rgb = np.asarray(im.convert("RGB"))
        with Image.open(mask_path) as mk:
            mask = (np.asarray(mk.convert("L")) > 0).astype(np.uint8)

        rgb, mask = resize_aspect_div32(rgb, mask, self.max_side)

        if self.augment:
            if random.random() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1])
                mask = np.ascontiguousarray(mask[:, ::-1])
            if random.random() < 0.5:
                rgb = np.ascontiguousarray(rgb[::-1, :])
                mask = np.ascontiguousarray(mask[::-1, :])
            if random.random() < 0.5:
                alpha = random.uniform(0.85, 1.15)
                beta = random.uniform(-12.0, 12.0)
                rgb = np.clip(rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        img_f = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        img_t = torch.from_numpy(img_f.transpose(2, 0, 1))
        mask_t = torch.from_numpy(mask.astype(np.float32))[None, :, :]
        return {
            "image": img_t,
            "mask": mask_t,
            "sample_type": row["sample_type"],
            "sample_id": row["sample_id"],
        }


def configure_optimizer(model: torch.nn.Module, mode: str, lr: float, weight_decay: float):
    decoder_tokens = ("decoder", "skip_gate", "segmentation_head")
    if mode == "decoder":
        for name, p in model.named_parameters():
            p.requires_grad = any(t in name for t in decoder_tokens)
        params = [p for p in model.parameters() if p.requires_grad]
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    # Full fine-tuning with layered LR: encoder 0.2x, decoder/gates/head 1.0x
    enc_params, dec_params = [], []
    for name, p in model.named_parameters():
        p.requires_grad = True
        if any(t in name for t in decoder_tokens):
            dec_params.append(p)
        else:
            enc_params.append(p)
    return torch.optim.AdamW(
        [
            {"params": enc_params, "lr": lr * 0.2},
            {"params": dec_params, "lr": lr},
        ],
        weight_decay=weight_decay,
    )


@torch.no_grad()
def evaluate_val(model, loader, device, criterion, threshold: float, use_amp: bool) -> dict:
    model.eval()
    losses = []
    crack_dices, crack_ious = [], []
    crack_detected = 0
    normal_fp = 0
    normal_total = 0

    for batch in loader:
        img = batch["image"].to(device, non_blocking=True)
        tgt = batch["mask"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            out = model(img)
            logits = out["logits"] if isinstance(out, dict) else out
            loss = criterion(logits, tgt)
        losses.append(float(loss.item()))
        probs = torch.sigmoid(logits.float()).cpu().numpy()
        tgts = tgt.cpu().numpy()
        for prob, truth, stype in zip(probs, tgts, batch["sample_type"]):
            pred = probs_to_binary_mask(prob[0], threshold=threshold, min_area=0)
            if stype == "defect":
                crack_dices.append(dice_score(pred, truth[0]))
                crack_ious.append(iou_score(pred, truth[0]))
                if int(pred.sum()) > 0:
                    crack_detected += 1
            else:
                normal_total += 1
                if int(pred.sum()) > 0:
                    normal_fp += 1

    defect_dice = float(np.mean(crack_dices)) if crack_dices else 0.0
    defect_iou = float(np.mean(crack_ious)) if crack_ious else 0.0
    defect_recall = crack_detected / len(crack_dices) if crack_dices else 0.0
    normal_fpr = normal_fp / normal_total if normal_total else 0.0
    # Yang Yi Thesis Eq. (3.44): S_val = Dice_val - 2.0 * max(0, FPR_normal - 0.10)
    s_val = defect_dice - 2.0 * max(0.0, normal_fpr - 0.10)
    return {
        "val_loss": float(np.mean(losses)) if losses else 0.0,
        "val_defect_dice": round(defect_dice, 4),
        "val_defect_iou": round(defect_iou, 4),
        "val_defect_recall": round(defect_recall, 4),
        "val_normal_fpr": round(normal_fpr, 4),
        "val_score_s": round(s_val, 4),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train-manifest", type=Path, required=True)
    p.add_argument("--val-manifest", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--unfreeze", choices=["decoder", "all"], default="all")
    p.add_argument("--max-side", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=20261223)
    p.add_argument("--num-workers", type=int, default=4)
    args = p.parse_args()

    seed_everything(args.seed)
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"Device: {device}, BF16 AMP: {use_amp}, unfreeze: {args.unfreeze}, max_side: {args.max_side}", flush=True)

    train_rows = list(csv.DictReader(args.train_manifest.open(encoding="utf-8-sig", newline="")))
    val_rows = list(csv.DictReader(args.val_manifest.open(encoding="utf-8-sig", newline="")))
    train_specs = {r["specimen"] for r in train_rows}
    val_specs = {r["specimen"] for r in val_rows}
    assert train_specs.isdisjoint(val_specs), "Train/val specimen overlap!"

    cfg = {
        "model_name": f"811_m4_skip_d4d3_stage3_h200_{args.unfreeze}",
        "model_variant": "skipgate_d4d3",
        "pretrained": False,
        "allow_pretrained_fallback": False,
        "use_imagenet_normalize": True,
        "skip_attention_levels": ["d4", "d3"],
        "skip_attention_gamma_init": 0.0,
        "threshold": 0.90,
        "min_area": 0,
    }
    model = build_model_from_config(cfg).to(device)
    load_checkpoint(args.checkpoint, model, map_location=device, strict=True)

    optimizer = configure_optimizer(model, args.unfreeze, args.lr, args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)
    criterion = BCEDiceLoss(bce_weight=0.5, dice_weight=0.5, pos_weight=12.0)

    train_ds = PortableCrackDataset(train_rows, args.train_manifest.parent, args.max_side, augment=True)
    val_ds = PortableCrackDataset(val_rows, args.val_manifest.parent, args.max_side, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

    history = []
    best_score = -1e9
    best_epoch = 0
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        t_ep = time.time()
        train_losses = []
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            img = batch["image"].to(device, non_blocking=True)
            tgt = batch["mask"].to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                out_map = model(img)
                loss = criterion(out_map, tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            train_losses.append(float(loss.item()))
        scheduler.step()

        val_metrics = evaluate_val(model, val_loader, device, criterion, threshold=0.90, use_amp=use_amp)
        row = {
            "epoch": epoch,
            "train_loss": round(float(np.mean(train_losses)), 5),
            **val_metrics,
            "epoch_sec": round(time.time() - t_ep, 1),
        }
        history.append(row)
        print(row, flush=True)

        ckpt_payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "config": cfg,
            "unfreeze": args.unfreeze,
            "max_side": args.max_side,
            "seed": args.seed,
            "val_metrics": val_metrics,
        }
        torch.save(ckpt_payload, out / "last_stage3.pt")
        if val_metrics["val_score_s"] > best_score:
            best_score = val_metrics["val_score_s"]
            best_epoch = epoch
            torch.save(ckpt_payload, out / "best_stage3.pt")

    with (out / "history.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)

    report = {
        "status": "passed",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "unfreeze": args.unfreeze,
        "max_side": args.max_side,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "seed": args.seed,
        "train_frames": len(train_rows),
        "val_frames": len(val_rows),
        "best_epoch": best_epoch,
        "best_val_score_s": best_score,
        "total_time_sec": round(time.time() - t_start, 1),
    }
    (out / "train_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
