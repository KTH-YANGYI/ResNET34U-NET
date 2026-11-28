"""Supervised Stage3 fine-tuning of the M4 checkpoint on annotated frames."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets import ROIDataset, build_stage2_eval_transform, build_stage2_train_transform  # noqa: E402
from src.losses import BCEDiceLoss  # noqa: E402
from src.metrics import dice_score, iou_score, logits_to_probs, probs_to_binary_mask  # noqa: E402
from src.model import build_model_from_config  # noqa: E402
from src.trainer import load_checkpoint  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--checkpoint", default="models/m4_base_stage2.pt")
    p.add_argument("--config", default="config/stage3_frozen_decoder.yaml")
    p.add_argument("--output-dir", default="outputs/frozen_decoder")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--unfreeze", choices=["decoder", "all"], default=None)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    return p.parse_args()


def resolve(path_text):
    path = Path(path_text)
    return path if path.is_absolute() else ROOT / path


def resolve_manifest_path(path_text, manifest_path):
    """Resolve image/mask paths relative to the manifest when needed."""
    text = str(path_text or "").strip()
    if not text:
        return ""
    path = Path(text)
    if not path.is_absolute():
        path = manifest_path.parent / path
    return str(path.resolve())


def load_rows(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def is_true(value):
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def configure_trainable(model, mode):
    for parameter in model.parameters():
        parameter.requires_grad = mode == "all"
    if mode == "decoder":
        names = ("decoder", "skip_gate", "segmentation_head")
        for name, parameter in model.named_parameters():
            if any(token in name for token in names):
                parameter.requires_grad = True
    return [name for name, p in model.named_parameters() if p.requires_grad]


def evaluate(model, loader, device, threshold):
    model.eval()
    losses, dices, ious = [], [], []
    criterion = BCEDiceLoss(bce_weight=0.5, dice_weight=0.5, pos_weight=12.0)
    with torch.no_grad():
        for batch in loader:
            image = batch["image"].to(device)
            target = batch["mask"].to(device)
            output = model(image)
            logits = output["logits"] if isinstance(output, dict) else output
            losses.append(float(criterion(logits, target).item()))
            probs = torch.sigmoid(logits).cpu().numpy()
            targets = target.cpu().numpy()
            for prob, truth in zip(probs, targets):
                pred = probs_to_binary_mask(prob, threshold=threshold, min_area=0)
                dices.append(dice_score(pred, truth))
                ious.append(iou_score(pred, truth))
    return {"loss": float(np.mean(losses)) if losses else 0.0, "dice": float(np.mean(dices)) if dices else 0.0, "iou": float(np.mean(ious)) if ious else 0.0}


def main():
    args = parse_args()
    cfg_path = resolve(args.config)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    manifest_path = resolve(args.manifest)
    rows = load_rows(manifest_path)
    for row in rows:
        row["image_path"] = resolve_manifest_path(row.get("image_path"), manifest_path)
        row["mask_path"] = resolve_manifest_path(row.get("mask_path"), manifest_path)
    labeled = [r for r in rows if is_true(r.get("is_labeled")) and str(r.get("mask_path", "")).strip()]
    missing = [r for r in labeled if not Path(r["image_path"]).exists() or not Path(r["mask_path"]).exists()]
    out = resolve(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not labeled or missing:
        report = {
            "status": "blocked", "reason": "Stage3 requires existing labeled image/mask pairs.",
            "manifest": str(manifest_path), "row_count": len(rows), "labeled_count": len(labeled),
            "missing_path_count": len(missing),
            "message": "Annotate masks and set is_labeled=True before training. Model predictions are not accepted as ground truth.",
        }
        (out / "BLOCKED_no_masks.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False))
        return 2
    for row in labeled:
        row.setdefault("sample_type", "defect")
    train_rows = [r for r in labeled if str(r.get("split", "")).lower() == "train"]
    val_rows = [r for r in labeled if str(r.get("split", "")).lower() == "val"]
    if not train_rows:
        n = max(1, int(round(len(labeled) * 0.8)))
        train_rows, val_rows = labeled[:n], labeled[n:]
    if not val_rows:
        val_rows = train_rows[-max(1, len(train_rows) // 5):]
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    cfg.update({"pretrained": False, "allow_pretrained_fallback": False})
    model = build_model_from_config(cfg).to(device)
    checkpoint_path = resolve(args.checkpoint)
    load_checkpoint(checkpoint_path, model, map_location=device, strict=True)
    mode = args.unfreeze or cfg.get("unfreeze", "decoder")
    trainable = configure_trainable(model, mode)
    transform_cfg = dict(cfg)
    transform_cfg["augment_enable"] = True
    train_ds = ROIDataset(train_rows, image_size=cfg.get("image_size", 512), transform=build_stage2_train_transform(cfg.get("image_size", 512), transform_cfg))
    val_ds = ROIDataset(val_rows, image_size=cfg.get("image_size", 512), transform=build_stage2_eval_transform(cfg.get("image_size", 512), cfg=cfg))
    train_loader = DataLoader(train_ds, batch_size=int(cfg.get("batch_size", 2)), shuffle=True, num_workers=int(cfg.get("num_workers", 0)))
    val_loader = DataLoader(val_ds, batch_size=int(cfg.get("batch_size", 2)), shuffle=False, num_workers=int(cfg.get("num_workers", 0)))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(cfg.get("learning_rate", 1e-5)), weight_decay=float(cfg.get("weight_decay", 1e-4)))
    criterion = BCEDiceLoss(bce_weight=float(cfg.get("bce_weight", 0.5)), dice_weight=float(cfg.get("dice_weight", 0.5)), pos_weight=float(cfg.get("pos_weight", 12.0)))
    epochs = int(args.epochs or cfg.get("epochs", 5))
    threshold = float(cfg.get("threshold", 0.9))
    history = []
    best = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            image, target = batch["image"].to(device), batch["mask"].to(device)
            output = model(image)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        val = evaluate(model, val_loader, device, threshold)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": val["loss"], "val_dice": val["dice"], "val_iou": val["iou"], "trainable_parameter_tensors": len(trainable), "unfreeze": mode}
        history.append(row)
        print(row, flush=True)
        torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(), "config": cfg, "unfreeze": mode, "trainable_parameters": trainable}, out / "last_stage3.pt")
        if val["loss"] < best:
            best = val["loss"]
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(), "config": cfg, "unfreeze": mode, "trainable_parameters": trainable}, out / "best_stage3.pt")
    with (out / "history.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader(); writer.writerows(history)
    report = {"status": "passed", "manifest": str(manifest_path), "checkpoint": str(checkpoint_path), "epochs": epochs, "unfreeze": mode, "train_rows": len(train_rows), "val_rows": len(val_rows), "best_val_loss": best, "trainable_parameter_tensors": len(trainable)}
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    raise SystemExit(main())
