import argparse
import json
import sys
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from scripts.train_stage1 import build_stage1_loaders_from_rows
from scripts.train_stage2 import (
    build_epoch_train_rows,
    build_stage2_train_loader,
    load_stage2_rows,
)
from src.datasets import image_size_key_from_row, reverse_image_size_key
from src.losses import BCEDiceLoss
from src.model import build_model_from_config
from src.parallel import (
    barrier,
    cleanup_distributed,
    init_distributed,
    is_main_process,
    maybe_wrap_ddp,
    sync_train_stats,
    unwrap_model,
)
from src.trainer import (
    batch_to_device,
    build_amp_grad_scaler,
    build_optimizer,
    load_checkpoint,
    load_compatible_checkpoint,
)
from src.utils import configure_torch_backend, load_stage_config, read_csv_rows, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Probe one real training step for batch-size tuning.")
    parser.add_argument("--stage", choices=["stage1", "stage2"], required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--image-size-key", default="", help="Stage2 only, e.g. 640x640 or 3840x2160")
    parser.add_argument("--output-json", required=True)
    return parser.parse_args()


def resolve_path(path_text):
    path = Path(path_text)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def load_cfg(args):
    cfg = load_stage_config(resolve_path(args.config), args.stage)
    if args.stage == "stage1":
        cfg["batch_size"] = int(args.batch_size)
    else:
        key = str(args.image_size_key).strip()
        if not key:
            raise ValueError("--image-size-key is required for stage2 probes")
        mapping = dict(cfg.get("batch_size_by_image_size", {}))
        mapping[key] = int(args.batch_size)
        cfg["batch_size_by_image_size"] = mapping
    return cfg


def matches_image_size(row, wanted_key):
    key = image_size_key_from_row(row)
    return key == wanted_key or reverse_image_size_key(key) == wanted_key


def build_stage1_loader(cfg, device, dist_context):
    train_rows = read_csv_rows(resolve_path(cfg["train_index_path"]))
    val_rows = []
    train_loader, _, _, _ = build_stage1_loaders_from_rows(
        train_rows,
        val_rows,
        cfg,
        device,
        seed=int(cfg.get("seed", 42)) + 17,
        dist_context=dist_context,
    )
    return train_loader


def build_stage2_loader(cfg, args, device, dist_context):
    defect_train_rows, _, normal_train_rows, _ = load_stage2_rows(cfg)
    epoch_rows, _ = build_epoch_train_rows(
        defect_train_rows,
        normal_train_rows,
        hard_normal_rows=[],
        epoch_seed=int(cfg.get("seed", 42)) + 17,
        cfg=cfg,
    )
    wanted_key = str(args.image_size_key).strip()
    epoch_rows = [row for row in epoch_rows if matches_image_size(row, wanted_key)]
    if not epoch_rows:
        raise ValueError(f"No stage2 rows found for image size {wanted_key}")
    return build_stage2_train_loader(epoch_rows, cfg, device, seed=int(cfg.get("seed", 42)) + 17, dist_context=dist_context)


def build_criterion(cfg, device):
    criterion = BCEDiceLoss(
        bce_weight=float(cfg.get("bce_weight", 0.5)),
        dice_weight=float(cfg.get("dice_weight", 0.5)),
        pos_weight=float(cfg.get("pos_weight", 12.0)),
        normal_fp_loss_weight=float(cfg.get("normal_fp_loss_weight", 0.0)),
        normal_fp_topk_ratio=float(cfg.get("normal_fp_topk_ratio", 1.0)),
        deep_supervision_weight=float(cfg.get("deep_supervision_weight", 0.0)),
        deep_supervision_decay=float(cfg.get("deep_supervision_decay", 0.5)),
        boundary_aux_weight=float(cfg.get("boundary_aux_weight", 0.0)),
        boundary_width=int(cfg.get("boundary_width", 3)),
    )
    criterion.to(device)
    return criterion


def load_stage2_checkpoint(cfg, model, device):
    stage1_checkpoint_text = str(cfg.get("stage1_checkpoint", "")).strip()
    if not stage1_checkpoint_text:
        return
    checkpoint_path = resolve_path(stage1_checkpoint_text)
    if bool(cfg.get("stage1_load_strict", True)):
        load_checkpoint(checkpoint_path, model, map_location=device, strict=True)
    else:
        load_compatible_checkpoint(checkpoint_path, model, map_location=device)


def one_train_step(model, loader, criterion, optimizer, scaler, device, amp_enabled):
    model.train()
    base_model = unwrap_model(model)
    if hasattr(base_model, "set_encoder_trainable"):
        base_model.set_encoder_trainable(True)
    if hasattr(base_model, "apply_encoder_freeze_mode"):
        base_model.apply_encoder_freeze_mode()

    batch = next(iter(loader))
    images, masks = batch_to_device(batch, device)
    observed_batch = int(images.shape[0])
    optimizer.zero_grad(set_to_none=True)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    use_amp = bool(amp_enabled) and scaler is not None and scaler.is_enabled()
    with torch.amp.autocast(device_type="cuda", enabled=use_amp) if device.type == "cuda" else torch.no_grad():
        logits = model(images)
        loss = criterion(logits, masks)

    if use_amp:
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        optimizer.step()

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    return float(loss.detach()), observed_batch


def memory_stats(device):
    if device.type != "cuda":
        return {
            "max_allocated_gb": 0.0,
            "max_reserved_gb": 0.0,
            "current_allocated_gb": 0.0,
            "current_reserved_gb": 0.0,
            "free_after_gb": 0.0,
            "total_gb": 0.0,
        }
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    gb = 1024 ** 3
    return {
        "max_allocated_gb": float(torch.cuda.max_memory_allocated(device) / gb),
        "max_reserved_gb": float(torch.cuda.max_memory_reserved(device) / gb),
        "current_allocated_gb": float(torch.cuda.memory_allocated(device) / gb),
        "current_reserved_gb": float(torch.cuda.memory_reserved(device) / gb),
        "free_after_gb": float(free_bytes / gb),
        "total_gb": float(total_bytes / gb),
    }


def gather_stats(local_stats, dist_context):
    if not dist_context.get("distributed", False):
        return [local_stats]

    import torch.distributed as dist

    gathered = [None for _ in range(int(dist_context["world_size"]))]
    dist.all_gather_object(gathered, local_stats, group=dist_context.get("object_group"))
    return gathered


def main():
    args = parse_args()
    cfg = load_cfg(args)
    dist_context = init_distributed(cfg)
    try:
        set_seed(int(cfg.get("seed", 42)))
        configure_torch_backend(cfg)
        device = torch.device("cuda", int(dist_context["local_rank"])) if dist_context.get("distributed") else torch.device("cuda" if torch.cuda.is_available() else "cpu")

        loader = build_stage1_loader(cfg, device, dist_context) if args.stage == "stage1" else build_stage2_loader(cfg, args, device, dist_context)
        model = build_model_from_config(cfg)
        model.to(device)
        if args.stage == "stage2":
            load_stage2_checkpoint(cfg, model, device)

        criterion = build_criterion(cfg, device)
        optimizer = build_optimizer(model, cfg)
        scaler = build_amp_grad_scaler(device, enabled=bool(cfg.get("amp", True)) and device.type == "cuda")

        if dist_context.get("distributed", False):
            model, _ = maybe_wrap_ddp(model, cfg, device, dist_context)

        loss, observed_batch = one_train_step(
            model=model,
            loader=loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            amp_enabled=bool(cfg.get("amp", True)),
        )
        local_stats = {
            "rank": int(dist_context.get("rank", 0)),
            "local_rank": int(dist_context.get("local_rank", 0)),
            "stage": args.stage,
            "image_size_key": args.image_size_key,
            "requested_batch_size": int(args.batch_size),
            "observed_local_batch_size": observed_batch,
            "loss": loss,
            **memory_stats(device),
        }
        gathered = gather_stats(local_stats, dist_context)
        if is_main_process(dist_context):
            output = {
                "ok": True,
                "stage": args.stage,
                "image_size_key": args.image_size_key,
                "requested_batch_size": int(args.batch_size),
                "max_reserved_gb": max(item["max_reserved_gb"] for item in gathered),
                "max_allocated_gb": max(item["max_allocated_gb"] for item in gathered),
                "min_free_after_gb": min(item["free_after_gb"] for item in gathered),
                "ranks": gathered,
            }
            output_path = resolve_path(args.output_json)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(output, indent=2, sort_keys=True), encoding="utf-8")
            print(json.dumps(output, sort_keys=True))
        barrier(dist_context)
    except torch.cuda.OutOfMemoryError as exc:
        if is_main_process(dist_context):
            print(f"OOM: {exc}", file=sys.stderr)
        raise
    finally:
        cleanup_distributed(dist_context)


if __name__ == "__main__":
    main()
