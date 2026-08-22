import argparse
import json
import sys
import time
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from scripts.train_stage2 import (  # noqa: E402
    build_device,
    build_epoch_train_rows,
    build_scaler,
    build_stage2_train_loader,
    load_stage2_rows,
    resolve_path,
)
from src.losses import BCEDiceLoss  # noqa: E402
from src.model import build_model_from_config  # noqa: E402
from src.parallel import (  # noqa: E402
    barrier,
    cleanup_distributed,
    init_distributed,
    is_main_process,
    local_batch_size_map,
    maybe_wrap_ddp,
    sync_train_stats,
    unwrap_model,
)
from src.trainer import (  # noqa: E402
    amp_autocast,
    batch_to_device,
    build_optimizer,
    load_checkpoint,
    load_compatible_checkpoint,
)
from src.utils import configure_torch_backend, ensure_dir, load_stage_config, set_seed  # noqa: E402


OOM_PATTERNS = (
    "out of memory",
    "cuda out of memory",
    "cublas_status_alloc_failed",
    "cudnn_status_alloc_failed",
)


def parse_args():
    parser = argparse.ArgumentParser(description="Probe native Stage2 batch sizes on real DDP batches")
    parser.add_argument("--config", required=True, help="Stage2 config path")
    parser.add_argument("--batch-640", type=int, required=True, help="Global batch for 640x640 samples")
    parser.add_argument("--batch-3840", type=int, required=True, help="Global batch for 3840x2160 samples")
    parser.add_argument("--steps", type=int, default=3, help="Number of training batches to run")
    parser.add_argument("--num-workers", type=int, default=-1, help="Override DataLoader workers")
    parser.add_argument("--output-dir", required=True, help="Directory for JSON probe output")
    return parser.parse_args()


def is_oom_error(exc):
    text = str(exc).lower()
    return any(pattern in text for pattern in OOM_PATTERNS)


def write_rank_result(output_dir, rank, payload):
    ensure_dir(output_dir)
    path = Path(output_dir) / f"rank{int(rank)}.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def load_rank_results(output_dir, world_size):
    rows = []
    for rank in range(int(world_size)):
        path = Path(output_dir) / f"rank{rank}.json"
        if path.exists():
            rows.append(json.loads(path.read_text(encoding="utf-8")))
    return rows


def main():
    args = parse_args()
    cfg = load_stage_config(resolve_path(args.config), "stage2")
    cfg["batch_size_by_image_size"] = {
        **dict(cfg.get("batch_size_by_image_size", {})),
        "640x640": int(args.batch_640),
        "3840x2160": int(args.batch_3840),
    }
    if int(args.num_workers) >= 0:
        cfg["num_workers"] = int(args.num_workers)

    dist_context = init_distributed(cfg)
    rank = int(dist_context.get("rank", 0))
    output_dir = Path(args.output_dir)

    try:
        set_seed(int(cfg.get("seed", 42)) + rank)
        configure_torch_backend(cfg)
        device = build_device(cfg, dist_context)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        defect_train_rows, _defect_val_rows, normal_train_rows, _normal_val_rows = load_stage2_rows(cfg)
        epoch_train_rows, sampling_summary = build_epoch_train_rows(
            defect_train_rows=defect_train_rows,
            normal_train_rows=normal_train_rows,
            hard_normal_rows=[],
            epoch_seed=int(cfg.get("seed", 42)) + 1,
            cfg=cfg,
        )
        train_loader = build_stage2_train_loader(
            epoch_train_rows,
            cfg,
            device,
            seed=int(cfg.get("seed", 42)) + 1,
            dist_context=dist_context,
        )

        model = build_model_from_config(cfg)
        model.to(device)

        checkpoint_text = str(cfg.get("stage1_checkpoint", "")).strip()
        checkpoint_path = resolve_path(checkpoint_text) if checkpoint_text else None
        if checkpoint_path is not None:
            if bool(cfg.get("stage1_load_strict", True)):
                load_checkpoint(checkpoint_path, model, map_location=device, strict=True)
            else:
                load_compatible_checkpoint(checkpoint_path, model, map_location=device)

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
        ).to(device)
        optimizer = build_optimizer(model, cfg)
        scaler = build_scaler(cfg, device)
        model, parallel_summary = maybe_wrap_ddp(model, cfg, device, dist_context)
        use_amp = device.type == "cuda" and scaler is not None and scaler.is_enabled()

        model.train()
        base_model = unwrap_model(model)
        if hasattr(base_model, "apply_encoder_freeze_mode"):
            base_model.apply_encoder_freeze_mode()

        start_time = time.time()
        total_loss = 0.0
        total_samples = 0
        completed_steps = 0
        for step, batch in enumerate(train_loader):
            if step >= int(args.steps):
                break
            images, masks = batch_to_device(batch, device)
            batch_size = int(images.shape[0])
            optimizer.zero_grad(set_to_none=True)
            with amp_autocast(device, enabled=use_amp):
                output = model(images)
                loss = criterion(output, masks)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            total_loss += float(loss.detach()) * batch_size
            total_samples += batch_size
            completed_steps += 1

        if completed_steps == 0:
            raise RuntimeError("No probe steps completed; train loader is empty")
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        stats = sync_train_stats(
            {
                "loss": total_loss / max(1, total_samples),
                "sample_count": total_samples,
            },
            device,
            dist_context,
        )
        max_alloc_gb = 0.0
        max_reserved_gb = 0.0
        if device.type == "cuda":
            max_alloc_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            max_reserved_gb = torch.cuda.max_memory_reserved(device) / (1024 ** 3)

        result = {
            "ok": True,
            "rank": rank,
            "world_size": int(dist_context.get("world_size", 1)),
            "batch_640": int(args.batch_640),
            "batch_3840": int(args.batch_3840),
            "local_batch_by_image_size": local_batch_size_map(cfg["batch_size_by_image_size"], dist_context),
            "steps": completed_steps,
            "sample_count": int(total_samples),
            "loss": float(stats["loss"]),
            "max_allocated_gb": round(max_alloc_gb, 3),
            "max_reserved_gb": round(max_reserved_gb, 3),
            "elapsed_sec": round(time.time() - start_time, 3),
            "sampling_summary": sampling_summary,
            "native_batch_summary": getattr(train_loader, "native_batch_summary", []),
            "parallel": parallel_summary,
        }
        write_rank_result(output_dir, rank, result)
        barrier(dist_context)

        if is_main_process(dist_context):
            rows = load_rank_results(output_dir, int(dist_context.get("world_size", 1)))
            summary = {
                "ok": all(row.get("ok", False) for row in rows),
                "batch_640": int(args.batch_640),
                "batch_3840": int(args.batch_3840),
                "rank_count": len(rows),
                "max_allocated_gb": max((float(row.get("max_allocated_gb", 0.0)) for row in rows), default=0.0),
                "max_reserved_gb": max((float(row.get("max_reserved_gb", 0.0)) for row in rows), default=0.0),
                "loss": float(stats["loss"]),
                "results": rows,
            }
            (output_dir / "summary.json").write_text(
                json.dumps(summary, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            print(json.dumps(summary, sort_keys=True))
    except RuntimeError as exc:
        payload = {
            "ok": False,
            "rank": rank,
            "batch_640": int(args.batch_640),
            "batch_3840": int(args.batch_3840),
            "oom": is_oom_error(exc),
            "error": str(exc),
        }
        write_rank_result(output_dir, rank, payload)
        if payload["oom"] and torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise
    finally:
        cleanup_distributed(dist_context)


if __name__ == "__main__":
    main()
