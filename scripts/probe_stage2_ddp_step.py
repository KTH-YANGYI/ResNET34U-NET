import argparse
import itertools
import json
import sys
from pathlib import Path

import torch

try:
    import yaml
except Exception:
    yaml = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from scripts.train_stage2 import (
    build_device,
    build_scaler,
    build_stage2_train_loader,
    load_stage2_rows,
    resolve_path,
)
from src.losses import BCEDiceLoss
from src.model import build_model_from_config, collect_model_diagnostics
from src.parallel import cleanup_distributed, init_distributed, is_main_process, maybe_wrap_ddp
from src.trainer import build_optimizer, load_checkpoint, load_compatible_checkpoint, train_one_epoch
from src.utils import configure_torch_backend, load_stage_config, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Run a short Stage2 DDP training probe")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--max-batches", type=int, default=1)
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override one flat stage2 config key; VALUE is parsed as YAML when available.",
    )
    return parser.parse_args()


def parse_override_value(text):
    if yaml is not None:
        return yaml.safe_load(text)

    lowered = str(text).strip().lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def apply_overrides(cfg, overrides):
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"--set expects KEY=VALUE, got: {item}")
        key, value = item.split("=", 1)
        key = key.strip()
        if key == "":
            raise ValueError(f"--set key cannot be empty: {item}")
        cfg[key] = parse_override_value(value)


def limited_loader(loader, max_batches):
    yield from itertools.islice(loader, int(max_batches))


def sdp_summary():
    if not torch.cuda.is_available():
        return {}
    return {
        "flash_sdp_enabled": bool(torch.backends.cuda.flash_sdp_enabled()),
        "mem_efficient_sdp_enabled": bool(torch.backends.cuda.mem_efficient_sdp_enabled()),
        "math_sdp_enabled": bool(torch.backends.cuda.math_sdp_enabled()),
    }


def cuda_memory_summary():
    if not torch.cuda.is_available():
        return {}
    return {
        f"gpu{index}_max_allocated_gb": round(torch.cuda.max_memory_allocated(index) / (1024**3), 3)
        for index in range(torch.cuda.device_count())
    }


def main():
    args = parse_args()
    cfg = load_stage_config(resolve_path(args.config), "stage2")
    apply_overrides(cfg, args.set)
    dist_context = init_distributed(cfg)

    try:
        set_seed(int(cfg.get("seed", 42)))
        configure_torch_backend(cfg)
        device = build_device(cfg, dist_context)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        defect_train_rows, _, normal_train_rows, _ = load_stage2_rows(cfg)
        train_rows = list(defect_train_rows) + list(normal_train_rows)
        train_loader = build_stage2_train_loader(
            train_rows,
            cfg,
            device,
            seed=int(cfg.get("seed", 42)),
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
        )
        criterion.to(device)

        optimizer = build_optimizer(model, cfg)
        scaler = build_scaler(cfg, device)
        if dist_context.get("distributed", False):
            model, parallel_summary = maybe_wrap_ddp(model, cfg, device, dist_context)
        else:
            parallel_summary = {"ddp": False}

        if is_main_process(dist_context):
            print(
                json.dumps(
                    {
                        "device": str(device),
                        "parallel": parallel_summary,
                        "sdp": sdp_summary(),
                        "model": collect_model_diagnostics(model),
                        "native_batch_summary": getattr(train_loader, "native_batch_summary", None),
                        "max_batches": int(args.max_batches),
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                flush=True,
            )

        stats = train_one_epoch(
            model=model,
            loader=limited_loader(train_loader, args.max_batches),
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            progress_desc=None,
        )

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        if is_main_process(dist_context):
            print(
                json.dumps(
                    {
                        "ok": True,
                        "stats": stats,
                        "memory": cuda_memory_summary(),
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                flush=True,
            )
    finally:
        cleanup_distributed(dist_context)


if __name__ == "__main__":
    main()
