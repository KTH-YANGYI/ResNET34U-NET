import argparse
import json
import os
import random
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.datasets import (  # noqa: E402
    ROIDataset,
    build_same_size_batch_sampler,
    build_stage2_eval_transform,
    build_stage2_train_transform,
    resolve_stage2_image_size,
    stage2_batch_size_by_image_size,
    stage2_uses_native_size,
)
from src.dinov3_crack import DINOv3CrackLoss, build_dinov3_crack_model  # noqa: E402
from src.metrics import compare_stage2_results  # noqa: E402
from src.mining import (  # noqa: E402
    build_hard_normal_pool,
    resolve_hard_normal_count,
    sample_rows_with_frame_gap,
    save_stage2_hard_normal_outputs,
)
from src.parallel import model_state_dict  # noqa: E402
from src.samples import load_samples, split_samples  # noqa: E402
from src.trainer import EarlyStopper, build_amp_grad_scaler, validate_stage2  # noqa: E402
from src.trainer import amp_autocast, batch_to_device, build_progress  # noqa: E402
from src.utils import (  # noqa: E402
    configure_torch_backend,
    ensure_dir,
    load_stage_config,
    read_csv_rows,
    save_json,
    seed_worker,
    set_seed,
    write_csv_rows,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train a separated DINOv3 crack segmentation model")
    parser.add_argument("--config", type=str, required=True, help="Path to DINOv3 experiment config")
    return parser.parse_args()


def resolve_path(path_text):
    path = Path(os.path.expandvars(os.path.expanduser(str(path_text))))
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def expand_env_values(value):
    if isinstance(value, dict):
        return {key: expand_env_values(item) for key, item in value.items()}
    if isinstance(value, list):
        return [expand_env_values(item) for item in value]
    if isinstance(value, str):
        return os.path.expandvars(os.path.expanduser(value))
    return value


def build_device(cfg):
    if str(cfg.get("device", "cuda")).lower() == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def sample_normal_rows(normal_rows, k, seed):
    return sample_rows_with_frame_gap(normal_rows, k=k, seed=seed, min_frame_gap=0)


def count_rows_by_device(rows):
    counter = {}
    for row in rows:
        device = str(row.get("device", "")).strip() or "unknown"
        counter[device] = counter.get(device, 0) + 1
    return dict(sorted(counter.items(), key=lambda item: item[0]))


def stage2_row_key(row):
    return (
        str(row.get("sample_id", "")).strip(),
        str(row.get("image_name", "")).strip(),
        str(row.get("image_path", "")).strip(),
    )


def sample_hard_normal_rows(hard_normal_rows, k, seed, max_repeats_per_row=2):
    if int(k) <= 0 or len(hard_normal_rows) == 0:
        return []

    max_repeats_per_row = max(1, int(max_repeats_per_row))
    max_sample_count = len(hard_normal_rows) * max_repeats_per_row
    k = min(int(k), max_sample_count)

    selected_rows = sample_rows_with_frame_gap(
        hard_normal_rows,
        k=k,
        seed=seed,
        min_frame_gap=0,
        score_key="hard_score",
        descending=True,
    )
    if len(selected_rows) >= k:
        return selected_rows

    refill_pool = selected_rows or sorted(
        list(hard_normal_rows),
        key=lambda row: (float(row.get("hard_score", 0.0)), stage2_row_key(row)),
        reverse=True,
    )
    rng = random.Random(seed + 1009)
    while len(selected_rows) < int(k) and len(refill_pool) > 0:
        shuffled_pool = list(refill_pool)
        rng.shuffle(shuffled_pool)
        for row in shuffled_pool:
            row_count = sum(1 for selected_row in selected_rows if stage2_row_key(selected_row) == stage2_row_key(row))
            if row_count >= max_repeats_per_row:
                continue
            selected_rows.append(row)
            if len(selected_rows) >= int(k):
                break
    return selected_rows


def should_refresh_hard_normal(epoch, cfg):
    if not bool(cfg.get("use_hard_normal_replay", False)):
        return False
    if float(cfg.get("stage2_hard_normal_ratio", 0.0)) <= 0.0 and float(cfg.get("hard_normal_k_factor", 0.0)) <= 0.0:
        return False
    warmup_epochs = int(cfg.get("hard_normal_warmup_epochs", 2))
    refresh_every = max(1, int(cfg.get("hard_normal_refresh_every", 2)))
    if int(epoch) < warmup_epochs:
        return False
    return (int(epoch) - warmup_epochs) % refresh_every == 0


def build_epoch_train_rows(defect_train_rows, normal_train_rows, hard_normal_rows, epoch_seed, cfg):
    defect_train_rows = list(defect_train_rows)
    normal_train_rows = list(normal_train_rows)
    hard_normal_rows = list(hard_normal_rows)

    random_normal_k_factor = float(cfg.get("random_normal_k_factor", 1.0))
    target_normal_budget_count = int(round(len(defect_train_rows) * random_normal_k_factor))
    hard_normal_max_repeats = max(1, int(cfg.get("hard_normal_max_repeats_per_epoch", 2)))

    if bool(cfg.get("use_hard_normal_replay", False)) and len(hard_normal_rows) > 0:
        requested_hard_normal_count = min(
            target_normal_budget_count,
            resolve_hard_normal_count(
                defect_count=len(defect_train_rows),
                random_normal_count=target_normal_budget_count,
                cfg=cfg,
            ),
        )
        target_hard_normal_count = min(
            requested_hard_normal_count,
            len(hard_normal_rows) * hard_normal_max_repeats,
        )
    else:
        requested_hard_normal_count = 0
        target_hard_normal_count = 0

    target_random_normal_count = max(0, target_normal_budget_count - target_hard_normal_count)
    sampled_hard_normal_rows = sample_hard_normal_rows(
        hard_normal_rows=hard_normal_rows,
        k=target_hard_normal_count,
        seed=epoch_seed + 97,
        max_repeats_per_row=hard_normal_max_repeats,
    )
    hard_normal_keys = {stage2_row_key(row) for row in sampled_hard_normal_rows}
    random_candidate_rows = [
        row
        for row in normal_train_rows
        if stage2_row_key(row) not in hard_normal_keys
    ]
    if len(random_candidate_rows) < target_random_normal_count:
        random_candidate_rows = normal_train_rows
    sampled_normal_rows = sample_normal_rows(
        normal_rows=random_candidate_rows,
        k=target_random_normal_count,
        seed=epoch_seed,
    )

    epoch_rows = defect_train_rows + sampled_normal_rows + sampled_hard_normal_rows
    rng = random.Random(epoch_seed)
    rng.shuffle(epoch_rows)
    return epoch_rows, {
        "normal_budget_count": target_normal_budget_count,
        "requested_hard_normal_count": requested_hard_normal_count,
        "target_random_normal_count": target_random_normal_count,
        "target_hard_normal_count": target_hard_normal_count,
        "random_normal_count": len(sampled_normal_rows),
        "hard_normal_count": len(sampled_hard_normal_rows),
        "hard_pool_size": len(hard_normal_rows),
        "hard_normal_max_repeats_per_epoch": hard_normal_max_repeats,
        "train_device_counts": count_rows_by_device(epoch_rows),
    }


def build_stage2_train_loader(rows, cfg, device, seed=None, dist_context=None):
    del dist_context
    image_size = resolve_stage2_image_size(cfg)
    batch_size = int(cfg.get("batch_size", 4))
    num_workers = int(cfg.get("num_workers", 8))
    if seed is None:
        seed = int(cfg.get("seed", 42))

    dataset = ROIDataset(
        rows,
        image_size=image_size,
        transform=build_stage2_train_transform(image_size, cfg=cfg),
    )
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    worker_init_fn = seed_worker if num_workers > 0 else None
    persistent_workers = num_workers > 0

    if stage2_uses_native_size(cfg):
        batch_sampler = build_same_size_batch_sampler(
            rows=rows,
            cfg=cfg,
            default_batch_size=batch_size,
            batch_size_by_image_size=stage2_batch_size_by_image_size(cfg),
            shuffle=True,
            seed=seed,
        )
        return DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            pin_memory=device.type == "cuda",
            worker_init_fn=worker_init_fn,
            generator=generator,
            persistent_workers=persistent_workers,
        )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=worker_init_fn,
        generator=generator,
        persistent_workers=persistent_workers,
    )


def eval_batch_size_by_image_size(cfg):
    mapping = cfg.get("eval_batch_size_by_image_size", cfg.get("stage2_eval_batch_size_by_image_size", None))
    if mapping is None:
        mapping = stage2_batch_size_by_image_size(cfg)
    if mapping is None:
        return {}
    return {str(key).strip(): int(value) for key, value in dict(mapping).items()}


def build_stage2_val_loader(defect_val_rows, normal_val_rows, cfg, device, dist_context=None):
    del dist_context
    image_size = resolve_stage2_image_size(cfg)
    batch_size = int(cfg.get("eval_batch_size", cfg.get("stage2_eval_batch_size", cfg.get("batch_size", 4))))
    num_workers = int(cfg.get("num_workers", 8))
    rows = list(defect_val_rows) + list(normal_val_rows)
    dataset = ROIDataset(
        rows,
        image_size=image_size,
        transform=build_stage2_eval_transform(image_size, cfg=cfg),
    )
    generator = torch.Generator()
    generator.manual_seed(int(cfg.get("seed", 42)))
    worker_init_fn = seed_worker if num_workers > 0 else None
    persistent_workers = num_workers > 0

    if stage2_uses_native_size(cfg):
        batch_sampler = build_same_size_batch_sampler(
            rows=rows,
            cfg=cfg,
            default_batch_size=batch_size,
            batch_size_by_image_size=eval_batch_size_by_image_size(cfg),
            shuffle=False,
            seed=int(cfg.get("seed", 42)),
        )
        return DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            pin_memory=device.type == "cuda",
            worker_init_fn=worker_init_fn,
            generator=generator,
            persistent_workers=persistent_workers,
        )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=worker_init_fn,
        generator=generator,
        persistent_workers=persistent_workers,
    )


def build_threshold_grid(cfg):
    if "threshold_grid" in cfg:
        return [float(item) for item in cfg["threshold_grid"]]

    start = float(cfg.get("threshold_grid_start", 0.10))
    end = float(cfg.get("threshold_grid_end", 0.90))
    step = float(cfg.get("threshold_grid_step", 0.02))
    if step <= 0:
        raise ValueError("threshold_grid_step must be positive")
    values = []
    current = start
    while current <= end + 1e-8:
        values.append(round(current, 6))
        current += step
    if not values or abs(values[-1] - end) > 1e-8:
        values.append(round(end, 6))
    return values


def build_min_area_grid(cfg):
    values = cfg.get("min_area_grid", [0, 8, 16, 24, 32, 48])
    return [int(item) for item in values]


def load_stage2_rows(cfg):
    samples_path = str(cfg.get("samples_path", "")).strip()
    if samples_path:
        sample_rows = load_samples(samples_path, PROJECT_ROOT)
        return split_samples(sample_rows)

    defect_train_rows = read_csv_rows(resolve_path(cfg["defect_train_manifest"]))
    defect_val_rows = read_csv_rows(resolve_path(cfg["defect_val_manifest"]))
    normal_train_rows = read_csv_rows(resolve_path(cfg["normal_train_manifest"]))
    normal_val_rows = read_csv_rows(resolve_path(cfg["normal_val_manifest"]))
    return defect_train_rows, defect_val_rows, normal_train_rows, normal_val_rows


def save_history_csv(path, history_rows):
    fieldnames = [
        "epoch",
        "train_loss",
        "defect_dice",
        "defect_iou",
        "defect_image_recall",
        "normal_fpr",
        "normal_count",
        "normal_fp_count",
        "normal_fp_pixel_sum",
        "normal_fp_pixel_mean",
        "normal_fp_pixel_median",
        "normal_fp_pixel_p95",
        "normal_largest_fp_area_mean",
        "normal_largest_fp_area_median",
        "normal_largest_fp_area_p95",
        "normal_largest_fp_area_max",
        "pixel_precision_defect_macro",
        "pixel_recall_defect_macro",
        "pixel_f1_defect_macro",
        "pixel_precision_labeled_micro",
        "pixel_recall_labeled_micro",
        "pixel_f1_labeled_micro",
        "pixel_auprc_all_labeled",
        "component_recall_3px",
        "component_precision_3px",
        "component_f1_3px",
        "boundary_f1_3px",
        "threshold",
        "min_area",
        "stage2_score",
        "normal_budget_count",
        "requested_hard_normal_count",
        "target_random_normal_count",
        "target_hard_normal_count",
        "random_normal_count",
        "hard_normal_count",
        "hard_pool_size",
        "hard_normal_max_repeats_per_epoch",
        "train_device_counts_json",
        "lr_encoder",
        "lr_decoder",
    ]
    write_csv_rows(path, history_rows, fieldnames)


STAGE2_SUMMARY_KEYS = [
    "defect_dice",
    "defect_iou",
    "defect_image_recall",
    "normal_fpr",
    "normal_count",
    "normal_fp_count",
    "normal_fp_pixel_sum",
    "normal_fp_pixel_mean",
    "normal_fp_pixel_median",
    "normal_fp_pixel_p95",
    "normal_largest_fp_area_mean",
    "normal_largest_fp_area_median",
    "normal_largest_fp_area_p95",
    "normal_largest_fp_area_max",
    "pixel_precision_defect_macro",
    "pixel_recall_defect_macro",
    "pixel_f1_defect_macro",
    "pixel_precision_labeled_micro",
    "pixel_recall_labeled_micro",
    "pixel_f1_labeled_micro",
    "pixel_auprc_all_labeled",
    "component_recall_3px",
    "component_precision_3px",
    "component_f1_3px",
    "boundary_f1_3px",
    "threshold",
    "min_area",
    "stage2_score",
]


def summarize_stage2_result(val_stats):
    summary = {}
    for key in STAGE2_SUMMARY_KEYS:
        if key in {"normal_count", "normal_fp_count", "min_area"}:
            summary[key] = int(val_stats[key])
        else:
            summary[key] = float(val_stats[key])
    return summary


def build_optimizer(model, cfg):
    encoder_params = [param for param in model.encoder_parameters() if param.requires_grad]
    decoder_params = [param for param in model.decoder_parameters() if param.requires_grad]
    param_groups = []
    if encoder_params:
        param_groups.append(
            {
                "params": encoder_params,
                "lr": float(cfg.get("encoder_lr", 1e-5)),
                "weight_decay": float(cfg.get("weight_decay", 1e-4)),
                "name": "encoder",
            }
        )
    if decoder_params:
        param_groups.append(
            {
                "params": decoder_params,
                "lr": float(cfg.get("decoder_lr", 1e-4)),
                "weight_decay": float(cfg.get("weight_decay", 1e-4)),
                "name": "decoder",
            }
        )
    if not param_groups:
        raise ValueError("No trainable DINOv3 segmentation parameters found")
    return torch.optim.AdamW(param_groups)


def group_lr(optimizer, name):
    for group in optimizer.param_groups:
        if group.get("name") == name:
            return float(group["lr"])
    return 0.0


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, amp_enabled=True, progress_desc=None):
    model.train()
    if hasattr(model, "apply_encoder_freeze_mode"):
        model.apply_encoder_freeze_mode()

    use_amp = bool(amp_enabled) and device.type == "cuda" and scaler is not None and scaler.is_enabled()
    total_loss = 0.0
    total_samples = 0
    progress = build_progress(loader, desc=progress_desc, leave=False)

    try:
        for batch in progress:
            images, masks = batch_to_device(batch, device)
            batch_size = int(images.shape[0])
            optimizer.zero_grad(set_to_none=True)
            with amp_autocast(device, enabled=use_amp):
                output = model(images)
                loss = criterion(output, masks)
            if not torch.isfinite(loss):
                raise ValueError(f"Training produced non-finite loss: {float(loss.detach())}")
            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            total_loss += float(loss.detach()) * batch_size
            total_samples += batch_size
            progress.set_postfix(avg_loss=f"{total_loss / max(1, total_samples):.4f}")
    finally:
        progress.close()

    if total_samples == 0:
        raise ValueError("Training loader is empty")

    return {
        "loss": total_loss / total_samples,
        "sample_count": total_samples,
        "lr_encoder": group_lr(optimizer, "encoder"),
        "lr_decoder": group_lr(optimizer, "decoder"),
    }


def main():
    args = parse_args()
    cfg = expand_env_values(load_stage_config(resolve_path(args.config), "stage2"))

    set_seed(int(cfg.get("seed", 42)))
    configure_torch_backend(cfg)
    device = build_device(cfg)

    defect_train_rows, defect_val_rows, normal_train_rows, normal_val_rows = load_stage2_rows(cfg)
    val_loader = build_stage2_val_loader(defect_val_rows, normal_val_rows, cfg, device, dist_context=None)

    model = build_dinov3_crack_model(cfg).to(device)
    criterion = DINOv3CrackLoss(
        bce_weight=float(cfg.get("bce_weight", 0.5)),
        dice_weight=float(cfg.get("dice_weight", 0.5)),
        pos_weight=float(cfg.get("pos_weight", 12.0)),
        normal_fp_loss_weight=float(cfg.get("normal_fp_loss_weight", 0.5)),
        normal_fp_topk_ratio=float(cfg.get("normal_fp_topk_ratio", 0.02)),
        image_gate_loss_weight=float(cfg.get("dinov3_image_gate_loss_weight", 0.25)),
        image_pos_weight=float(cfg.get("dinov3_image_pos_weight", 1.0)),
    ).to(device)
    optimizer = build_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=float(cfg.get("lr_factor", 0.5)),
        patience=int(cfg.get("lr_patience", 3)),
        min_lr=float(cfg.get("min_lr", 1e-7)),
    )
    scaler = build_amp_grad_scaler(device, enabled=bool(cfg.get("amp", True)))

    save_dir = resolve_path(cfg["save_dir"])
    ensure_dir(save_dir)
    save_json(save_dir / "resolved_config.json", cfg)

    best_ckpt_path = save_dir / "best_dinov3_stage2.pt"
    last_ckpt_path = save_dir / "last_dinov3_stage2.pt"
    history_path = save_dir / "history.csv"

    epochs = int(cfg.get("epochs", 30))
    target_normal_fpr = float(cfg.get("target_normal_fpr", 0.10))
    lambda_fpr_penalty = float(cfg.get("lambda_fpr_penalty", 2.0))
    threshold_values = build_threshold_grid(cfg) if bool(cfg.get("train_eval_postprocess_search", True)) else None
    min_area_values = build_min_area_grid(cfg) if bool(cfg.get("train_eval_postprocess_search", True)) else None
    early_stopper = EarlyStopper(
        patience=int(cfg.get("early_stop_patience", 10)),
        mode="max",
        min_delta=float(cfg.get("early_stop_min_delta", 0.0)),
    )

    print(f"device = {device}")
    print(f"save_dir = {save_dir}")
    print(f"defect_train_count = {len(defect_train_rows)}")
    print(f"normal_train_count = {len(normal_train_rows)}")
    print(f"defect_val_count = {len(defect_val_rows)}")
    print(f"normal_val_count = {len(normal_val_rows)}")
    print(f"dinov3_model_name = {cfg.get('dinov3_model_name')}")
    print(f"dinov3_decoder = {cfg.get('dinov3_decoder')}")
    print(f"dinov3_freeze_backbone = {cfg.get('dinov3_freeze_backbone', True)}")

    history_rows = []
    best_stage2_result = None
    hard_normal_rows = []
    hard_normal_summary = {"pool_size": 0, "count_by_device": {}, "top_score": 0.0}

    for epoch_index in range(epochs):
        epoch = epoch_index + 1
        epoch_seed = int(cfg.get("seed", 42)) + epoch
        epoch_train_rows, epoch_sampling_summary = build_epoch_train_rows(
            defect_train_rows,
            normal_train_rows,
            hard_normal_rows,
            epoch_seed,
            cfg,
        )
        train_loader = build_stage2_train_loader(epoch_train_rows, cfg, device, seed=epoch_seed, dist_context=None)
        train_stats = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            amp_enabled=bool(cfg.get("amp", True)),
            progress_desc=f"DINOv3 train {epoch}/{epochs}",
        )
        val_stats = validate_stage2(
            model=model,
            loader=val_loader,
            device=device,
            threshold=float(cfg.get("train_eval_threshold", cfg.get("threshold", 0.5))),
            min_area=int(cfg.get("train_eval_min_area", 0)),
            threshold_values=threshold_values,
            min_area_values=min_area_values,
            target_normal_fpr=target_normal_fpr,
            lambda_fpr_penalty=lambda_fpr_penalty,
            progress_desc=f"DINOv3 val {epoch}/{epochs}",
            amp_enabled=bool(cfg.get("amp", True)),
        )
        scheduler.step(float(val_stats["stage2_score"]))
        should_stop, _ = early_stopper.step(float(val_stats["stage2_score"]))

        current_is_best = compare_stage2_results(
            val_stats,
            best_stage2_result,
            target_normal_fpr=target_normal_fpr,
        )
        if current_is_best:
            best_stage2_result = {
                **summarize_stage2_result(val_stats),
                "hard_normal_summary": hard_normal_summary,
            }

        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_stats["loss"],
                "defect_dice": val_stats["defect_dice"],
                "defect_iou": val_stats["defect_iou"],
                "defect_image_recall": val_stats["defect_image_recall"],
                "normal_fpr": val_stats["normal_fpr"],
                "normal_count": val_stats["normal_count"],
                "normal_fp_count": val_stats["normal_fp_count"],
                "normal_fp_pixel_sum": val_stats["normal_fp_pixel_sum"],
                "normal_fp_pixel_mean": val_stats["normal_fp_pixel_mean"],
                "normal_fp_pixel_median": val_stats["normal_fp_pixel_median"],
                "normal_fp_pixel_p95": val_stats["normal_fp_pixel_p95"],
                "normal_largest_fp_area_mean": val_stats["normal_largest_fp_area_mean"],
                "normal_largest_fp_area_median": val_stats["normal_largest_fp_area_median"],
                "normal_largest_fp_area_p95": val_stats["normal_largest_fp_area_p95"],
                "normal_largest_fp_area_max": val_stats["normal_largest_fp_area_max"],
                "pixel_precision_defect_macro": val_stats["pixel_precision_defect_macro"],
                "pixel_recall_defect_macro": val_stats["pixel_recall_defect_macro"],
                "pixel_f1_defect_macro": val_stats["pixel_f1_defect_macro"],
                "pixel_precision_labeled_micro": val_stats["pixel_precision_labeled_micro"],
                "pixel_recall_labeled_micro": val_stats["pixel_recall_labeled_micro"],
                "pixel_f1_labeled_micro": val_stats["pixel_f1_labeled_micro"],
                "pixel_auprc_all_labeled": val_stats["pixel_auprc_all_labeled"],
                "component_recall_3px": val_stats["component_recall_3px"],
                "component_precision_3px": val_stats["component_precision_3px"],
                "component_f1_3px": val_stats["component_f1_3px"],
                "boundary_f1_3px": val_stats["boundary_f1_3px"],
                "threshold": val_stats["threshold"],
                "min_area": val_stats["min_area"],
                "stage2_score": val_stats["stage2_score"],
                "normal_budget_count": epoch_sampling_summary["normal_budget_count"],
                "requested_hard_normal_count": epoch_sampling_summary["requested_hard_normal_count"],
                "target_random_normal_count": epoch_sampling_summary["target_random_normal_count"],
                "target_hard_normal_count": epoch_sampling_summary["target_hard_normal_count"],
                "random_normal_count": epoch_sampling_summary["random_normal_count"],
                "hard_normal_count": epoch_sampling_summary["hard_normal_count"],
                "hard_pool_size": epoch_sampling_summary["hard_pool_size"],
                "hard_normal_max_repeats_per_epoch": epoch_sampling_summary["hard_normal_max_repeats_per_epoch"],
                "train_device_counts_json": json.dumps(epoch_sampling_summary["train_device_counts"], ensure_ascii=False, sort_keys=True),
                "lr_encoder": train_stats["lr_encoder"],
                "lr_decoder": train_stats["lr_decoder"],
            }
        )
        save_history_csv(history_path, history_rows)

        checkpoint = {
            "epoch": epoch,
            "config": cfg,
            "model_state_dict": model_state_dict(model),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "early_stopper_state_dict": early_stopper.state_dict(),
            "best_stage2_result": best_stage2_result,
            "hard_normal_summary": hard_normal_summary,
            "current_val_stats": summarize_stage2_result(val_stats),
        }
        if scaler is not None:
            checkpoint["scaler_state_dict"] = scaler.state_dict()
        torch.save(checkpoint, last_ckpt_path)
        if current_is_best:
            torch.save(checkpoint, best_ckpt_path)

        if should_refresh_hard_normal(epoch, cfg):
            hard_normal_rows, hard_normal_summary = build_hard_normal_pool(
                model=model,
                normal_rows=normal_train_rows,
                cfg=cfg,
                device=device,
                source_epoch=epoch,
                threshold=float(val_stats["threshold"]),
                min_area=int(val_stats["min_area"]),
                defect_count=len(defect_train_rows),
                random_normal_count=epoch_sampling_summary["normal_budget_count"],
            )
            save_stage2_hard_normal_outputs(save_dir, epoch, hard_normal_rows, hard_normal_summary)

        print(
            f"epoch {epoch}/{epochs} | loss={train_stats['loss']:.6f} | "
            f"dice={val_stats['defect_dice']:.6f} | iou={val_stats['defect_iou']:.6f} | "
            f"normal_fpr={val_stats['normal_fpr']:.6f} | "
            f"thr={val_stats['threshold']:.2f} | min_area={int(val_stats['min_area'])} | "
            f"score={val_stats['stage2_score']:.6f}"
        )

        if should_stop:
            print("early stopping triggered.")
            break

    print("DINOv3 crack training finished.")


if __name__ == "__main__":
    main()
