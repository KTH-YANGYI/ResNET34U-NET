import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from scripts.train_dinov3_crack import (  # noqa: E402
    build_epoch_train_rows,
    build_min_area_grid,
    build_optimizer,
    build_threshold_grid,
    count_rows_by_device,
    expand_env_values,
    group_lr,
    load_stage2_rows,
    resolve_path,
    save_history_csv,
    summarize_stage2_result,
)
from src.datasets import read_mask_binary  # noqa: E402
from src.dinov3_crack import DINOv3CrackLoss, build_dinov3_crack_model  # noqa: E402
from src.dinov3_crack.tiles import (  # noqa: E402
    DINOv3TileDataset,
    build_tile_specs_for_rows,
    make_blend_weight,
    summarize_tile_specs,
)
from src.metrics import (  # noqa: E402
    compare_stage2_results,
    compute_stage2_score,
    evaluate_prob_maps,
    logits_to_probs,
    search_postprocess_params,
)
from src.parallel import (  # noqa: E402
    barrier,
    broadcast_object,
    cleanup_distributed,
    distributed_device,
    init_distributed,
    is_main_process,
    local_batch_size,
    maybe_wrap_ddp,
    model_state_dict,
    sync_train_stats,
    unwrap_model,
)
from src.trainer import EarlyStopper, amp_autocast, build_amp_grad_scaler, build_progress  # noqa: E402
from src.utils import (  # noqa: E402
    configure_torch_backend,
    ensure_dir,
    load_stage_config,
    save_json,
    seed_worker,
    set_seed,
    write_csv_rows,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train DINOv3 crack segmentation with high-resolution tiles")
    parser.add_argument("--config", type=str, required=True, help="Path to DINOv3 tile experiment config")
    return parser.parse_args()


def apply_runtime_env_overrides(cfg):
    cfg = dict(cfg)
    int_overrides = {
        "DINO_TILE_BATCH_SIZE": "tile_batch_size",
        "DINO_TILE_EVAL_BATCH_SIZE": "tile_eval_batch_size",
        "DINO_EPOCHS": "epochs",
        "DINO_NUM_WORKERS": "num_workers",
        "DINO_EARLY_STOP_PATIENCE": "early_stop_patience",
        "DINO_VAL_EVERY": "val_every",
    }
    float_overrides = {
        "DINO_DECODER_LR": "decoder_lr",
        "DINO_ENCODER_LR": "encoder_lr",
    }
    for env_name, key in int_overrides.items():
        value = os.environ.get(env_name)
        if value not in (None, ""):
            cfg[key] = int(value)
    for env_name, key in float_overrides.items():
        value = os.environ.get(env_name)
        if value not in (None, ""):
            cfg[key] = float(value)

    save_dir = os.environ.get("DINO_SAVE_DIR")
    if save_dir:
        cfg["save_dir"] = save_dir
    return cfg


def _as_numpy_scalar(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _batch_value(batch, key, index):
    value = batch[key]
    if torch.is_tensor(value):
        return int(value[index].detach().cpu().item())
    return value[index]


def _sample_key_from_batch(batch, index):
    sample_id = str(_batch_value(batch, "sample_id", index))
    if sample_id:
        return sample_id
    return str(_batch_value(batch, "image_name", index))


def _gt_mask_for_row(row):
    mask_path = str(row.get("mask_path", "")).strip()
    orig_h = int(row["orig_h"])
    orig_w = int(row["orig_w"])
    if not mask_path:
        return np.zeros((orig_h, orig_w), dtype=np.uint8)
    return read_mask_binary(mask_path).astype(np.uint8)


def _build_gt_by_sample(tile_specs):
    gt_by_sample = {}
    meta_by_sample = {}
    for spec in tile_specs:
        key = str(spec.get("source_sample_id", spec.get("sample_id", ""))).strip() or str(spec.get("image_name", ""))
        if key in gt_by_sample:
            continue
        gt_by_sample[key] = _gt_mask_for_row(spec)
        meta_by_sample[key] = {
            "sample_type": str(spec.get("sample_type", "")),
            "image_name": str(spec.get("image_name", "")),
            "device": str(spec.get("device", "")),
            "orig_h": int(spec["orig_h"]),
            "orig_w": int(spec["orig_w"]),
        }
    return gt_by_sample, meta_by_sample


def build_tile_loader(tile_specs, cfg, device, train, seed, dist_context=None):
    dataset = DINOv3TileDataset(tile_specs, cfg=cfg, train=train)
    batch_size_key = "tile_batch_size" if train else "tile_eval_batch_size"
    default_batch_size = int(cfg.get("batch_size", 4))
    batch_size = local_batch_size(int(cfg.get(batch_size_key, default_batch_size)), dist_context)
    num_workers = int(cfg.get("num_workers", 8))
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    worker_init_fn = seed_worker if num_workers > 0 else None
    persistent_workers = num_workers > 0

    sampler = None
    shuffle = bool(train)
    if dist_context is not None and dist_context.get("distributed", False):
        sampler = DistributedSampler(
            dataset,
            num_replicas=int(dist_context["world_size"]),
            rank=int(dist_context["rank"]),
            shuffle=bool(train),
            seed=int(seed),
            drop_last=False,
        )
        shuffle = False

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=worker_init_fn,
        generator=generator,
        persistent_workers=persistent_workers,
    )


def train_tile_epoch(model, loader, criterion, optimizer, scaler, device, cfg, progress_desc=None):
    model.train()
    base_model = unwrap_model(model)
    if hasattr(base_model, "apply_encoder_freeze_mode"):
        base_model.apply_encoder_freeze_mode()

    use_amp = bool(cfg.get("amp", True)) and device.type == "cuda" and scaler is not None and scaler.is_enabled()
    total_loss = 0.0
    total_samples = 0
    progress = build_progress(loader, desc=progress_desc, leave=False)

    try:
        for batch in progress:
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            valid_mask = batch["valid_mask"].to(device, non_blocking=True)
            batch_size = int(images.shape[0])

            optimizer.zero_grad(set_to_none=True)
            with amp_autocast(device, enabled=use_amp):
                output = model(images)
                loss = criterion(output, masks, valid_mask=valid_mask)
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
        raise ValueError("Tile training loader is empty")

    return {
        "loss": total_loss / total_samples,
        "sample_count": total_samples,
        "lr_encoder": group_lr(optimizer, "encoder"),
        "lr_decoder": group_lr(optimizer, "decoder"),
    }


@torch.no_grad()
def predict_tiles_stitched(model, loader, tile_specs, cfg, device, progress_desc=None):
    model.eval()
    gt_by_sample, meta_by_sample = _build_gt_by_sample(tile_specs)
    sums = {}
    weights = {}
    blend_mode = str(cfg.get("tile_blend_mode", "cosine")).strip().lower()
    min_weight = float(cfg.get("tile_blend_min_weight", 0.05))
    use_amp = bool(cfg.get("amp", True)) and device.type == "cuda"

    for key, meta in meta_by_sample.items():
        shape = (int(meta["orig_h"]), int(meta["orig_w"]))
        sums[key] = np.zeros(shape, dtype=np.float32)
        weights[key] = np.zeros(shape, dtype=np.float32)

    progress = build_progress(loader, desc=progress_desc, leave=False)
    try:
        for batch in progress:
            images = batch["image"].to(device, non_blocking=True)
            with amp_autocast(device, enabled=use_amp):
                output = model(images)
            logits = output["logits"] if isinstance(output, dict) else output
            probs = logits_to_probs(logits)

            for index in range(int(images.shape[0])):
                key = _sample_key_from_batch(batch, index)
                x = _batch_value(batch, "tile_x", index)
                y = _batch_value(batch, "tile_y", index)
                valid_h = _batch_value(batch, "valid_h", index)
                valid_w = _batch_value(batch, "valid_w", index)
                tile_prob = np.asarray(probs[index]).squeeze()[:valid_h, :valid_w].astype(np.float32)
                blend = make_blend_weight(valid_h, valid_w, mode=blend_mode, min_weight=min_weight)
                sums[key][y:y + valid_h, x:x + valid_w] += tile_prob * blend
                weights[key][y:y + valid_h, x:x + valid_w] += blend
    finally:
        progress.close()

    prob_maps = []
    gt_masks = []
    sample_types = []
    image_names = []
    for key in meta_by_sample:
        denom = np.maximum(weights[key], 1e-6)
        prob_maps.append((sums[key] / denom).astype(np.float32))
        gt_masks.append(gt_by_sample[key].astype(np.uint8))
        sample_types.append(meta_by_sample[key]["sample_type"])
        image_names.append(meta_by_sample[key]["image_name"])
    return prob_maps, gt_masks, sample_types, image_names


def validate_tiles(model, loader, tile_specs, cfg, device, progress_desc=None):
    threshold_values = build_threshold_grid(cfg) if bool(cfg.get("train_eval_postprocess_search", True)) else None
    min_area_values = build_min_area_grid(cfg) if bool(cfg.get("train_eval_postprocess_search", True)) else None
    target_normal_fpr = float(cfg.get("target_normal_fpr", 0.10))
    lambda_fpr_penalty = float(cfg.get("lambda_fpr_penalty", 2.0))

    prob_maps, gt_masks, sample_types, image_names = predict_tiles_stitched(
        model=model,
        loader=loader,
        tile_specs=tile_specs,
        cfg=cfg,
        device=device,
        progress_desc=progress_desc,
    )

    if threshold_values is None:
        threshold_values = [float(cfg.get("train_eval_threshold", cfg.get("threshold", 0.5)))]
    if min_area_values is None:
        min_area_values = [int(cfg.get("train_eval_min_area", 0))]

    if len(threshold_values) == 1 and len(min_area_values) == 1:
        result = evaluate_prob_maps(
            prob_maps=prob_maps,
            gt_masks=gt_masks,
            sample_types=sample_types,
            image_names=image_names,
            threshold=float(threshold_values[0]),
            min_area=int(min_area_values[0]),
            include_auprc=bool(cfg.get("include_auprc", False)),
        )
        result["stage2_score"] = compute_stage2_score(
            result,
            target_normal_fpr=target_normal_fpr,
            lambda_fpr_penalty=lambda_fpr_penalty,
        )
        result["search_rows"] = []
        result.pop("pred_masks", None)
        return result

    search_output = search_postprocess_params(
        prob_maps=prob_maps,
        gt_masks=gt_masks,
        sample_types=sample_types,
        image_names=image_names,
        threshold_values=threshold_values,
        min_area_values=min_area_values,
        target_normal_fpr=target_normal_fpr,
        lambda_fpr_penalty=lambda_fpr_penalty,
        include_auprc=bool(cfg.get("include_auprc", False)),
    )
    best_result = search_output["best_result"]
    best_result["search_rows"] = search_output["search_rows"]
    best_result.pop("pred_masks", None)
    return best_result


def save_tile_history_csv(path, history_rows):
    fieldnames = [
        "epoch",
        "train_loss",
        "defect_dice",
        "defect_iou",
        "defect_image_recall",
        "normal_fpr",
        "normal_count",
        "normal_fp_count",
        "pixel_precision_defect_macro",
        "pixel_recall_defect_macro",
        "pixel_f1_defect_macro",
        "pixel_precision_labeled_micro",
        "pixel_recall_labeled_micro",
        "pixel_f1_labeled_micro",
        "component_recall_3px",
        "component_precision_3px",
        "component_f1_3px",
        "boundary_f1_3px",
        "threshold",
        "min_area",
        "stage2_score",
        "train_row_count",
        "train_tile_count",
        "positive_tile_count",
        "normal_tile_count",
        "train_device_counts_json",
        "tile_summary_json",
        "lr_encoder",
        "lr_decoder",
    ]
    write_csv_rows(path, history_rows, fieldnames)


def main():
    args = parse_args()
    cfg = apply_runtime_env_overrides(expand_env_values(load_stage_config(resolve_path(args.config), "stage2")))
    dist_context = init_distributed(cfg)

    try:
        set_seed(int(cfg.get("seed", 42)) + int(dist_context.get("rank", 0)))
        configure_torch_backend(cfg)
        device = distributed_device(cfg, dist_context)

        defect_train_rows, defect_val_rows, normal_train_rows, normal_val_rows = load_stage2_rows(cfg)
        val_rows = list(defect_val_rows) + list(normal_val_rows)
        val_tile_specs, val_tile_summary = build_tile_specs_for_rows(
            val_rows,
            cfg=cfg,
            mode="val",
            seed=int(cfg.get("seed", 42)),
        )
        val_loader = None
        if is_main_process(dist_context):
            val_loader = build_tile_loader(
                val_tile_specs,
                cfg=cfg,
                device=device,
                train=False,
                seed=int(cfg.get("seed", 42)) + 2000,
                dist_context=None,
            )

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
        model, parallel_summary = maybe_wrap_ddp(model, cfg, device, dist_context)

        save_dir = resolve_path(cfg["save_dir"])
        if is_main_process(dist_context):
            ensure_dir(save_dir)
            save_json(save_dir / "resolved_config.json", cfg)
            save_json(save_dir / "val_tile_summary.json", val_tile_summary)
            save_json(save_dir / "parallel_summary.json", parallel_summary)
            print(f"device = {device}")
            print(f"save_dir = {save_dir}")
            print(f"parallel = {json.dumps(parallel_summary, sort_keys=True)}")
            print(f"defect_train_count = {len(defect_train_rows)}")
            print(f"normal_train_count = {len(normal_train_rows)}")
            print(f"val_tile_summary = {json.dumps(val_tile_summary, ensure_ascii=False, sort_keys=True)}")
        barrier(dist_context)

        best_ckpt_path = save_dir / "best_dinov3_tile_stage2.pt"
        last_ckpt_path = save_dir / "last_dinov3_tile_stage2.pt"
        history_path = save_dir / "history.csv"
        epochs = int(cfg.get("epochs", 30))
        val_every = max(1, int(cfg.get("val_every", 1)))
        target_normal_fpr = float(cfg.get("target_normal_fpr", 0.10))
        early_stopper = EarlyStopper(
            patience=int(cfg.get("early_stop_patience", 10)),
            mode="max",
            min_delta=float(cfg.get("early_stop_min_delta", 0.0)),
        )
        history_rows = []
        best_stage2_result = None
        hard_normal_rows = []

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
            train_tile_specs, train_tile_summary = build_tile_specs_for_rows(
                epoch_train_rows,
                cfg=cfg,
                mode="train",
                seed=epoch_seed,
            )
            train_loader = build_tile_loader(
                train_tile_specs,
                cfg=cfg,
                device=device,
                train=True,
                seed=epoch_seed,
                dist_context=dist_context,
            )
            if hasattr(train_loader.sampler, "set_epoch"):
                train_loader.sampler.set_epoch(epoch)

            train_stats = train_tile_epoch(
                model=model,
                loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                scaler=scaler,
                device=device,
                cfg=cfg,
                progress_desc=f"DINOv3 tile train {epoch}/{epochs}",
            )
            train_stats = sync_train_stats(train_stats, device, dist_context)

            should_validate = (epoch % val_every == 0) or (epoch == epochs)
            if not should_validate:
                if is_main_process(dist_context):
                    checkpoint = {
                        "epoch": epoch,
                        "config": cfg,
                        "model_state_dict": model_state_dict(model),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "early_stopper_state_dict": early_stopper.state_dict(),
                        "best_stage2_result": best_stage2_result,
                        "current_val_stats": None,
                        "train_tile_summary": train_tile_summary,
                        "val_tile_summary": val_tile_summary,
                        "parallel_summary": parallel_summary,
                    }
                    if scaler is not None:
                        checkpoint["scaler_state_dict"] = scaler.state_dict()
                    torch.save(checkpoint, last_ckpt_path)
                    print(
                        f"epoch {epoch}/{epochs} | loss={train_stats['loss']:.6f} | "
                        f"tiles={train_tile_summary['tile_count']} | val=skipped "
                        f"(val_every={val_every})"
                    )
                barrier(dist_context)
                continue

            val_stats = None
            if is_main_process(dist_context):
                val_stats = validate_tiles(
                    model=unwrap_model(model),
                    loader=val_loader,
                    tile_specs=val_tile_specs,
                    cfg=cfg,
                    device=device,
                    progress_desc=f"DINOv3 tile val {epoch}/{epochs}",
                )

            val_stats = broadcast_object(val_stats, dist_context)
            scheduler.step(float(val_stats["stage2_score"]))
            should_stop, _ = early_stopper.step(float(val_stats["stage2_score"]))

            if is_main_process(dist_context):
                current_is_best = compare_stage2_results(
                    val_stats,
                    best_stage2_result,
                    target_normal_fpr=target_normal_fpr,
                )
                if current_is_best:
                    best_stage2_result = {
                        **summarize_stage2_result(val_stats),
                        "train_tile_summary": train_tile_summary,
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
                        "pixel_precision_defect_macro": val_stats["pixel_precision_defect_macro"],
                        "pixel_recall_defect_macro": val_stats["pixel_recall_defect_macro"],
                        "pixel_f1_defect_macro": val_stats["pixel_f1_defect_macro"],
                        "pixel_precision_labeled_micro": val_stats["pixel_precision_labeled_micro"],
                        "pixel_recall_labeled_micro": val_stats["pixel_recall_labeled_micro"],
                        "pixel_f1_labeled_micro": val_stats["pixel_f1_labeled_micro"],
                        "component_recall_3px": val_stats["component_recall_3px"],
                        "component_precision_3px": val_stats["component_precision_3px"],
                        "component_f1_3px": val_stats["component_f1_3px"],
                        "boundary_f1_3px": val_stats["boundary_f1_3px"],
                        "threshold": val_stats["threshold"],
                        "min_area": val_stats["min_area"],
                        "stage2_score": val_stats["stage2_score"],
                        "train_row_count": len(epoch_train_rows),
                        "train_tile_count": train_tile_summary["tile_count"],
                        "positive_tile_count": train_tile_summary["positive_tile_count"],
                        "normal_tile_count": train_tile_summary["normal_tile_count"],
                        "train_device_counts_json": json.dumps(epoch_sampling_summary["train_device_counts"], ensure_ascii=False, sort_keys=True),
                        "tile_summary_json": json.dumps(train_tile_summary, ensure_ascii=False, sort_keys=True),
                        "lr_encoder": train_stats["lr_encoder"],
                        "lr_decoder": train_stats["lr_decoder"],
                    }
                )
                save_tile_history_csv(history_path, history_rows)
                save_json(save_dir / "latest_val_metrics.json", summarize_stage2_result(val_stats))
                if val_stats.get("search_rows"):
                    write_csv_rows(
                        save_dir / "val_postprocess_search.csv",
                        val_stats["search_rows"],
                        list(val_stats["search_rows"][0].keys()),
                    )

                checkpoint = {
                    "epoch": epoch,
                    "config": cfg,
                    "model_state_dict": model_state_dict(model),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "early_stopper_state_dict": early_stopper.state_dict(),
                    "best_stage2_result": best_stage2_result,
                    "current_val_stats": summarize_stage2_result(val_stats),
                    "train_tile_summary": train_tile_summary,
                    "val_tile_summary": val_tile_summary,
                    "parallel_summary": parallel_summary,
                }
                if scaler is not None:
                    checkpoint["scaler_state_dict"] = scaler.state_dict()
                torch.save(checkpoint, last_ckpt_path)
                if current_is_best:
                    torch.save(checkpoint, best_ckpt_path)

                print(
                    f"epoch {epoch}/{epochs} | loss={train_stats['loss']:.6f} | "
                    f"tiles={train_tile_summary['tile_count']} | "
                    f"dice={val_stats['defect_dice']:.6f} | iou={val_stats['defect_iou']:.6f} | "
                    f"normal_fpr={val_stats['normal_fpr']:.6f} | "
                    f"thr={val_stats['threshold']:.2f} | min_area={int(val_stats['min_area'])} | "
                    f"score={val_stats['stage2_score']:.6f}"
                )
            barrier(dist_context)
            if should_stop:
                if is_main_process(dist_context):
                    print("early stopping triggered.")
                break

        if is_main_process(dist_context):
            print("DINOv3 tile crack training finished.")
    finally:
        cleanup_distributed(dist_context)


if __name__ == "__main__":
    main()
