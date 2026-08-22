#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_M4_DICE = 0.6429801604345335
DEFAULT_M4_IOU = 0.5249188380727614


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze Stage2 overfitting and target progress.")
    parser.add_argument("--run-root", required=True, help="Experiment root containing 811_* run directories.")
    parser.add_argument("--m4-dice", type=float, default=DEFAULT_M4_DICE, help="M4 validation Dice baseline.")
    parser.add_argument("--m4-iou", type=float, default=DEFAULT_M4_IOU, help="M4 validation IoU baseline.")
    parser.add_argument("--target-margin", type=float, default=0.15, help="Required absolute improvement over M4.")
    parser.add_argument("--drop-tolerance", type=float, default=0.03, help="Val Dice/IoU drop from best to final that indicates overfit risk.")
    parser.add_argument("--late-window", type=int, default=5, help="Number of final epochs used for late validation average.")
    return parser.parse_args()


def resolve_path(path_text):
    path = Path(path_text)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def load_json(path):
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_history(path):
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def to_float(row, key):
    try:
        value = row.get(key, "")
        if value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def to_int(row, key):
    value = to_float(row, key)
    return int(value) if value is not None else None


def fmt(value, digits=6):
    if value is None or value == "":
        return ""
    if isinstance(value, str):
        return value
    return f"{float(value):.{digits}f}"


def best_row(rows, key):
    usable = [row for row in rows if to_float(row, key) is not None]
    if not usable:
        return None
    return max(usable, key=lambda row: to_float(row, key))


def mean(values):
    values = [value for value in values if value is not None]
    if not values:
        return None
    return sum(values) / len(values)


def infer_overfit_risk(history, final_val, drop_tolerance, late_window):
    if not history:
        return "unknown", "missing history.csv"

    first = history[0]
    final = history[-1]
    best_dice_row = best_row(history, "defect_dice")
    best_iou_row = best_row(history, "defect_iou")
    best_score_row = best_row(history, "stage2_score")

    final_dice = to_float(final, "defect_dice")
    final_iou = to_float(final, "defect_iou")
    best_dice = to_float(best_dice_row, "defect_dice") if best_dice_row else None
    best_iou = to_float(best_iou_row, "defect_iou") if best_iou_row else None
    best_dice_epoch = to_int(best_dice_row, "epoch") if best_dice_row else None
    best_iou_epoch = to_int(best_iou_row, "epoch") if best_iou_row else None
    final_epoch = to_int(final, "epoch") or len(history)

    train_first = to_float(first, "train_loss")
    train_final = to_float(final, "train_loss")
    loss_drop = None
    if train_first is not None and train_final is not None:
        loss_drop = train_first - train_final

    late = history[-max(1, int(late_window)) :]
    late_dice = mean([to_float(row, "defect_dice") for row in late])
    late_iou = mean([to_float(row, "defect_iou") for row in late])

    dice_drop = (best_dice - final_dice) if best_dice is not None and final_dice is not None else None
    iou_drop = (best_iou - final_iou) if best_iou is not None and final_iou is not None else None
    dice_late_drop = (best_dice - late_dice) if best_dice is not None and late_dice is not None else None
    iou_late_drop = (best_iou - late_iou) if best_iou is not None and late_iou is not None else None

    early_best = False
    if final_epoch and best_dice_epoch:
        early_best = best_dice_epoch <= max(1, int(final_epoch * 0.6))

    reasons = []
    if dice_drop is not None and dice_drop >= drop_tolerance:
        reasons.append(f"final Dice below best by {dice_drop:.3f}")
    if iou_drop is not None and iou_drop >= drop_tolerance:
        reasons.append(f"final IoU below best by {iou_drop:.3f}")
    if dice_late_drop is not None and dice_late_drop >= drop_tolerance:
        reasons.append(f"late Dice avg below best by {dice_late_drop:.3f}")
    if iou_late_drop is not None and iou_late_drop >= drop_tolerance:
        reasons.append(f"late IoU avg below best by {iou_late_drop:.3f}")
    if early_best and loss_drop is not None and loss_drop > 0:
        reasons.append("best Dice occurs early while train loss keeps decreasing")

    if reasons:
        return "risk", "; ".join(reasons)

    if best_score_row is None or final_val.get("defect_dice", "") == "":
        return "unknown", "missing validation selection metrics"
    return "no_clear_risk", "no large late validation drop detected"


def summarize_run(run_dir, args):
    stage2 = run_dir / "stage2"
    history = read_history(stage2 / "history.csv")
    val = load_json(stage2 / "val_metrics.json")
    holdout = load_json(stage2 / "holdout" / "holdout_metrics.json")
    cfg = load_json(stage2 / "resolved_config.json")

    best_dice_row = best_row(history, "defect_dice")
    best_iou_row = best_row(history, "defect_iou")
    best_score_row = best_row(history, "stage2_score")
    final_row = history[-1] if history else {}

    target_dice = args.m4_dice + args.target_margin
    target_iou = args.m4_iou + args.target_margin
    val_dice = val.get("defect_dice", "")
    val_iou = val.get("defect_iou", "")

    meets_target = False
    try:
        meets_target = float(val_dice) >= target_dice and float(val_iou) >= target_iou
    except (TypeError, ValueError):
        meets_target = False

    risk, reason = infer_overfit_risk(history, val, args.drop_tolerance, args.late_window)

    return {
        "run": run_dir.name,
        "variant": cfg.get("model_variant", ""),
        "status": "complete" if val and holdout else "incomplete",
        "epochs": to_int(final_row, "epoch") or "",
        "best_score_epoch": to_int(best_score_row, "epoch") if best_score_row else "",
        "best_dice_epoch": to_int(best_dice_row, "epoch") if best_dice_row else "",
        "best_iou_epoch": to_int(best_iou_row, "epoch") if best_iou_row else "",
        "train_loss_first": to_float(history[0], "train_loss") if history else "",
        "train_loss_final": to_float(final_row, "train_loss") if history else "",
        "history_best_dice": to_float(best_dice_row, "defect_dice") if best_dice_row else "",
        "history_final_dice": to_float(final_row, "defect_dice") if history else "",
        "history_best_iou": to_float(best_iou_row, "defect_iou") if best_iou_row else "",
        "history_final_iou": to_float(final_row, "defect_iou") if history else "",
        "selected_val_dice": val_dice,
        "selected_val_iou": val_iou,
        "selected_val_fpr": val.get("normal_fpr", ""),
        "holdout_dice": holdout.get("defect_dice", ""),
        "holdout_iou": holdout.get("defect_iou", ""),
        "meets_plus15_target": "yes" if meets_target else "no",
        "overfit_risk": risk,
        "overfit_reason": reason,
    }


def write_csv(path, rows):
    fieldnames = [
        "run",
        "variant",
        "status",
        "epochs",
        "best_score_epoch",
        "best_dice_epoch",
        "best_iou_epoch",
        "train_loss_first",
        "train_loss_final",
        "history_best_dice",
        "history_final_dice",
        "history_best_iou",
        "history_final_iou",
        "selected_val_dice",
        "selected_val_iou",
        "selected_val_fpr",
        "holdout_dice",
        "holdout_iou",
        "meets_plus15_target",
        "overfit_risk",
        "overfit_reason",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def markdown_table(rows):
    lines = [
        "| run | variant | val Dice | val IoU | target +15 | overfit risk | reason |",
        "| --- | --- | ---: | ---: | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            "| {run} | {variant} | {dice} | {iou} | {target} | {risk} | {reason} |".format(
                run=row["run"],
                variant=row["variant"],
                dice=fmt(row["selected_val_dice"]),
                iou=fmt(row["selected_val_iou"]),
                target=row["meets_plus15_target"],
                risk=row["overfit_risk"],
                reason=row["overfit_reason"],
            )
        )
    return "\n".join(lines)


def write_markdown(path, rows, args):
    target_dice = args.m4_dice + args.target_margin
    target_iou = args.m4_iou + args.target_margin
    lines = [
        "# Stage2 Overfitting And Target Analysis",
        "",
        f"- M4 baseline validation Dice: `{args.m4_dice:.6f}`",
        f"- M4 baseline validation IoU: `{args.m4_iou:.6f}`",
        f"- Required +{args.target_margin:.2f} target Dice: `{target_dice:.6f}`",
        f"- Required +{args.target_margin:.2f} target IoU: `{target_iou:.6f}`",
        f"- Overfit drop tolerance: `{args.drop_tolerance:.3f}`",
        "",
        markdown_table(rows),
        "",
        "## Notes",
        "",
        "- `risk` means validation Dice/IoU drops meaningfully after the best epoch, or the best epoch appears early while train loss continues decreasing.",
        "- This is a screening signal, not a substitute for inspecting curves and masks.",
        "- A run satisfies the current goal only if it reaches both target Dice and target IoU without clear overfitting.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def sort_key(row):
    try:
        target = 0 if row["meets_plus15_target"] == "yes" else 1
        risk = 1 if row["overfit_risk"] == "risk" else 0
        dice = -float(row["selected_val_dice"])
        iou = -float(row["selected_val_iou"])
        return (target, risk, dice, iou, row["run"])
    except (TypeError, ValueError):
        return (2, 2, 0, 0, row["run"])


def main():
    args = parse_args()
    run_root = resolve_path(args.run_root)
    if not run_root.exists():
        raise FileNotFoundError(f"Run root does not exist: {run_root}")

    rows = []
    for run_dir in sorted(run_root.iterdir()):
        if run_dir.is_dir() and run_dir.name.startswith("811_"):
            rows.append(summarize_run(run_dir, args))
    rows = sorted(rows, key=sort_key)

    csv_path = run_root / "overfit_summary.csv"
    md_path = run_root / "overfit_summary.md"
    write_csv(csv_path, rows)
    write_markdown(md_path, rows, args)
    print(f"wrote {csv_path}")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()
