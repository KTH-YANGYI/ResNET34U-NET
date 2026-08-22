#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_ROOT = "outputs/experiments/811_fixed_split/phase2_architecture_full_single_seed"
DEFAULT_M4_DICE = 0.6429801604345335
DEFAULT_M4_IOU = 0.5249188380727614
FIRST_WAVE = [
    "811_m12_skipgate_context_d4d3d2_s20260515",
    "811_m13_skipgate_context_aux_d4d3d2_s20260515",
    "811_m14_skipgate_aux_d4d3d2_s20260515",
    "811_m15_skipgate_aux_boundary_d4d3d2_s20260515",
]
SECOND_WAVE = [
    "811_m16_resnet50_skipgate_d4d3d2_s20260515",
    "811_m17_resnext50_skipgate_d4d3d2_s20260515",
]
THIRD_WAVE = [
    "811_m18_resnet50_postsearch_d4d3d2_s20260515",
    "811_m19_resnet50_fpcal_d4d3d2_s20260515",
    "811_m20_resnet50_context_d4d3d2_s20260515",
    "811_m21_resnet50_aux_d4d3d2_s20260515",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Decide whether the M12-M17 innovation queue has met the target or should continue."
    )
    parser.add_argument("--run-root", default=DEFAULT_RUN_ROOT, help="Experiment root containing overfit_summary.csv.")
    parser.add_argument("--m4-dice", type=float, default=DEFAULT_M4_DICE, help="M4 validation Dice baseline.")
    parser.add_argument("--m4-iou", type=float, default=DEFAULT_M4_IOU, help="M4 validation IoU baseline.")
    parser.add_argument("--target-margin", type=float, default=0.15, help="Required absolute improvement over M4.")
    parser.add_argument("--write", action="store_true", help="Write innovation_target_decision.json/md in the run root.")
    return parser.parse_args()


def resolve_path(path_text):
    path = Path(path_text)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def read_rows(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run scripts/analyze_stage2_overfit.py before checking the innovation queue."
        )
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def as_float(row, key):
    try:
        value = row.get(key, "")
        if value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def by_run(rows):
    return {row.get("run", ""): row for row in rows}


def run_is_complete(row):
    return bool(row) and row.get("status") == "complete"


def run_hits_target(row, target_dice, target_iou):
    if not run_is_complete(row):
        return False
    if row.get("overfit_risk") == "risk":
        return False
    dice = as_float(row, "selected_val_dice")
    iou = as_float(row, "selected_val_iou")
    return dice is not None and iou is not None and dice >= target_dice and iou >= target_iou


def best_candidate(rows, target_dice, target_iou):
    candidates = []
    for row in rows:
        dice = as_float(row, "selected_val_dice")
        iou = as_float(row, "selected_val_iou")
        if dice is None or iou is None:
            continue
        risk_penalty = 1 if row.get("overfit_risk") == "risk" else 0
        target_gap = max(0.0, target_dice - dice) + max(0.0, target_iou - iou)
        candidates.append((risk_penalty, target_gap, -dice, -iou, row))
    if not candidates:
        return None
    return sorted(candidates)[0][-1]


def build_decision(rows, args):
    rows_by_run = by_run(rows)
    target_dice = args.m4_dice + args.target_margin
    target_iou = args.m4_iou + args.target_margin
    first_rows = [rows_by_run.get(run, {}) for run in FIRST_WAVE]
    second_rows = [rows_by_run.get(run, {}) for run in SECOND_WAVE]
    third_rows = [rows_by_run.get(run, {}) for run in THIRD_WAVE]
    first_complete = all(run_is_complete(row) for row in first_rows)
    second_complete = all(run_is_complete(row) for row in second_rows)
    third_started = any(bool(row) for row in third_rows)
    third_complete = bool(third_started) and all(run_is_complete(row) for row in third_rows)
    first_hits = [row for row in first_rows if run_hits_target(row, target_dice, target_iou)]
    second_hits = [row for row in second_rows if run_hits_target(row, target_dice, target_iou)]
    third_hits = [row for row in third_rows if run_hits_target(row, target_dice, target_iou)]
    all_hits = first_hits + second_hits + third_hits
    best = best_candidate([row for row in first_rows + second_rows + third_rows if row], target_dice, target_iou)

    if all_hits:
        next_action = "target_reached_verify_masks_and_stop_new_training"
    elif first_complete:
        next_action = "start_backbone_supplement_if_no_active_processes"
    else:
        next_action = "wait_for_first_wave"

    if first_complete and second_rows and not all_hits and second_complete:
        next_action = "design_next_round_or_request_more_gpu_time"

    if third_started and not all_hits and not third_complete:
        next_action = "wait_for_next_round"
    elif third_complete and not all_hits:
        next_action = "design_next_round_or_request_more_gpu_time"

    return {
        "target_dice": target_dice,
        "target_iou": target_iou,
        "first_wave_runs": FIRST_WAVE,
        "second_wave_runs": SECOND_WAVE,
        "third_wave_runs": THIRD_WAVE,
        "first_wave_complete": first_complete,
        "second_wave_complete": second_complete,
        "third_wave_started": third_started,
        "third_wave_complete": third_complete,
        "target_reached": bool(all_hits),
        "target_runs": [row.get("run", "") for row in all_hits],
        "best_visible_candidate": best or {},
        "next_action": next_action,
        "missing_first_wave": [run for run, row in zip(FIRST_WAVE, first_rows) if not run_is_complete(row)],
        "missing_second_wave": [run for run, row in zip(SECOND_WAVE, second_rows) if not run_is_complete(row)],
        "missing_third_wave": [run for run, row in zip(THIRD_WAVE, third_rows) if third_started and not run_is_complete(row)],
    }


def markdown(decision):
    best = decision.get("best_visible_candidate") or {}
    lines = [
        "# Innovation Queue Decision",
        "",
        f"- Target Dice: `{decision['target_dice']:.6f}`",
        f"- Target IoU: `{decision['target_iou']:.6f}`",
        f"- First wave complete: `{decision['first_wave_complete']}`",
        f"- Second wave complete: `{decision['second_wave_complete']}`",
        f"- Third wave started: `{decision['third_wave_started']}`",
        f"- Third wave complete: `{decision['third_wave_complete']}`",
        f"- Target reached: `{decision['target_reached']}`",
        f"- Next action: `{decision['next_action']}`",
        "",
    ]
    if decision["target_runs"]:
        lines.append("- Target runs: `" + "`, `".join(decision["target_runs"]) + "`")
    if decision["missing_first_wave"]:
        lines.append("- Missing first-wave runs: `" + "`, `".join(decision["missing_first_wave"]) + "`")
    if decision["missing_second_wave"]:
        lines.append("- Missing second-wave runs: `" + "`, `".join(decision["missing_second_wave"]) + "`")
    if decision["missing_third_wave"]:
        lines.append("- Missing third-wave runs: `" + "`, `".join(decision["missing_third_wave"]) + "`")
    if best:
        lines.extend(
            [
                "",
                "## Best Visible Candidate",
                "",
                f"- Run: `{best.get('run', '')}`",
                f"- Variant: `{best.get('variant', '')}`",
                f"- Val Dice: `{best.get('selected_val_dice', '')}`",
                f"- Val IoU: `{best.get('selected_val_iou', '')}`",
                f"- Overfit risk: `{best.get('overfit_risk', '')}`",
            ]
        )
    return "\n".join(lines) + "\n"


def main():
    args = parse_args()
    run_root = resolve_path(args.run_root)
    rows = read_rows(run_root / "overfit_summary.csv")
    decision = build_decision(rows, args)

    print(json.dumps(decision, indent=2, ensure_ascii=False))

    if args.write:
        json_path = run_root / "innovation_target_decision.json"
        md_path = run_root / "innovation_target_decision.md"
        json_path.write_text(json.dumps(decision, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        md_path.write_text(markdown(decision), encoding="utf-8")
        print(f"wrote {json_path}")
        print(f"wrote {md_path}")


if __name__ == "__main__":
    main()
