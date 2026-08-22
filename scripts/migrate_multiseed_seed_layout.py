#!/usr/bin/env python3
import argparse
import re
import shutil
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEED_RE = re.compile(r"_s(\d+)$")
STAGE1_RE = re.compile(r"^stage1_s(\d+)$")


def resolve_project_path(path_text):
    path = Path(path_text)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def seed_from_name(name):
    stage1_match = STAGE1_RE.search(name)
    if stage1_match:
        return stage1_match.group(1)
    run_match = SEED_RE.search(name)
    if run_match:
        return run_match.group(1)
    return None


def move_path(src, dst, apply):
    if not src.exists():
        return
    if dst.exists():
        print(f"skip exists: {dst}")
        return
    print(f"{'move' if apply else 'dry-run move'}: {src} -> {dst}")
    if apply:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))


def migrate_direct_run_dirs(run_root, apply):
    if not run_root.exists():
        print(f"missing run root: {run_root}")
        return
    for child in sorted(run_root.iterdir()):
        if not child.is_dir() or child.name.startswith("seed_"):
            continue
        seed = seed_from_name(child.name)
        if not seed:
            continue
        move_path(child, run_root / f"seed_{seed}" / child.name, apply)


def migrate_config_files(run_root, apply):
    config_dir = run_root / "configs"
    if not config_dir.exists():
        return
    for child in sorted(config_dir.iterdir()):
        if not child.is_file() or child.suffix not in {".yaml", ".yml"}:
            continue
        seed = seed_from_name(child.stem)
        if not seed:
            continue
        move_path(child, config_dir / f"seed_{seed}" / child.name, apply)


def migrate_plan_stage1_dirs(plan_root, run_root, seeds, apply):
    for seed in seeds:
        src = plan_root / f"stage1_s{seed}"
        dst = run_root / f"seed_{seed}" / f"stage1_s{seed}"
        move_path(src, dst, apply)


def main():
    parser = argparse.ArgumentParser(
        description="Move old flat multi-seed outputs into seed_<seed>/ folders."
    )
    parser.add_argument(
        "--run-root",
        default="outputs/experiments/811_fixed_split/phase2_architecture_full_multiseed",
        help="Multi-seed run root, relative to project root or absolute.",
    )
    parser.add_argument(
        "--plan-root",
        default="outputs/experiments/811_fixed_split",
        help="811 plan root, used only for stage1_s<seed> migration.",
    )
    parser.add_argument(
        "--seeds",
        default="20260610 20260611 20260612",
        help="Space-separated seeds whose plan-root stage1 dirs may be moved.",
    )
    parser.add_argument("--apply", action="store_true", help="Actually move files.")
    args = parser.parse_args()

    run_root = resolve_project_path(args.run_root)
    plan_root = resolve_project_path(args.plan_root)
    seeds = [seed for seed in args.seeds.split() if seed.strip()]

    migrate_direct_run_dirs(run_root, args.apply)
    migrate_config_files(run_root, args.apply)
    migrate_plan_stage1_dirs(plan_root, run_root, seeds, args.apply)


if __name__ == "__main__":
    main()
