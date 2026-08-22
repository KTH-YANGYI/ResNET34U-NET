import argparse
from pathlib import Path

import yaml


def parse_args():
    parser = argparse.ArgumentParser(description="Patch generated experiment config batch sizes.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", choices=["stage1", "stage2"], required=True)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--batch-640", type=int)
    parser.add_argument("--batch-3840", type=int)
    return parser.parse_args()


def main():
    args = parse_args()
    path = Path(args.config)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))

    if args.stage == "stage1":
        if args.batch_size is None:
            raise ValueError("--batch-size is required for stage1")
        data.setdefault("stage1", {})["batch_size"] = int(args.batch_size)
    else:
        if args.batch_640 is None or args.batch_3840 is None:
            raise ValueError("--batch-640 and --batch-3840 are required for stage2")
        stage2 = data.setdefault("stage2", {})
        mapping = dict(stage2.get("batch_size_by_image_size") or {})
        mapping["640x640"] = int(args.batch_640)
        mapping["3840x2160"] = int(args.batch_3840)
        stage2["batch_size_by_image_size"] = mapping

    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")


if __name__ == "__main__":
    main()
