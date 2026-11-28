"""Launch the 470-frame review site on the local computer."""

import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCREEN = HERE.parents[1] / "outputs/cycle_screen_20261122"
INDEPENDENT = HERE.parent / "independent_review"
sys.path.insert(0, str(HERE.parent / "meeting_pilot"))
from annotation_server import AnnotationServer


def build_index():
    with (SCREEN / "first_review.csv").open(encoding="utf-8-sig", newline="") as handle:
        first = {row["image"] for row in csv.DictReader(handle)}
    with (SCREEN / "frames.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    fields = ("sample_id", "batch", "specimen", "view", "frame_index", "time_seconds", "video",
              "image", "mask_filename", "width", "height")
    with (HERE / "frame_index.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in sorted(rows, key=lambda row: row["image"] not in first):
            sample = Path(row["image"]).stem
            writer.writerow({**row, "sample_id": sample, "mask_filename": sample + ".png",
                             "batch": "First review" if row["image"] in first else "All other frames"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int)
    parser.add_argument("--store", type=Path)
    parser.add_argument("--independent", action="store_true", help="Serve the independent frames without proposals")
    args = parser.parse_args()
    if not args.independent:
        build_index()
    review_root = INDEPENDENT if args.independent else HERE
    port = args.port if args.port is not None else (8768 if args.independent else 8767)
    store = args.store if args.store is not None else review_root / "annotation_store"
    with AnnotationServer(port, store, root=HERE, frames_root=SCREEN,
                          index_path=review_root / "frame_index.csv", manual_only=args.independent) as server:
        print(server.origin, flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
