"""Train the player detector, the court keypoint model, or the ball detector on Western frames.

players  starts from the current NBA detector (player_detector5), so it keeps
         what it already knows and learns college gyms, smaller players, and
         to ignore benches and cheerleaders.
court    starts from Ultralytics' pretrained yolo26n-pose weights (downloaded
         automatically the first time) and learns the 28 NCAA landmarks.
ball     starts from the Western player detector, which already knows these gyms,
         and learns to find the ball instead.

Run scripts/build_datasets.py first. Results land in runs/detect/wwu/ or
runs/pose/wwu/, and the script prints the folder at the end.

Usage:
    python scripts/train.py players
    python scripts/train.py ball
    python scripts/train.py court --epochs 300
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ultralytics import YOLO

TASKS = {
    "players": {
        "weights": "runs/detect/models/player_detector5/weights/best.pt",
        "data": "data/labeling/datasets/players/data.yaml",
        "imgsz": 1280, "batch": 4, "epochs": 80, "patience": 25, "extra": {},
    },
    "court": {
        "weights": "models/yolo26n-pose.pt",
        "data": "data/labeling/datasets/court/data.yaml",
        # mosaic chops the frame into pieces, which breaks the whole court geometry.
        # Early stopping is off: the court box is just the whole frame, so its score
        # is noisy and stopped the first run at epoch 32, right as the landmarks
        # started to learn.
        "imgsz": 960, "batch": 8, "epochs": 250, "patience": 0, "extra": {"mosaic": 0.0},
    },
    "ball": {
        "weights": "runs/detect/wwu/players_v2/weights/last.pt",
        "data": "data/labeling/datasets/ball/data.yaml",
        "imgsz": 1280, "batch": 4, "epochs": 80, "patience": 25, "extra": {},
    },
}


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("task", choices=sorted(TASKS))
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch", type=int, default=None, help="Lower this if you run out of GPU memory")
    p.add_argument("--weights", default=None, help="Start from different weights")
    p.add_argument("--name", default=None, help="Run name (default: the task name)")
    p.add_argument("--patience", type=int, default=None, help="Early stopping epochs (0 turns it off)")
    p.add_argument("--workers", type=int, default=2, help="Processes loading images. Each takes about half a GB, twice over")
    args = p.parse_args(argv)

    cfg = TASKS[args.task]
    if not Path(cfg["data"]).exists():
        print(f"not found: {cfg['data']}; run scripts/build_datasets.py first", file=sys.stderr)
        return 2
    root = Path(cfg["data"]).parent
    n_train = len(list((root / "train" / "images").glob("*.jpg")))
    n_val = len(list((root / "val" / "images").glob("*.jpg")))
    if n_train == 0 or n_val == 0:
        tool = f"label_{args.task}.py"
        print(f"the {args.task} dataset has {n_train} train and {n_val} val frames. "
              f"Label frames with scripts/{tool} first, then rerun scripts/build_datasets.py.",
              file=sys.stderr)
        return 2
    model = YOLO(args.weights or cfg["weights"])
    model.train(
        data=cfg["data"],
        epochs=args.epochs or cfg["epochs"],
        imgsz=cfg["imgsz"],
        batch=args.batch or cfg["batch"],
        device=0,
        workers=args.workers,
        project="wwu",
        name=args.name or args.task,
        patience=cfg["patience"] if args.patience is None else args.patience,
        **cfg["extra"],
    )
    print(f"[done] weights in {model.trainer.save_dir / 'weights'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
