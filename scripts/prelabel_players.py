"""Run the current player detector on sampled frames to make starting boxes.

Writes one YOLO label file per image (class cx cy w h, normalized) so the
labeling tool opens with boxes already drawn and you only fix mistakes.
Frames you've already reviewed are never overwritten.

Classes match the existing detector: 0 = player, 1 = referee.

Usage:
    python scripts/prelabel_players.py
    python scripts/prelabel_players.py --weights runs/detect/wwu/players/weights/best.pt --redo
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ultralytics import YOLO

DEFAULT_WEIGHTS = Path("runs/detect/models/player_detector5/weights/best.pt")


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", type=Path, default=Path("data/labeling"))
    p.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    p.add_argument("--conf", type=float, default=0.3)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--redo", action="store_true",
                   help="Replace boxes on frames that haven't been reviewed yet")
    return p.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    images = sorted((args.root / "images").glob("*.jpg"))
    if not images:
        print(f"no images in {args.root / 'images'}; run sample_frames.py first", file=sys.stderr)
        return 2
    if not args.weights.exists():
        print(f"not found: {args.weights}", file=sys.stderr)
        return 2

    label_dir = args.root / "players" / "labels"
    label_dir.mkdir(parents=True, exist_ok=True)
    reviewed_path = args.root / "players" / "reviewed.txt"
    reviewed = set(reviewed_path.read_text().split()) if reviewed_path.exists() else set()

    todo = [p for p in images if p.stem not in reviewed
            and (args.redo or not (label_dir / f"{p.stem}.txt").exists())]
    print(f"[prelabel] {len(todo)} of {len(images)} frames to label "
          f"({len(reviewed)} reviewed, left alone)")
    if not todo:
        return 0

    model = YOLO(str(args.weights))
    n_boxes = 0
    for i in range(0, len(todo), 16):
        batch = todo[i:i + 16]
        results = model.predict([str(p) for p in batch], conf=args.conf,
                                imgsz=args.imgsz, verbose=False)
        for path, r in zip(batch, results):
            lines = [f"{int(c)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"
                     for c, (x, y, w, h) in zip(r.boxes.cls.tolist(), r.boxes.xywhn.tolist())]
            (label_dir / f"{path.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            n_boxes += len(lines)
        print(f"  {min(i + 16, len(todo))}/{len(todo)}")
    print(f"[done] {n_boxes} boxes written to {label_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
