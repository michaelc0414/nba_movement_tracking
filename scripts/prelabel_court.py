"""Place court landmarks with the current model, so you fix points instead of clicking them all.

Only touches frames you haven't worked on: anything you've marked done, marked
no court, or moved a point on is left alone. The frames then open in
label_court.py with the points already placed.

Points that don't agree with the rest of the frame are left out, and the ones
kept are nudged to where the camera position says they should be.

Usage:
    python scripts/prelabel_court.py
    python scripts/prelabel_court.py --weights runs/pose/wwu/<run name>/weights/best.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
import court_check  # noqa: E402
from court_camera import camera_from_labels, game_of  # noqa: E402
from ncaa_court import KEYPOINT_NAMES  # noqa: E402


def untouched(path: Path) -> bool:
    if not path.exists():
        return True
    data = json.loads(path.read_text())
    return data.get("status") is None and (bool(data.get("from_model")) or not data.get("points"))


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", type=Path, default=Path("data/labeling"))
    p.add_argument("--weights", default=court_check.DEFAULT_WEIGHTS)
    p.add_argument("--kpt-conf", type=float, default=0.5, help="Ignore landmarks below this confidence")
    p.add_argument("--max-err", type=float, default=15.0, help="Leave out points this many pixels off the fit")
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--device", default=None, help="cpu, or 0 for the GPU (default: GPU if there is one)")
    args = p.parse_args(argv)
    if not Path(args.weights).exists():
        print(f"weights not found: {args.weights}", file=sys.stderr)
        return 2
    court_check.DEVICE = args.device
    label_dir = args.root / "court" / "labels"
    label_dir.mkdir(parents=True, exist_ok=True)

    todo, per_game = defaultdict(list), defaultdict(list)
    for path in sorted((args.root / "images").glob("*.jpg")):
        per_game[game_of(path.stem)].append(path)
        if untouched(label_dir / f"{path.stem}.json"):
            todo[game_of(path.stem)].append(path)
    if not todo:
        print("every frame already has your labels, nothing to do")
        return 0

    model = YOLO(args.weights)
    for game, paths in todo.items():
        h, w = cv2.imread(str(paths[0])).shape[:2]
        cam = camera_from_labels(label_dir, game, w, h)
        source = "your labels"
        if cam is None:
            some = per_game[game][::max(len(per_game[game]) // 40, 1)]
            cam = court_check.camera_from_model(model, (cv2.imread(str(q)) for q in some),
                                                w, h, args.imgsz, args.kpt_conf)
            source = "the model's points" if cam is not None else "nowhere, fitting each frame from scratch"
            if cam is not None:   # label_court.py uses this until the game has enough finished frames
                saved = args.root / "court" / "model_cameras.json"
                cams = json.loads(saved.read_text()) if saved.exists() else {}
                cams[game] = [round(float(v), 2) for v in cam]
                saved.write_text(json.dumps(cams, indent=1))
        placed = empty = 0
        for path in paths:
            pred = court_check.predict(model, cv2.imread(str(path)), args.imgsz)
            H = inliers = None
            if pred is not None:
                H, _, inliers = court_check.fit(*pred, w, h, args.kpt_conf, args.max_err, cam)
            points = {}
            if H is not None:
                xy = cv2.perspectiveTransform(court_check.COURT_XY.reshape(-1, 1, 2), H).reshape(-1, 2)
                points = {n: [round(float(x), 1), round(float(y), 1)]
                          for n, (x, y), ok in zip(KEYPOINT_NAMES, xy, inliers) if ok and 0 <= x < w and 0 <= y < h}
            placed += len(points)
            empty += not points
            (label_dir / f"{path.stem}.json").write_text(json.dumps(
                {"image": path.name, "status": None, "points": points, "from_model": True}, indent=1))
        n = len(paths) - empty
        print(f"[{game}] {n} frames prelabeled, {placed / max(n, 1):.0f} points each, "
              f"{empty} left blank. camera position from {source}")
    print("now run: python scripts/label_court.py")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
