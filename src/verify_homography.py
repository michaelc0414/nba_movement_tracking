"""Overlay projected NBA court lines on a frame using the saved homography.

If the painted-on court lines in the image match the colored overlay
lines exactly, the homography is calibrated correctly in that area.
Wherever they DON'T match, the calibration is off — and you can see
exactly which feature was clicked wrong.

Usage:
    python src/verify_homography.py --frame data/frames/frame1_test.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


# NBA half-court features in court coords (width=0..50, length=0..47).
# Each feature: list of (court_x, court_y) points connected by lines.
def features():
    arc_theta = np.linspace(0, np.pi, 60)
    arc = [(25 + 23.75 * np.cos(t), 5.25 + 23.75 * np.sin(t))
           for t in arc_theta if 3 <= 25 + 23.75 * np.cos(t) <= 47]
    return {
        # name: (points, BGR color)
        "baseline":         ([(0, 0), (50, 0)],                       (0, 255, 255)),   # yellow
        "left sideline":    ([(0, 0), (0, 47)],                       (255, 255, 0)),   # cyan
        "right sideline":   ([(50, 0), (50, 47)],                     (255, 255, 0)),
        "half-court line":  ([(0, 47), (50, 47)],                     (255, 0, 255)),   # magenta
        "lane":             ([(17, 0), (17, 19), (33, 19), (33, 0)],  (0, 255, 0)),     # green
        "FT line":          ([(0, 19), (50, 19)],                     (0, 200, 0)),
        "3-pt arc":         (arc,                                     (0, 128, 255)),   # orange
        "left corner-3":    ([(3, 0), (3, 14)],                       (0, 128, 255)),
        "right corner-3":   ([(47, 0), (47, 14)],                     (0, 128, 255)),
    }


def project_court_to_pixel(pts, H_inv):
    """court (x, y) → pixel (x, y) via inverse homography."""
    arr = np.array(pts, dtype=np.float32).reshape(-1, 1, 2)
    proj = cv2.perspectiveTransform(arr, H_inv)
    return proj.reshape(-1, 2).astype(int)


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--frame", required=True,
                   help="The calibration frame (same one you clicked in annotate_keypoints.py)")
    p.add_argument("--homography", default="models/homography_frame1.npy")
    p.add_argument("--out", default="data/homography_check.png")
    return p.parse_args(argv)


def main(argv):
    args = parse_args(argv)
    for path in (args.frame, args.homography):
        if not Path(path).exists():
            print(f"not found: {path}", file=sys.stderr)
            return 2

    img = cv2.imread(args.frame)
    H = np.load(args.homography)
    H_inv = np.linalg.inv(H)

    print(f"overlaying projected court lines on {args.frame}")
    for name, (pts, color) in features().items():
        pixel_pts = project_court_to_pixel(pts, H_inv)
        for i in range(len(pixel_pts) - 1):
            cv2.line(img, tuple(pixel_pts[i]), tuple(pixel_pts[i + 1]),
                     color, thickness=2)
        print(f"  {name:<16} ({len(pts)} pts)")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)
    print(f"\nsaved overlay to {out_path}")
    print("Open it and look at each colored line:")
    print("  YELLOW = baseline, CYAN = sidelines, MAGENTA = half-court line,")
    print("  GREEN = lane, ORANGE = 3-pt arc + corner-3 lines.")
    print("Wherever a line doesn't match the painted line on the floor,")
    print("that area was calibrated wrong.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
