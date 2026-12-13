"""Extract N evenly-spaced frames from a video as PNGs.

Used to grab a set of frames to annotate for training the court
keypoint detector. Frames are named <clip_stem>_frame_<index>.png so
you can trace each one back to its source clip if needed.

Usage:
    python src/extract_frames.py \\
        --clip data/clips/test_clip.mp4 \\
        --n 100 \\
        --out data/frames_to_annotate
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--clip", required=True)
    p.add_argument(
        "--n", type=int, default=100,
        help="Number of frames to extract (default 100)",
    )
    p.add_argument("--out", required=True, help="Output directory")
    p.add_argument(
        "--prefix", default="",
        help="Filename prefix (defaults to the clip stem)",
    )
    return p.parse_args(argv)


def main(argv):
    args = parse_args(argv)
    clip_path = Path(args.clip)
    if not clip_path.exists():
        print(f"not found: {clip_path}", file=sys.stderr)
        return 2

    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        print(f"could not open clip: {clip_path}", file=sys.stderr)
        return 2
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if args.n >= total:
        print(f"[extract] clip has {total} frames; extracting all")
        indices = list(range(total))
    else:
        indices = np.linspace(0, total - 1, args.n).astype(int).tolist()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix or clip_path.stem
    print(f"[extract] pulling {len(indices)} frames from {clip_path.name}")

    written = 0
    for i in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ret, frame = cap.read()
        if not ret:
            continue
        out_path = out_dir / f"{prefix}_frame_{int(i):05d}.png"
        cv2.imwrite(str(out_path), frame)
        written += 1
    cap.release()
    print(f"[extract] wrote {written} frames to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
