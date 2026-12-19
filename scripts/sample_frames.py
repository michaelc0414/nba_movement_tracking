"""Pull evenly spread frames from Synergy game downloads for labeling.

Reads the folders Synergy Video Express makes, one per game:
    <date> - <Away> at <Home> (<download id>)/Segment N.mp4

Frames are spread across every segment of every game, in proportion to
segment length, with a minimum gap so you don't label near duplicates.
Sampling is seeded per game, so adding a new game later never changes the
frames picked for the old ones, and rerunning skips frames already on disk.

Output (all under data/, which git ignores; Synergy video is licensed):
    data/labeling/images/g<id>_s<seg>_f<frame>.jpg
    data/labeling/frames.csv     one row per frame with game, segment, time

Usage:
    python scripts/sample_frames.py
    python scripts/sample_frames.py --per-game 75 --games Chico "Saint Martin"
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np

DEFAULT_SRC = Path.home() / "Documents" / "VideoExpress" / "Download"
CSV_FIELDS = ["image", "game_id", "game", "segment", "frame", "time_s",
              "fps", "width", "height"]


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--src", type=Path, default=DEFAULT_SRC,
                   help=f"Video Express download folder (default {DEFAULT_SRC})")
    p.add_argument("--out", type=Path, default=Path("data/labeling"))
    p.add_argument("--per-game", type=int, default=75, help="Frames per game")
    p.add_argument("--games", nargs="*", default=None,
                   help="Only games whose folder name contains one of these")
    p.add_argument("--min-gap", type=float, default=4.0,
                   help="Minimum seconds between frames in one segment")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def game_id(folder: Path) -> str:
    """Synergy download id from '... (3704578)', or a cleaned folder name."""
    m = re.search(r"\((\d+)\)\s*$", folder.name)
    return m.group(1) if m else re.sub(r"\W+", "", folder.name)[:24]


def segment_paths(folder: Path) -> list[tuple[int, Path]]:
    segs = []
    for p in folder.glob("Segment *.mp4"):
        m = re.search(r"Segment (\d+)", p.name)
        if m:
            segs.append((int(m.group(1)), p))
    return sorted(segs)


def video_info(path: Path) -> tuple[int, float, int, int]:
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return n, fps, w, h


def pick_times(duration: float, k: int, min_gap: float, rng: np.random.Generator) -> list[float]:
    """k random times in (1, duration - 1) seconds, at least min_gap apart when possible."""
    lo, hi = 1.0, max(duration - 1.0, 1.5)
    picked: list[float] = []
    for _ in range(k * 50):
        if len(picked) == k:
            break
        t = float(rng.uniform(lo, hi))
        if all(abs(t - q) >= min_gap for q in picked):
            picked.append(t)
    return sorted(picked)


def sample_game(folder: Path, args: argparse.Namespace, img_dir: Path) -> list[dict]:
    gid = game_id(folder)
    segs = segment_paths(folder)
    if not segs:
        print(f"[skip] no segments in {folder.name}")
        return []
    infos = {i: video_info(p) for i, p in segs}
    durations = np.array([infos[i][0] / infos[i][1] for i, _ in segs])
    # spread frames across segments in proportion to their length
    share = durations / durations.sum() * args.per_game
    counts = np.floor(share).astype(int)
    for j in np.argsort(-(share - counts))[: args.per_game - counts.sum()]:
        counts[j] += 1

    rng = np.random.default_rng([args.seed, zlib.crc32(gid.encode())])
    rows: list[dict] = []
    new = 0
    for (seg, path), k, dur in zip(segs, counts, durations):
        if k == 0:
            continue
        n, fps, w, h = infos[seg]
        cap = cv2.VideoCapture(str(path))
        for t in pick_times(dur, int(k), args.min_gap, rng):
            frame_idx = min(int(round(t * fps)), n - 1)
            name = f"g{gid}_s{seg:02d}_f{frame_idx:06d}.jpg"
            out = img_dir / name
            if not out.exists():
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ok, frame = cap.read()
                if not ok or frame.mean() < 15:   # unreadable or a black transition
                    continue
                cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                new += 1
            rows.append({"image": name, "game_id": gid, "game": folder.name,
                         "segment": seg, "frame": frame_idx, "time_s": round(t, 2),
                         "fps": round(fps, 3), "width": w, "height": h})
        cap.release()
    print(f"[game] {folder.name}: {len(rows)} frames ({new} new) from {len(segs)} segments")
    return rows


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if not args.src.exists():
        print(f"not found: {args.src}", file=sys.stderr)
        return 2
    img_dir = args.out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    folders = sorted(p for p in args.src.iterdir() if p.is_dir())
    if args.games:
        folders = [f for f in folders if any(g.lower() in f.name.lower() for g in args.games)]
    if not folders:
        print("no game folders matched", file=sys.stderr)
        return 2

    csv_path = args.out / "frames.csv"
    existing: dict[str, dict] = {}
    if csv_path.exists():
        with csv_path.open(newline="") as f:
            existing = {r["image"]: r for r in csv.DictReader(f)}

    for folder in folders:
        for row in sample_game(folder, args, img_dir):
            existing[row["image"]] = row

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for name in sorted(existing):
            writer.writerow(existing[name])
    print(f"[done] {len(existing)} frames listed in {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
