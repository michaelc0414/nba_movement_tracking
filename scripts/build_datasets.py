"""Turn the labeled frames into YOLO training sets for players, court keypoints, and the ball.

Only frames you've finished are used: players = marked reviewed in
label_players.py, court = marked done in label_court.py with 4 or more points,
ball = answered in label_ball.py. Frames where the ball isn't visible stay in
with no box, so the model learns what isn't a ball.

Train and val are split by whole segments, so near identical frames from the
same few minutes of a game never end up on both sides. Every game puts about
--val-frac of its frames in val, so each gym gets tested. Use --val-game to hold
out an entire game instead, which tells you how well a model handles a gym
it has never seen.

Output (rebuilt from scratch every run):
    data/labeling/datasets/players/{train,val}/{images,labels} + data.yaml
    data/labeling/datasets/court/{train,val}/{images,labels} + data.yaml
    data/labeling/datasets/ball/{train,val}/{images,labels} + data.yaml

Usage:
    python scripts/build_datasets.py
    python scripts/build_datasets.py --val-game 3704579
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ncaa_court import KEYPOINT_NAMES, flip_index  # noqa: E402


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", type=Path, default=Path("data/labeling"))
    p.add_argument("--val-frac", type=float, default=0.2,
                   help="Share of each game's frames used for val")
    p.add_argument("--val-game", default=None, help="Hold out this whole game id for val")
    return p.parse_args(argv)


def load_frames(root: Path) -> dict[str, dict]:
    with (root / "frames.csv").open(newline="") as f:
        return {Path(r["image"]).stem: r for r in csv.DictReader(f)}


def pick_val_segments(frames: dict[str, dict], args: argparse.Namespace) -> set[tuple[str, str]]:
    """(game id, segment) pairs held out for val.

    Counts sampled frames, not labeled ones, so labeling more never moves a
    segment from one side to the other.
    """
    sizes: dict[str, Counter] = defaultdict(Counter)
    for row in frames.values():
        sizes[row["game_id"]][row["segment"]] += 1
    if args.val_game:
        return {(args.val_game, s) for s in sizes[args.val_game]}
    val = set()
    for game, segs in sizes.items():
        target, held = args.val_frac * sum(segs.values()), 0
        for seg in sorted(segs, key=lambda s: zlib.crc32(f"{game}_{s}".encode())):
            if held + segs[seg] <= target * 1.25:
                val.add((game, seg))
                held += segs[seg]
            if held >= target * 0.9:
                break
    return val


def split_of(row: dict, val_segments: set[tuple[str, str]]) -> str:
    return "val" if (row["game_id"], row["segment"]) in val_segments else "train"


def show_counts(task: str, counts: dict[str, Counter], data: Path) -> None:
    train, val = (sum(c[s] for c in counts.values()) for s in ("train", "val"))
    print(f"[{task}]".ljust(10) + f"train {train}  val {val}  -> {data}")
    for game in sorted(counts):
        print(f"          {game}: train {counts[game]['train']}  val {counts[game]['val']}")


def fresh_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    for split in ("train", "val"):
        (path / split / "images").mkdir(parents=True)
        (path / split / "labels").mkdir(parents=True)


def court_line(points: dict[str, list[float]], w: int, h: int) -> str:
    """One YOLO pose row: the box is the whole frame, then x y v for every landmark."""
    vals = ["0", "0.5", "0.5", "1", "1"]
    for name in KEYPOINT_NAMES:
        if name in points:
            x, y = points[name]
            vals += [f"{x / w:.6f}", f"{y / h:.6f}", "2"]
        else:
            vals += ["0", "0", "0"]
    return " ".join(vals)


def build_players(root: Path, frames: dict[str, dict], val_segments: set[tuple[str, str]]) -> None:
    reviewed_path = root / "players" / "reviewed.txt"
    reviewed = set(reviewed_path.read_text().split()) if reviewed_path.exists() else set()
    skipped_path = root / "players" / "skipped.txt"
    reviewed -= set(skipped_path.read_text().split()) if skipped_path.exists() else set()
    out = root / "datasets" / "players"
    fresh_dir(out)
    counts: dict[str, Counter] = defaultdict(Counter)
    for stem in sorted(reviewed):
        label = root / "players" / "labels" / f"{stem}.txt"
        if stem not in frames or not label.exists():
            continue
        split = split_of(frames[stem], val_segments)
        shutil.copy2(root / "images" / f"{stem}.jpg", out / split / "images" / f"{stem}.jpg")
        shutil.copy2(label, out / split / "labels" / f"{stem}.txt")
        counts[frames[stem]["game_id"]][split] += 1
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: train/images\nval: val/images\n\n"
        "nc: 2\nnames: ['players', 'referee']\n")
    show_counts("players", counts, out / "data.yaml")
    if not reviewed:
        print("          no frames reviewed yet: press n in label_players.py to mark a frame done")


def build_court(root: Path, frames: dict[str, dict], val_segments: set[tuple[str, str]]) -> None:
    out = root / "datasets" / "court"
    fresh_dir(out)
    counts: dict[str, Counter] = defaultdict(Counter)
    for jp in sorted((root / "court" / "labels").glob("*.json")):
        data = json.loads(jp.read_text())
        if data.get("status") != "done" or len(data.get("points", {})) < 4 or jp.stem not in frames:
            continue
        row = frames[jp.stem]
        split = split_of(row, val_segments)
        shutil.copy2(root / "images" / f"{jp.stem}.jpg", out / split / "images" / f"{jp.stem}.jpg")
        (out / split / "labels" / f"{jp.stem}.txt").write_text(
            court_line(data["points"], int(row["width"]), int(row["height"])) + "\n")
        counts[row["game_id"]][split] += 1
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: train/images\nval: val/images\n\n"
        f"kpt_shape: [{len(KEYPOINT_NAMES)}, 3]\nflip_idx: {flip_index()}\n"
        "nc: 1\nnames: ['court']\n"
        f"# keypoint order: {', '.join(KEYPOINT_NAMES)}\n")
    show_counts("court", counts, out / "data.yaml")
    totals = [sum(c[s] for c in counts.values()) for s in ("train", "val")]
    if sum(totals) == 0:
        print("          no court frames done yet: place 4+ points and press n in label_court.py")
    elif min(totals) == 0:
        print("          one split is empty: label frames from more segments, or lower --val-frac")


def build_ball(root: Path, frames: dict[str, dict], val_segments: set[tuple[str, str]]) -> None:
    path = root / "ball" / "labels.json"
    if not path.exists():
        print("[ball]    nothing marked yet, see label_ball.py")
        return
    out = root / "datasets" / "ball"
    fresh_dir(out)
    counts: dict[str, Counter] = defaultdict(Counter)
    for stem, box in sorted(json.loads(path.read_text()).items()):
        if stem not in frames:
            continue
        row = frames[stem]
        split, w, h = split_of(row, val_segments), int(row["width"]), int(row["height"])
        shutil.copy2(root / "images" / f"{stem}.jpg", out / split / "images" / f"{stem}.jpg")
        line = ""
        if box:
            x1, y1, x2, y2 = box
            line = f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n"
        (out / split / "labels" / f"{stem}.txt").write_text(line)
        counts[row["game_id"]][split] += 1
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: train/images\nval: val/images\n\nnc: 1\nnames: ['ball']\n")
    show_counts("ball", counts, out / "data.yaml")


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if not (args.root / "frames.csv").exists():
        print(f"no frames.csv in {args.root}; run sample_frames.py first", file=sys.stderr)
        return 2
    frames = load_frames(args.root)
    val_segments = pick_val_segments(frames, args)
    build_players(args.root, frames, val_segments)
    build_court(args.root, frames, val_segments)
    build_ball(args.root, frames, val_segments)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
