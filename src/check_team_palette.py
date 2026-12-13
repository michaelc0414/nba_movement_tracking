"""Visual sanity check for ClipTeamPalette.

Builds a palette from a clip, then dumps a grid image per cluster label
so you can eyeball whether k-means is grouping crops the way you'd
expect (team A together, team B together, refs separate, junk in
"other"). Run this before plugging the palette into the tracker.

Usage:
    python src/check_team_palette.py --clip data/clips/test_clip.mp4

Writes:
    data/palette_check/<clip_stem>/palette_stats.txt
    data/palette_check/<clip_stem>/grid_team_a.jpg
    data/palette_check/<clip_stem>/grid_team_b.jpg
    data/palette_check/<clip_stem>/grid_ref.jpg
    data/palette_check/<clip_stem>/grid_other.jpg
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from team_gate import ClipTeamPalette, TEAM_A, TEAM_B, REF, OTHER


def make_detect_fn(model: YOLO, conf: float, imgsz: int):
    """Adapt a YOLO model into the detect_fn signature ClipTeamPalette
    expects: callable(frame) -> Nx6 (x1,y1,x2,y2,conf,cls)."""
    def detect(frame: np.ndarray) -> np.ndarray:
        results = model(frame, conf=conf, imgsz=imgsz, verbose=False)[0]
        out = []
        for box in results.boxes:
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
            out.append([x1, y1, x2, y2, float(box.conf), float(box.cls)])
        return np.array(out) if out else np.empty((0, 6))
    return detect


def collect_labeled_crops(
    clip_path: Path,
    detect_fn,
    palette: ClipTeamPalette,
    sample_every: int,
    min_box_area: int,
    per_label_cap: int = 64,
) -> dict[str, list[tuple[np.ndarray, float]]]:
    """Walk the clip again, classifying each crop and bucketing by label.

    Returns dict label -> list of (crop, confidence) tuples, capped per
    label to keep the output grid a reasonable size.
    """
    buckets: dict[str, list[tuple[np.ndarray, float]]] = {
        TEAM_A: [], TEAM_B: [], REF: [], OTHER: [],
    }
    cap = cv2.VideoCapture(str(clip_path))
    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % sample_every == 0:
                for det in detect_fn(frame):
                    x1, y1, x2, y2 = (int(v) for v in det[:4])
                    if (x2 - x1) * (y2 - y1) < min_box_area:
                        continue
                    crop = frame[max(0, y1):y2, max(0, x1):x2]
                    if crop.size == 0:
                        continue
                    label, conf = palette.classify(crop)
                    if len(buckets[label]) < per_label_cap:
                        buckets[label].append((crop, conf))
            frame_idx += 1
    finally:
        cap.release()
    return buckets


def make_grid(
    crops_with_conf: list[tuple[np.ndarray, float]],
    cell_size: int = 96,
    cols: int = 8,
) -> np.ndarray:
    """Tile crops into a grid image with confidence written on each cell."""
    if not crops_with_conf:
        # Return a small placeholder so we still write a file
        placeholder = np.full((cell_size, cell_size, 3), 64, dtype=np.uint8)
        cv2.putText(
            placeholder, "empty", (8, cell_size // 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1,
        )
        return placeholder

    n = len(crops_with_conf)
    rows = (n + cols - 1) // cols
    grid = np.full(
        (rows * cell_size, cols * cell_size, 3), 32, dtype=np.uint8
    )
    for i, (crop, conf) in enumerate(crops_with_conf):
        r, c = divmod(i, cols)
        # Resize crop to fit cell, preserving aspect ratio by letterboxing
        ch, cw = crop.shape[:2]
        scale = min(cell_size / ch, cell_size / cw)
        new_h, new_w = max(1, int(ch * scale)), max(1, int(cw * scale))
        resized = cv2.resize(crop, (new_w, new_h))
        # Center in cell
        y0 = r * cell_size + (cell_size - new_h) // 2
        x0 = c * cell_size + (cell_size - new_w) // 2
        grid[y0:y0 + new_h, x0:x0 + new_w] = resized
        # Confidence text in top-left of cell (truncated if huge)
        conf_str = f"{conf:.1f}" if conf < 99 else "inf"
        cv2.putText(
            grid, conf_str,
            (c * cell_size + 2, r * cell_size + 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1,
        )
    return grid


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--clip", required=True, help="Path to clip mp4")
    p.add_argument(
        "--weights",
        default="runs/detect/models/player_detector5/weights/best.pt",
    )
    p.add_argument("--conf", type=float, default=0.3)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument(
        "--sample-every", type=int, default=10,
        help="Run detection every Nth frame for palette + grid sampling",
    )
    p.add_argument(
        "--k", type=int, default=2,
        help="K-means cluster count. Default 2 (just team A vs team B) "
             "works well when teams differ mainly in brightness. Try 3 "
             "or 4 if you have a colored matchup where refs need their "
             "own bucket.",
    )
    p.add_argument(
        "--luminance-weight", type=float, default=1.0,
        help="Scale applied to LAB's L channel before clustering. 1.0 "
             "(default) is correct when teams differ mainly in "
             "brightness (e.g. white vs dark). Try 0.3 for colored "
             "matchups where chroma should drive the clustering.",
    )
    p.add_argument(
        "--out-root", default="data/palette_check",
        help="Output directory (clip stem will be appended)",
    )
    p.add_argument(
        "--per-label-cap", type=int, default=64,
        help="Max thumbnails per label in the grid",
    )
    return p.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    clip_path = Path(args.clip)
    if not clip_path.exists():
        print(f"clip not found: {clip_path}", file=sys.stderr)
        return 2

    print(f"[palette-check] loading detector: {args.weights}")
    model = YOLO(args.weights)
    detect_fn = make_detect_fn(model, conf=args.conf, imgsz=args.imgsz)

    print(f"[palette-check] building palette from {clip_path.name}...")
    palette = ClipTeamPalette.from_clip(
        clip_path=clip_path,
        detect_fn=detect_fn,
        sample_every=args.sample_every,
        k=args.k,
        luminance_weight=args.luminance_weight,
    )
    print(palette.describe())

    print("[palette-check] collecting labeled crops for grid...")
    buckets = collect_labeled_crops(
        clip_path=clip_path,
        detect_fn=detect_fn,
        palette=palette,
        sample_every=args.sample_every,
        min_box_area=4000,
        per_label_cap=args.per_label_cap,
    )

    out_dir = Path(args.out_root) / clip_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "palette_stats.txt", "w") as f:
        f.write(palette.describe() + "\n")
        f.write("\nGrid counts (crops shown / total classified):\n")
        for label in (TEAM_A, TEAM_B, REF, OTHER):
            f.write(f"  {label:8s}  shown={len(buckets[label])}\n")

    for label in (TEAM_A, TEAM_B, REF, OTHER):
        grid = make_grid(buckets[label])
        path = out_dir / f"grid_{label}.jpg"
        cv2.imwrite(str(path), grid)
        print(f"[palette-check]   wrote {path}  ({len(buckets[label])} crops)")

    print(f"[palette-check] done. Inspect {out_dir} to verify clusters.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
