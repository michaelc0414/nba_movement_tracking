"""Measurement-only diagnostic: how often can EasyOCR read a jersey
number off a BotSort track?

This script does NOT build the track->identity assignment yet. It
answers the prior question: is OCR per-frame reliable enough to be the
load-bearing signal for identity? Without that data, building a voting
layer is premature.

For each of the N longest BotSort tracks in the parquet, sample ~20
evenly-spaced frames, crop the player's upper-back region (where jersey
numbers live), run EasyOCR with a digit allowlist, and dump:

  data/ocr_diagnostic/<clip_stem>/ocr_reads.csv
      track_id, frame, ocr_text, ocr_conf, n_reads

  data/ocr_diagnostic/<clip_stem>/track_<id>.jpg
      Grid of sampled crops with each crop's OCR result drawn on it.
      Eyeball this to see why OCR did or didn't work.

  data/ocr_diagnostic/<clip_stem>/summary.txt
      Per-track read rate, most-common number, agreement rate.

Usage:
    python src/diagnose_jersey_ocr.py --clip data/clips/test_clip.mp4 \\
        --parquet data/bakeoff/20260524-194826/tracks_botsort_test_clip.parquet
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


# Jersey numbers sit on the upper back / chest. The detection box
# covers the whole player; we want roughly the top third minus the
# head. These fractions are crude but a reasonable starting point.
JERSEY_Y_TOP = 0.18   # skip head/hair
JERSEY_Y_BOTTOM = 0.50  # stop before mid-torso
JERSEY_X_LEFT = 0.20   # trim arms
JERSEY_X_RIGHT = 0.80


def jersey_region(crop: np.ndarray) -> np.ndarray:
    """Return the rectangle of a player crop where a jersey number is
    most likely to be readable."""
    h, w = crop.shape[:2]
    y0 = int(h * JERSEY_Y_TOP)
    y1 = int(h * JERSEY_Y_BOTTOM)
    x0 = int(w * JERSEY_X_LEFT)
    x1 = int(w * JERSEY_X_RIGHT)
    if y1 <= y0 or x1 <= x0:
        return crop
    return crop[y0:y1, x0:x1]


def pick_longest_tracks(df: pd.DataFrame, n: int) -> list[int]:
    """Return the n track_ids with the longest frame-range duration."""
    durations = df.groupby("track_id")["frame"].agg(
        lambda s: s.max() - s.min() + 1
    )
    return list(durations.sort_values(ascending=False).head(n).index)


def sample_frames(track_df: pd.DataFrame, n_samples: int) -> pd.DataFrame:
    """Pick n_samples evenly-spaced rows from a single-track dataframe.
    Returns rows in order of frame."""
    track_df = track_df.sort_values("frame").reset_index(drop=True)
    if len(track_df) <= n_samples:
        return track_df
    idx = np.linspace(0, len(track_df) - 1, n_samples).astype(int)
    return track_df.iloc[idx].reset_index(drop=True)


def read_jersey(
    reader, crop: np.ndarray
) -> tuple[str, float, int]:
    """Run EasyOCR (digits only) on the jersey region of a player crop.

    Returns (text, confidence, n_reads):
        text: best digit string found, or "" if nothing
        confidence: confidence of the best read, or 0.0
        n_reads: how many digit groups EasyOCR returned in total
    """
    region = jersey_region(crop)
    if region.size == 0:
        return "", 0.0, 0
    # Upscale: jersey numbers in broadcast video are tiny. EasyOCR does
    # better on larger inputs. 2x with cubic is cheap and usually helps.
    region = cv2.resize(
        region, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC,
    )
    try:
        results = reader.readtext(region, allowlist="0123456789")
    except Exception:  # noqa: BLE001
        return "", 0.0, 0
    if not results:
        return "", 0.0, 0
    # Pick the result with the highest confidence
    results.sort(key=lambda r: r[2], reverse=True)
    _, text, conf = results[0]
    text = text.strip()
    return text, float(conf), len(results)


def make_grid(
    crops_with_reads: list[tuple[np.ndarray, str, float]],
    cell_w: int = 120,
    cell_h: int = 200,
    cols: int = 5,
) -> np.ndarray:
    """Tile crops into a grid with the OCR result drawn on each cell."""
    if not crops_with_reads:
        return np.full((cell_h, cell_w, 3), 64, dtype=np.uint8)
    n = len(crops_with_reads)
    rows = (n + cols - 1) // cols
    grid = np.full((rows * cell_h, cols * cell_w, 3), 32, dtype=np.uint8)
    for i, (crop, text, conf) in enumerate(crops_with_reads):
        r, c = divmod(i, cols)
        ch, cw = crop.shape[:2]
        scale = min(cell_w / cw, cell_h / ch)
        new_w, new_h = max(1, int(cw * scale)), max(1, int(ch * scale))
        resized = cv2.resize(crop, (new_w, new_h))
        y0 = r * cell_h + (cell_h - new_h) // 2
        x0 = c * cell_w + (cell_w - new_w) // 2
        grid[y0:y0 + new_h, x0:x0 + new_w] = resized
        # Annotate: green if any text was read, gray if not
        color = (0, 255, 0) if text else (128, 128, 128)
        label = f"'{text}' {conf:.2f}" if text else "(no read)"
        cv2.putText(
            grid, label,
            (c * cell_w + 4, r * cell_h + 14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1,
        )
    return grid


def summarize_track(reads: list[tuple[int, str, float]]) -> dict:
    """Per-track summary stats."""
    n_total = len(reads)
    with_text = [r for r in reads if r[1]]
    n_with_text = len(with_text)
    read_rate = n_with_text / n_total if n_total else 0.0

    # Most common number, ignoring blanks
    texts = [t for _, t, _ in with_text]
    most_common = Counter(texts).most_common(1)
    top_text, top_count = (most_common[0] if most_common else ("", 0))
    agreement_rate = (top_count / n_with_text) if n_with_text else 0.0

    confs = [c for _, _, c in with_text]
    mean_conf = float(np.mean(confs)) if confs else 0.0

    return dict(
        samples=n_total,
        reads=n_with_text,
        read_rate=round(read_rate, 3),
        top_number=top_text,
        agreement_rate=round(agreement_rate, 3),
        mean_conf=round(mean_conf, 3),
    )


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--clip", required=True, help="Path to clip mp4")
    p.add_argument(
        "--parquet", required=True,
        help="Path to a BotSort tracks parquet from the bakeoff",
    )
    p.add_argument(
        "--n-tracks", type=int, default=5,
        help="How many of the longest tracks to inspect",
    )
    p.add_argument(
        "--samples-per-track", type=int, default=20,
        help="How many evenly-spaced frames to sample per track",
    )
    p.add_argument(
        "--out-root", default="data/ocr_diagnostic",
        help="Output directory (clip stem appended)",
    )
    return p.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    clip_path = Path(args.clip)
    parquet_path = Path(args.parquet)
    if not clip_path.exists():
        print(f"clip not found: {clip_path}", file=sys.stderr)
        return 2
    if not parquet_path.exists():
        print(f"parquet not found: {parquet_path}", file=sys.stderr)
        return 2

    print(f"[ocr-diag] loading {parquet_path}")
    df = pd.read_parquet(parquet_path)
    print(f"[ocr-diag] {len(df)} rows, {df['track_id'].nunique()} unique tracks")

    track_ids = pick_longest_tracks(df, args.n_tracks)
    print(f"[ocr-diag] inspecting {len(track_ids)} longest tracks: {track_ids}")

    # Pre-collect the (frame, track_id, box) tuples we want crops for,
    # so we walk the video exactly once instead of per-track.
    want: dict[int, list[tuple[int, tuple[int, int, int, int]]]] = {}
    # frame_idx -> list of (track_id, (x1,y1,x2,y2))
    sampled_by_track: dict[int, pd.DataFrame] = {}
    for tid in track_ids:
        sampled = sample_frames(
            df[df["track_id"] == tid], args.samples_per_track,
        )
        sampled_by_track[tid] = sampled
        for _, row in sampled.iterrows():
            f = int(row["frame"])
            box = (int(row["x1"]), int(row["y1"]),
                   int(row["x2"]), int(row["y2"]))
            want.setdefault(f, []).append((tid, box))

    # Walk the video once and collect every crop we need
    print(f"[ocr-diag] walking clip to collect {sum(len(v) for v in want.values())} crops...")
    crops: dict[tuple[int, int], np.ndarray] = {}
    cap = cv2.VideoCapture(str(clip_path))
    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx in want:
                for tid, (x1, y1, x2, y2) in want[frame_idx]:
                    h, w = frame.shape[:2]
                    x1c = max(0, min(x1, w - 1))
                    x2c = max(0, min(x2, w))
                    y1c = max(0, min(y1, h - 1))
                    y2c = max(0, min(y2, h))
                    if x2c > x1c and y2c > y1c:
                        crops[(tid, frame_idx)] = frame[y1c:y2c, x1c:x2c].copy()
            frame_idx += 1
    finally:
        cap.release()

    # Initialize EasyOCR lazily (GPU; matches ocr_utils.py setup)
    print("[ocr-diag] initializing EasyOCR...")
    import easyocr
    reader = easyocr.Reader(["en"], gpu=True, verbose=False)

    out_dir = Path(args.out_root) / clip_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_rows: list[dict] = []
    summary_lines: list[str] = ["per-track OCR diagnostic:\n"]
    for tid in track_ids:
        sampled = sampled_by_track[tid]
        per_track_reads: list[tuple[int, str, float]] = []
        crops_for_grid: list[tuple[np.ndarray, str, float]] = []
        for _, row in sampled.iterrows():
            f = int(row["frame"])
            crop = crops.get((tid, f))
            if crop is None:
                continue
            text, conf, n_reads = read_jersey(reader, crop)
            per_track_reads.append((f, text, conf))
            csv_rows.append(dict(
                track_id=tid, frame=f, ocr_text=text,
                ocr_conf=round(conf, 3), n_reads=n_reads,
            ))
            crops_for_grid.append((crop, text, conf))

        grid = make_grid(crops_for_grid)
        grid_path = out_dir / f"track_{tid}.jpg"
        cv2.imwrite(str(grid_path), grid)

        s = summarize_track(per_track_reads)
        summary_lines.append(
            f"  track {tid:>3d}: samples={s['samples']:>2d}  reads={s['reads']:>2d}  "
            f"read_rate={s['read_rate']:.1%}  top='{s['top_number']}'  "
            f"agree={s['agreement_rate']:.1%}  mean_conf={s['mean_conf']:.2f}"
        )
        print(summary_lines[-1])

    pd.DataFrame(csv_rows).to_csv(out_dir / "ocr_reads.csv", index=False)
    (out_dir / "summary.txt").write_text("\n".join(summary_lines) + "\n")
    print(f"[ocr-diag] wrote {out_dir / 'ocr_reads.csv'}")
    print(f"[ocr-diag] wrote {out_dir / 'summary.txt'}")
    print(f"[ocr-diag] wrote {len(track_ids)} grid images to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
