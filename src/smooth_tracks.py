"""Post-process tracker output to reduce fragmentation and fill gaps.

Takes the raw parquet from track_transform.py and:
  1. Merges fragmented tracks with looser spatial-temporal criteria
     than track_transform.py's built-in merger. Catches fragments where
     a player was briefly lost (up to 3 seconds) and then re-detected
     nearby.
  2. Filters merged tracks that are still too short overall — these
     are usually detector noise (e.g. one-frame flickers on courtside
     personnel).
  3. Interpolates positions within each merged track for short gaps,
     so the visualization renders a continuous trajectory instead of
     the dot disappearing and reappearing.

Usage:
    python src/smooth_tracks.py \\
        --parquet data/parquet/test_clip_trackingNEW1.parquet \\
        --out data/parquet/test_clip_smoothed.parquet
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# Columns that get linearly interpolated when filling gaps. Any other
# columns are copied from the preceding real row.
NUMERIC_INTERP_COLS = ["pixel_x", "pixel_y", "court_x", "court_y", "cx", "cy"]


def merge_fragmented_tracks(
    df: pd.DataFrame,
    max_frame_gap: int,
    max_pixel_dist: int,
) -> dict[int, int]:
    """Return a track_id → canonical_id map. Two tracks A and B are
    merged if:
      - A ends before B starts (no temporal overlap)
      - The gap between them is ≤ max_frame_gap
      - A's last position is within max_pixel_dist of B's first position

    This is the same logic as track_transform.py's built-in merger but
    with looser default thresholds, and it runs on top of whatever was
    already merged, catching fragments the initial pass missed.
    """
    stats = df.groupby("track_id").agg(
        first_frame=("frame", "min"),
        last_frame=("frame", "max"),
        first_px=("pixel_x", "first"),
        first_py=("pixel_y", "first"),
        last_px=("pixel_x", "last"),
        last_py=("pixel_y", "last"),
    )
    frames_by_track = df.groupby("track_id")["frame"].apply(set)
    stats["frames"] = frames_by_track

    merge_map: dict[int, int] = {}
    sorted_tracks = stats.sort_values("first_frame")

    for tid_b, row_b in sorted_tracks.iterrows():
        best_match = None
        best_gap = float("inf")
        for tid_a, row_a in sorted_tracks.iterrows():
            if tid_a == tid_b:
                continue
            gap = row_b["first_frame"] - row_a["last_frame"]
            if gap < 1 or gap > max_frame_gap:
                continue
            if row_a["frames"] & row_b["frames"]:
                continue  # tracks overlap in time — can't be the same player
            dist = np.hypot(
                row_a["last_px"] - row_b["first_px"],
                row_a["last_py"] - row_b["first_py"],
            )
            if dist > max_pixel_dist:
                continue
            if gap < best_gap:
                best_gap = gap
                best_match = tid_a
        if best_match is not None:
            # Follow the merge chain: if best_match was already merged,
            # use its canonical id.
            canonical = best_match
            while canonical in merge_map:
                canonical = merge_map[canonical]
            merge_map[tid_b] = canonical
    return merge_map


def filter_short_tracks(
    df: pd.DataFrame, min_length: int
) -> pd.DataFrame:
    """Drop tracks with fewer than min_length rows. Applied AFTER
    merging, so a track that gained rows via merging counts."""
    counts = df.groupby("track_id").size()
    valid = counts[counts >= min_length].index
    return df[df["track_id"].isin(valid)].copy()


def smooth_positions(df: pd.DataFrame, window: int) -> pd.DataFrame:
    """Apply a centered moving-average smoother to position columns
    within each track. Reduces frame-to-frame detection jitter without
    introducing lag (centered window uses past + future frames).
    """
    if window <= 1:
        return df

    def _smooth_group(g):
        g = g.sort_values("frame").copy()
        for col in NUMERIC_INTERP_COLS:
            if col in g.columns:
                g[col] = g[col].rolling(
                    window, center=True, min_periods=1,
                ).mean()
        return g

    return df.groupby(
        "track_id", group_keys=False,
    ).apply(_smooth_group).reset_index(drop=True)


def interpolate_gaps(df: pd.DataFrame, max_gap: int) -> pd.DataFrame:
    """For each track, insert rows for missing frames within gaps of up
    to max_gap frames. Positions are linearly interpolated; other
    columns are copied from the preceding real row.
    """
    if "interpolated" not in df.columns:
        df = df.copy()
        df["interpolated"] = False

    chunks = []
    for _tid, group in df.groupby("track_id"):
        g = group.sort_values("frame").reset_index(drop=True)
        if len(g) < 2:
            chunks.append(g)
            continue

        pieces: list[pd.DataFrame] = [g.iloc[[0]]]
        for i in range(1, len(g)):
            f_prev = int(g.iloc[i - 1]["frame"])
            f_curr = int(g.iloc[i]["frame"])
            gap = f_curr - f_prev
            if 1 < gap <= max_gap:
                new_rows = []
                for f in range(f_prev + 1, f_curr):
                    t = (f - f_prev) / gap
                    row = g.iloc[i - 1].copy()
                    row["frame"] = f
                    row["interpolated"] = True
                    for col in NUMERIC_INTERP_COLS:
                        if col in g.columns:
                            row[col] = (
                                (1 - t) * g.iloc[i - 1][col]
                                + t * g.iloc[i][col]
                            )
                    new_rows.append(row)
                if new_rows:
                    pieces.append(pd.DataFrame(new_rows))
            pieces.append(g.iloc[[i]])
        chunks.append(pd.concat(pieces, ignore_index=True))
    return pd.concat(chunks, ignore_index=True)


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--parquet", required=True)
    p.add_argument("--out", required=True)
    p.add_argument(
        "--max-frame-gap", type=int, default=90,
        help="Merge tracks separated by up to this many frames "
             "(default 90 = 3 sec at 30fps)",
    )
    p.add_argument(
        "--max-pixel-dist", type=int, default=150,
        help="Merge tracks whose endpoints are within this many "
             "pixels (default 150)",
    )
    p.add_argument(
        "--min-track-length", type=int, default=30,
        help="Drop merged tracks with fewer than this many total "
             "frames (default 30 = 1 sec)",
    )
    p.add_argument(
        "--smooth-window", type=int, default=5,
        help="Rolling window (frames) for the position smoother. "
             "Use 1 to disable smoothing. Default 5 (~0.17s) "
             "removes jitter without noticeable lag.",
    )
    return p.parse_args(argv)


def main(argv):
    args = parse_args(argv)
    if not Path(args.parquet).exists():
        print(f"not found: {args.parquet}", file=sys.stderr)
        return 2

    print(f"[smooth] loading {args.parquet}")
    df = pd.read_parquet(args.parquet)
    n0 = df["track_id"].nunique()
    print(f"[smooth] {len(df)} rows, {n0} unique track_ids")

    print(f"[smooth] merging fragmented tracks "
          f"(gap≤{args.max_frame_gap} frames, dist≤{args.max_pixel_dist}px)")
    merge_map = merge_fragmented_tracks(
        df, args.max_frame_gap, args.max_pixel_dist,
    )
    if merge_map:
        df["track_id"] = df["track_id"].map(
            lambda x: merge_map.get(x, x)
        )
    n1 = df["track_id"].nunique()
    print(f"[smooth]   {n0} → {n1} track_ids ({n0 - n1} fragments merged)")

    print(f"[smooth] dropping tracks shorter than {args.min_track_length} frames")
    df = filter_short_tracks(df, args.min_track_length)
    n2 = df["track_id"].nunique()
    print(f"[smooth]   {n1} → {n2} track_ids ({n1 - n2} filtered out)")

    print(f"[smooth] interpolating gaps ≤{args.max_frame_gap} frames")
    df["interpolated"] = False
    r0 = len(df)
    df = interpolate_gaps(df, args.max_frame_gap)
    r1 = len(df)
    print(f"[smooth]   {r0} → {r1} rows "
          f"({r1 - r0} interpolated frame-positions added)")

    if args.smooth_window > 1:
        print(f"[smooth] smoothing positions with a {args.smooth_window}-frame "
              f"centered moving average")
        df = smooth_positions(df, args.smooth_window)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"[smooth] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
