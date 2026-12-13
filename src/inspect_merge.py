"""Inspect why a merged_id has teleport jumps.

For each large frame-to-frame jump in a merged trajectory, show:
  - the source row's track_id, frame, position
  - the destination row's track_id, frame, position
  - whether the two source tracks overlap in time
  - the frame gap (could be 0 if back-to-back, or negative if overlapping)

The goal isn't to fix anything yet. It's to characterize each teleport
as one of:
  - SAME-PLAYER GAP: tracks 11/22 cover the same player across a gap
    (track 11 ends, player keeps moving while detection drops,
     track 22 picks the player up further along). Merge was CORRECT
     even though the spliced trajectory has a "jump."
  - PARALLEL TRACKING: both tracks active at the same frame. Either
    the same player tracked twice (tracker double-counted) or two
    different jersey-5 players (which shouldn't happen on one team
    but worth ruling out).
  - DIFFERENT PLAYER MERGE: tracks belong to different players who
    both got OCR'd to "5". This would be a real merge bug needing
    a spatial guard.

Usage:
    python src/inspect_merge.py \\
        --identified data/identified/test_clip/tracks_identified.parquet \\
        --merged-id 11
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


JUMP_THRESH = 100.0  # only inspect jumps at least this large (px/frame)


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--identified", required=True)
    p.add_argument(
        "--merged-id", type=int, required=True,
        help="The merged_id whose teleports we want to characterize.",
    )
    p.add_argument(
        "--threshold", type=float, default=JUMP_THRESH,
        help="Frame-to-frame jump threshold in pixels.",
    )
    return p.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    df = pd.read_parquet(args.identified)
    sub = df[df["merged_id"] == args.merged_id].copy()
    if sub.empty:
        print(f"no rows for merged_id={args.merged_id}", file=sys.stderr)
        return 2

    jersey = sub["player_jersey"].dropna().unique()
    jersey = jersey[0] if len(jersey) else "?"
    component_tracks = sorted(sub["track_id"].unique().tolist())

    print(f"merged_id={args.merged_id} jersey={jersey!r} "
          f"component tracks={component_tracks}")
    print(f"total rows: {len(sub)}")
    print()

    # Per-component track frame ranges
    print("Component track frame ranges:")
    track_ranges: dict[int, tuple[int, int]] = {}
    for tid in component_tracks:
        t = sub[sub["track_id"] == tid]
        f_lo, f_hi = int(t["frame"].min()), int(t["frame"].max())
        track_ranges[tid] = (f_lo, f_hi)
        print(f"  track {tid:>3d}: frames {f_lo:>4d}-{f_hi:>4d}  "
              f"({len(t)} rows)")

    # Detect time overlap between component tracks
    print()
    print("Pairwise overlap:")
    overlaps_exist = False
    for i, ti in enumerate(component_tracks):
        for tj in component_tracks[i + 1:]:
            a_lo, a_hi = track_ranges[ti]
            b_lo, b_hi = track_ranges[tj]
            ov_lo = max(a_lo, b_lo)
            ov_hi = min(a_hi, b_hi)
            if ov_hi >= ov_lo:
                overlaps_exist = True
                # Frames where both tracks have a row
                a_frames = set(sub[sub["track_id"] == ti]["frame"])
                b_frames = set(sub[sub["track_id"] == tj]["frame"])
                shared = sorted(a_frames & b_frames)
                print(f"  tracks {ti} and {tj}: frame-range overlap "
                      f"{ov_lo}-{ov_hi}  shared_frames={len(shared)}")
                if shared:
                    # Show positions in a few shared frames
                    for f in shared[:3]:
                        ra = sub[(sub["track_id"] == ti) & (sub["frame"] == f)].iloc[0]
                        rb = sub[(sub["track_id"] == tj) & (sub["frame"] == f)].iloc[0]
                        dist = np.hypot(ra["cx"] - rb["cx"], ra["cy"] - rb["cy"])
                        print(f"    frame {f}: track{ti}=({ra['cx']:.0f},{ra['cy']:.0f}) "
                              f"track{tj}=({rb['cx']:.0f},{rb['cy']:.0f})  "
                              f"dist={dist:.0f}px")
            else:
                gap = ov_lo - ov_hi  # positive = gap size in frames
                print(f"  tracks {ti} and {tj}: no overlap  "
                      f"gap={gap} frames "
                      f"({ti}:{a_lo}-{a_hi}, {tj}:{b_lo}-{b_hi})")
    if not overlaps_exist:
        print("  (none — all component tracks are temporally disjoint)")

    # Compute consecutive jumps as the sanity script does
    print()
    print(f"Teleports (jumps >= {args.threshold}px between consecutive frames):")
    g = sub.sort_values("frame").reset_index(drop=True)
    # We need to know which track_id each row belongs to for context.
    g["dframe"] = g["frame"].diff()
    g["dx"] = g["cx"].diff()
    g["dy"] = g["cy"].diff()
    g["jump"] = np.hypot(g["dx"], g["dy"])
    g["prev_track"] = g["track_id"].shift()
    teleports = g[
        (g["dframe"] == 1) & (g["jump"] >= args.threshold)
    ]
    if teleports.empty:
        print("  (none)")
        return 0
    for _, row in teleports.iterrows():
        same_track = row["track_id"] == row["prev_track"]
        bridge = "SAME-TRACK" if same_track else "TRACK-BOUNDARY"
        print(
            f"  frame={int(row['frame']):>4d}  "
            f"prev_track={int(row['prev_track']):>3d} -> "
            f"track={int(row['track_id']):>3d}  "
            f"jump={row['jump']:>6.1f}px  "
            f"dx={row['dx']:>+6.1f}  dy={row['dy']:>+6.1f}  "
            f"[{bridge}]"
        )

    # Interpretation hint
    print()
    print("Interpretation:")
    print("  SAME-TRACK teleport = the underlying BotSort track itself has "
          "a teleport. (Should not happen given the sanity check showed all "
          "solo tracks ok. If it does, the track is internally corrupted.)")
    print("  TRACK-BOUNDARY teleport = the jump is at the seam between two "
          "merged tracks. Whether this is a real bug depends on whether "
          "the two tracks overlap in time (parallel/duplicate) or are "
          "back-to-back (same-player gap).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
