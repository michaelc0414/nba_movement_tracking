"""Sanity-check the merged trajectories from identify_tracks.

For each labeled merged identity in tracks_identified.parquet, compute
frame-to-frame (cx, cy) jumps. Flag jumps that would be physically
impossible for a single player (teleports).

The key constraint: a merge that stitches multiple BotSort tracks
together is only correct if the resulting trajectory moves smoothly.
If frame N has the player at (100, 500) and frame N+1 has them at
(1500, 200), that's not one player — that's a bad merge or a bad
underlying track.

Three categories reported separately:
  - MERGED identities: 2+ track fragments collapsed by jersey label.
    Most-likely place for teleport bugs.
  - SOLO labeled identities: one track with a confident jersey.
    Should be smooth by construction (BotSort doesn't teleport
    within a track), but worth checking as a control.
  - SPLIT-VOTE tracks: tracks the labeler flagged as ambiguous.
    Expect: some real ID swaps visible as teleports.

Usage:
    python src/sanity_check_trajectories.py \\
        --identified data/identified/test_clip/tracks_identified.parquet
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# Frame-to-frame jump thresholds in pixels. Derived from:
#   ~25 ft/sec sprint pace, ~20 px/ft on a typical broadcast crop,
#   30 fps → ~17 px/frame at top speed. Allow generous slack for
#   camera motion and detection jitter.
JUMP_WARN_PX = 100   # suspicious — possible bad merge or detector noise
JUMP_FAIL_PX = 300   # almost certainly impossible without camera cut


def consecutive_jumps(group: pd.DataFrame) -> pd.DataFrame:
    """For a single identity's frames (sorted), return per-step deltas
    between *consecutive* frames only (skips gaps where the track was
    inactive). Returns DataFrame with columns frame, dframe, dx, dy, jump.
    """
    g = group.sort_values("frame").reset_index(drop=True)
    if len(g) < 2:
        return pd.DataFrame(
            columns=["frame", "dframe", "dx", "dy", "jump", "consecutive"]
        )
    df_diff = g["frame"].diff()
    dx = g["cx"].diff()
    dy = g["cy"].diff()
    jump = np.sqrt(dx ** 2 + dy ** 2)
    out = pd.DataFrame({
        "frame": g["frame"].values[1:],
        "dframe": df_diff.values[1:].astype(int),
        "dx": dx.values[1:],
        "dy": dy.values[1:],
        "jump": jump.values[1:],
    })
    # Only score jumps that happened over 1 frame. Gaps are
    # legitimately allowed to be larger because the track was
    # inactive in between.
    out["consecutive"] = out["dframe"] == 1
    return out


def assess(group: pd.DataFrame, identity_key: str) -> dict:
    """Return summary stats for one identity group (one merged_id or
    one track_id, depending on caller)."""
    jumps = consecutive_jumps(group)
    consecutive = jumps[jumps["consecutive"]]
    if len(consecutive) == 0:
        return dict(
            identity=identity_key,
            n_frames=int(len(group)),
            n_consec=0,
            max_jump=0.0,
            p95_jump=0.0,
            n_warn=0,
            n_fail=0,
            verdict="too-short",
        )
    max_jump = float(consecutive["jump"].max())
    p95_jump = float(consecutive["jump"].quantile(0.95))
    n_warn = int((consecutive["jump"] >= JUMP_WARN_PX).sum())
    n_fail = int((consecutive["jump"] >= JUMP_FAIL_PX).sum())
    if n_fail > 0:
        verdict = "TELEPORT"
    elif n_warn > 0:
        verdict = "suspicious"
    else:
        verdict = "ok"
    return dict(
        identity=identity_key,
        n_frames=int(len(group)),
        n_consec=int(len(consecutive)),
        max_jump=round(max_jump, 1),
        p95_jump=round(p95_jump, 1),
        n_warn=n_warn,
        n_fail=n_fail,
        verdict=verdict,
    )


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--identified", required=True,
        help="Path to tracks_identified.parquet from identify_tracks.py",
    )
    p.add_argument(
        "--out-root", default="data/identified",
        help="Output goes next to the input parquet by default",
    )
    return p.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    in_path = Path(args.identified)
    if not in_path.exists():
        print(f"not found: {in_path}", file=sys.stderr)
        return 2

    print(f"[sanity] loading {in_path}")
    df = pd.read_parquet(in_path)
    print(f"[sanity] {len(df)} rows")

    # Required columns
    for col in ("track_id", "merged_id", "player_jersey",
                "identity_status", "frame", "cx", "cy"):
        if col not in df.columns:
            print(f"missing column {col}", file=sys.stderr)
            return 2

    # Partition tracks into the three buckets
    # 1) Merged identities: a merged_id covering >=2 distinct track_ids
    merged_id_to_tracks = (
        df.groupby("merged_id")["track_id"].nunique()
    )
    real_merges = merged_id_to_tracks[merged_id_to_tracks >= 2].index.tolist()

    # 2) Solo labeled: identity_status=="labeled" and merged_id not in real_merges
    labeled_df = df[df["identity_status"] == "labeled"]
    solo_labeled_ids = sorted(set(
        labeled_df["merged_id"].unique()
    ) - set(real_merges))

    # 3) Split-vote tracks
    split_tids = sorted(
        df[df["identity_status"] == "split"]["track_id"].unique().tolist()
    )

    out_path = in_path.parent / "trajectory_sanity.txt"
    lines: list[str] = []

    # --- MERGED IDENTITIES (the high-stakes group) ---
    lines.append("=== MERGED identities (2+ track fragments stitched) ===")
    if not real_merges:
        lines.append("  (none in this clip)")
    for mid in real_merges:
        sub = df[df["merged_id"] == mid]
        jersey = sub["player_jersey"].dropna().unique()
        jersey = jersey[0] if len(jersey) else "?"
        constituent = sorted(sub["track_id"].unique().tolist())
        s = assess(sub, f"merged_id={mid} jersey={jersey}")
        lines.append(
            f"  merged_id={mid:>3d} jersey={jersey!r:<6s} "
            f"tracks={constituent}  "
            f"frames={s['n_frames']}  max_jump={s['max_jump']:>6.1f}px  "
            f"p95={s['p95_jump']:>6.1f}px  warn={s['n_warn']:>2d}  "
            f"fail={s['n_fail']:>2d}  verdict={s['verdict']}"
        )

    # --- SOLO LABELED (control) ---
    lines.append("")
    lines.append("=== SOLO labeled identities (one track each, control) ===")
    for mid in solo_labeled_ids:
        sub = df[df["merged_id"] == mid]
        jersey = sub["player_jersey"].dropna().unique()
        jersey = jersey[0] if len(jersey) else "?"
        s = assess(sub, f"track {mid} jersey={jersey}")
        lines.append(
            f"  track={mid:>3d}  jersey={jersey!r:<6s}  "
            f"frames={s['n_frames']}  max_jump={s['max_jump']:>6.1f}px  "
            f"p95={s['p95_jump']:>6.1f}px  warn={s['n_warn']:>2d}  "
            f"fail={s['n_fail']:>2d}  verdict={s['verdict']}"
        )

    # --- SPLIT-VOTE (expect issues here) ---
    lines.append("")
    lines.append("=== SPLIT-VOTE tracks (expected to have issues) ===")
    if not split_tids:
        lines.append("  (none)")
    for tid in split_tids:
        sub = df[df["track_id"] == tid]
        jersey = sub["player_jersey"].dropna().unique()
        jersey = jersey[0] if len(jersey) else "?"
        s = assess(sub, f"track {tid}")
        lines.append(
            f"  track={tid:>3d}  jersey={jersey!r:<6s}  "
            f"frames={s['n_frames']}  max_jump={s['max_jump']:>6.1f}px  "
            f"p95={s['p95_jump']:>6.1f}px  warn={s['n_warn']:>2d}  "
            f"fail={s['n_fail']:>2d}  verdict={s['verdict']}"
        )

    # --- Top offenders summary ---
    lines.append("")
    lines.append("=== Worst frame-to-frame jumps anywhere in the file ===")
    all_jumps_rows = []
    for tid, sub in df.groupby("track_id"):
        jumps = consecutive_jumps(sub)
        consec = jumps[jumps["consecutive"]]
        for _, row in consec.iterrows():
            if row["jump"] >= JUMP_WARN_PX:
                all_jumps_rows.append(dict(
                    track_id=int(tid),
                    frame=int(row["frame"]),
                    jump_px=round(float(row["jump"]), 1),
                    dx=round(float(row["dx"]), 1),
                    dy=round(float(row["dy"]), 1),
                ))
    if not all_jumps_rows:
        lines.append("  (no jumps >= warn threshold anywhere)")
    else:
        worst = sorted(all_jumps_rows, key=lambda r: -r["jump_px"])[:10]
        for r in worst:
            lines.append(
                f"  track={r['track_id']:>3d}  frame={r['frame']:>4d}  "
                f"jump={r['jump_px']:>6.1f}px  "
                f"(dx={r['dx']:>+6.1f}, dy={r['dy']:>+6.1f})"
            )

    text = "\n".join(lines)
    out_path.write_text(text + "\n")
    print(text)
    print(f"\n[sanity] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
