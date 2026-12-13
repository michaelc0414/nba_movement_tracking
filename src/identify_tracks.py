"""Assign jersey-number identities to BotSort tracks and merge same-jersey fragments.

Pipeline:
  1. For each track in a BotSort tracks parquet, run OCR on sampled
     frames until we either have a confident label or run out of frames.
  2. Apply moderate thresholds: a track is labeled if it has >=2 reads,
     >=70% agreement on the modal number, and mean confidence > 0.5.
     Otherwise the track is "unknown". If 2+ different numbers each get
     >=2 reads, the track is "split" (a useful tracker-quality signal).
  3. Tracks with the same jersey label get a shared merged_id, so a
     player's fragmented BotSort tracks collapse to one identity.

Reuses any prior OCR work via --reads-csv (the output of
diagnose_jersey_ocr.py). Only new frames get OCR'd.

Writes:
  data/identified/<clip_stem>/tracks_identified.parquet
      Original BotSort rows + player_jersey, merged_id, identity_status.
  data/identified/<clip_stem>/identity_summary.txt
      Human-readable per-track + post-merge summary.
  data/identified/<clip_stem>/ocr_reads.csv
      All OCR reads used (including reused from --reads-csv).

Usage:
    python src/identify_tracks.py \\
        --clip data/clips/test_clip.mp4 \\
        --parquet data/bakeoff/20260524-194826/tracks_botsort_test_clip.parquet \\
        --reads-csv data/ocr_diagnostic/test_clip/ocr_reads.csv
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# Reuse the OCR primitives from the diagnostic so we crop/read jerseys
# identically. Keeping a single source of truth for jersey OCR.
from diagnose_jersey_ocr import read_jersey


# Labeling thresholds for the moderate setting.
MIN_READS = 2
MIN_AGREEMENT = 0.70
MIN_MEAN_CONF = 0.50
# A track is "split" if 2+ distinct numbers each have at least this
# many high-confidence reads. Tunable; 2 is the most permissive useful
# value.
SPLIT_THRESHOLD = 2
SPLIT_CONF_FLOOR = 0.50

# Adaptive sampling: stop OCR'ing a track when we have at least this
# many high-confidence reads agreeing on a single number. Caps OCR work.
ENOUGH_READS = 5

# Cap total OCR samples per track so we don't blow runtime on tracks
# where OCR is always failing.
MAX_OCR_SAMPLES_PER_TRACK = 30


@dataclass
class TrackLabel:
    """Output of the voting layer for one track."""
    track_id: int
    jersey: str          # "" if unknown
    status: str          # "labeled" | "unknown" | "split"
    n_reads: int
    agreement: float
    mean_conf: float
    second_jersey: str   # for split tracks; "" otherwise


def evenly_spaced_frames(track_df: pd.DataFrame, n: int) -> list[int]:
    """Pick n evenly-spaced frame indices from a single-track df."""
    frames = sorted(track_df["frame"].unique().tolist())
    if len(frames) <= n:
        return frames
    idx = np.linspace(0, len(frames) - 1, n).astype(int)
    return [frames[i] for i in idx]


def label_from_reads(
    track_id: int, reads: list[tuple[str, float]],
) -> TrackLabel:
    """Apply the moderate thresholds + split detection to a list of
    (text, confidence) pairs. Reads with empty text are dropped first."""
    nonempty = [(t, c) for t, c in reads if t]
    n_reads = len(nonempty)

    if n_reads < MIN_READS:
        return TrackLabel(
            track_id=track_id, jersey="", status="unknown",
            n_reads=n_reads, agreement=0.0, mean_conf=0.0,
            second_jersey="",
        )

    # Split detection: 2+ distinct numbers each with SPLIT_THRESHOLD+
    # high-confidence reads.
    high_conf = [(t, c) for t, c in nonempty if c >= SPLIT_CONF_FLOOR]
    counts = Counter(t for t, _ in high_conf)
    big_groups = [n for n, count in counts.items() if count >= SPLIT_THRESHOLD]

    if len(big_groups) >= 2:
        # Pick the two biggest as primary / secondary
        ordered = counts.most_common()
        primary = ordered[0][0]
        secondary = ordered[1][0]
        # Compute fields on the primary group for consistency
        primary_reads = [(t, c) for t, c in nonempty if t == primary]
        agreement = len(primary_reads) / n_reads
        mean_conf = float(np.mean([c for _, c in primary_reads]))
        return TrackLabel(
            track_id=track_id, jersey=primary, status="split",
            n_reads=n_reads, agreement=round(agreement, 3),
            mean_conf=round(mean_conf, 3), second_jersey=secondary,
        )

    # Normal path: dominant label wins if it clears thresholds.
    all_counts = Counter(t for t, _ in nonempty)
    top_text, top_count = all_counts.most_common(1)[0]
    agreement = top_count / n_reads
    top_confs = [c for t, c in nonempty if t == top_text]
    mean_conf = float(np.mean(top_confs))

    if (
        agreement >= MIN_AGREEMENT
        and mean_conf >= MIN_MEAN_CONF
    ):
        return TrackLabel(
            track_id=track_id, jersey=top_text, status="labeled",
            n_reads=n_reads, agreement=round(agreement, 3),
            mean_conf=round(mean_conf, 3), second_jersey="",
        )

    return TrackLabel(
        track_id=track_id, jersey="", status="unknown",
        n_reads=n_reads, agreement=round(agreement, 3),
        mean_conf=round(mean_conf, 3), second_jersey="",
    )


def collect_crops(
    clip_path: Path,
    needs: dict[int, list[tuple[int, tuple[int, int, int, int]]]],
) -> dict[tuple[int, int], np.ndarray]:
    """Walk the video once and collect every (track, frame) crop we
    need for OCR. ``needs[frame_idx]`` is a list of (track_id, box)."""
    crops: dict[tuple[int, int], np.ndarray] = {}
    cap = cv2.VideoCapture(str(clip_path))
    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx in needs:
                for tid, (x1, y1, x2, y2) in needs[frame_idx]:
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
    return crops


def merge_by_jersey(labels: list[TrackLabel]) -> dict[int, int]:
    """Return a track_id -> merged_id map. Tracks labeled with the same
    jersey number share a merged_id (the smallest track_id among them).
    Unknown and split tracks keep their original track_id.
    """
    by_jersey: dict[str, list[int]] = {}
    for lbl in labels:
        if lbl.status == "labeled" and lbl.jersey:
            by_jersey.setdefault(lbl.jersey, []).append(lbl.track_id)

    merged: dict[int, int] = {}
    for lbl in labels:
        # Default: keep your own id
        merged[lbl.track_id] = lbl.track_id
    for jersey, tids in by_jersey.items():
        canonical = min(tids)
        for tid in tids:
            merged[tid] = canonical
    return merged


def load_prior_reads(path: Path | None) -> dict[int, list[tuple[int, str, float]]]:
    """Read a prior OCR reads CSV (track_id, frame, ocr_text, ocr_conf).
    Returns track_id -> [(frame, text, conf)].

    Important: ocr_text must be read as string. Pandas infers it as
    numeric when all values are digits, which turns "41" into "41.0"
    and silently breaks downstream string equality (e.g., the merger
    can't combine a track that read "41" fresh with a track that read
    "41.0" from prior CSV).
    """
    out: dict[int, list[tuple[int, str, float]]] = {}
    if path is None or not path.exists():
        return out
    df = pd.read_csv(path, dtype={"ocr_text": str})
    for tid, sub in df.groupby("track_id"):
        rows = []
        for _, row in sub.iterrows():
            raw = row.get("ocr_text", "")
            if pd.isna(raw):
                text = ""
            else:
                text = str(raw).strip()
                # Belt-and-suspenders: strip a stray ".0" if pandas
                # inferred numeric despite the dtype hint (can happen
                # with older pandas + mixed null/numeric columns).
                if text.endswith(".0") and text[:-2].isdigit():
                    text = text[:-2]
            rows.append((int(row["frame"]), text, float(row["ocr_conf"])))
        out[int(tid)] = rows
    return out


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--clip", required=True)
    p.add_argument("--parquet", required=True,
                   help="BotSort tracks parquet from the bakeoff")
    p.add_argument("--reads-csv", default=None,
                   help="Optional: prior OCR reads to reuse")
    p.add_argument("--out-root", default="data/identified")
    p.add_argument(
        "--min-track-len", type=int, default=10,
        help="Skip very short tracks entirely; they rarely produce "
             "enough OCR reads to be useful.",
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

    print(f"[identify] loading {parquet_path}")
    df = pd.read_parquet(parquet_path)
    print(f"[identify] {len(df)} rows, {df['track_id'].nunique()} unique tracks")

    # Skip tracks too short to bother with
    durations = df.groupby("track_id")["frame"].agg(
        lambda s: s.max() - s.min() + 1
    )
    long_enough_ids = durations[durations >= args.min_track_len].index.tolist()
    print(
        f"[identify] {len(long_enough_ids)} tracks >= {args.min_track_len} frames "
        f"(skipping {df['track_id'].nunique() - len(long_enough_ids)})"
    )

    # Reuse any prior reads
    reads_path = Path(args.reads_csv) if args.reads_csv else None
    prior_reads = load_prior_reads(reads_path)
    if prior_reads:
        print(f"[identify] reusing OCR reads from {reads_path} for "
              f"{len(prior_reads)} tracks")

    # Decide which frames we still need to OCR. For each track, we want
    # up to MAX_OCR_SAMPLES_PER_TRACK evenly-spaced frames, minus what
    # we already have. The voting routine adaptively stops, but we
    # collect the crops up front.
    needs: dict[int, list[tuple[int, tuple[int, int, int, int]]]] = {}
    for tid in long_enough_ids:
        track_df = df[df["track_id"] == tid]
        already = {f for f, _, _ in prior_reads.get(tid, [])}
        candidates = evenly_spaced_frames(track_df, MAX_OCR_SAMPLES_PER_TRACK)
        for f in candidates:
            if f in already:
                continue
            row = track_df[track_df["frame"] == f].iloc[0]
            box = (int(row["x1"]), int(row["y1"]),
                   int(row["x2"]), int(row["y2"]))
            needs.setdefault(f, []).append((tid, box))

    n_new = sum(len(v) for v in needs.values())
    print(f"[identify] need {n_new} new crops")

    crops: dict[tuple[int, int], np.ndarray] = {}
    if n_new > 0:
        print("[identify] walking clip to collect crops...")
        crops = collect_crops(clip_path, needs)

    # Initialize OCR lazily; skip entirely if no new crops.
    reader = None
    if n_new > 0:
        print("[identify] initializing EasyOCR...")
        import easyocr
        reader = easyocr.Reader(["en"], gpu=True, verbose=False)

    # For each track, combine prior reads + new reads with adaptive
    # stopping, then label.
    labels: list[TrackLabel] = []
    all_reads_rows: list[dict] = []
    for tid in long_enough_ids:
        track_reads: list[tuple[str, float]] = []
        # Prior reads first
        for f, text, conf in prior_reads.get(tid, []):
            track_reads.append((text, conf))
            all_reads_rows.append(dict(
                track_id=tid, frame=f, ocr_text=text,
                ocr_conf=round(conf, 3), source="prior",
            ))
        # New reads (adaptive: stop once we've got enough agreement)
        track_df = df[df["track_id"] == tid]
        candidate_frames = evenly_spaced_frames(
            track_df, MAX_OCR_SAMPLES_PER_TRACK,
        )
        for f in candidate_frames:
            # Check adaptive stop condition
            high_conf = [(t, c) for t, c in track_reads
                         if t and c >= SPLIT_CONF_FLOOR]
            if high_conf:
                counts = Counter(t for t, _ in high_conf)
                if counts.most_common(1)[0][1] >= ENOUGH_READS:
                    break
            # Skip frames we already have from prior reads
            if any(pf == f for pf, _, _ in prior_reads.get(tid, [])):
                continue
            crop = crops.get((tid, f))
            if crop is None or reader is None:
                continue
            text, conf, _ = read_jersey(reader, crop)
            track_reads.append((text, conf))
            all_reads_rows.append(dict(
                track_id=tid, frame=f, ocr_text=text,
                ocr_conf=round(conf, 3), source="new",
            ))

        lbl = label_from_reads(tid, track_reads)
        labels.append(lbl)
        print(
            f"[identify]   track {tid:>3d}: status={lbl.status:<8s}  "
            f"jersey='{lbl.jersey}'  n_reads={lbl.n_reads}  "
            f"agree={lbl.agreement:.0%}  conf={lbl.mean_conf:.2f}"
            + (f"  (split: also '{lbl.second_jersey}')" if lbl.status == "split" else "")
        )

    # Merge tracks with matching jersey labels
    merge_map = merge_by_jersey(labels)

    # Build the enriched parquet
    jersey_map = {lbl.track_id: lbl.jersey for lbl in labels}
    status_map = {lbl.track_id: lbl.status for lbl in labels}
    df_out = df.copy()
    df_out["player_jersey"] = df_out["track_id"].map(jersey_map).fillna("")
    df_out["identity_status"] = df_out["track_id"].map(status_map).fillna(
        "skipped"
    )
    df_out["merged_id"] = df_out["track_id"].map(merge_map).fillna(
        df_out["track_id"]
    ).astype(int)

    out_dir = Path(args.out_root) / clip_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    out_parquet = out_dir / "tracks_identified.parquet"
    df_out.to_parquet(out_parquet, index=False)

    # Per-track summary
    lines = ["per-track identity:\n"]
    for lbl in labels:
        merged_to = merge_map.get(lbl.track_id, lbl.track_id)
        merged_note = (
            f"  (merged into track {merged_to})"
            if merged_to != lbl.track_id else ""
        )
        lines.append(
            f"  track {lbl.track_id:>3d}: status={lbl.status:<8s}  "
            f"jersey='{lbl.jersey}'  agree={lbl.agreement:.0%}  "
            f"conf={lbl.mean_conf:.2f}{merged_note}"
            + (f"  split-with='{lbl.second_jersey}'" if lbl.status == "split" else "")
        )
    # Post-merge totals
    unique_merged = df_out["merged_id"].nunique()
    labeled = sum(1 for lbl in labels if lbl.status == "labeled")
    split = sum(1 for lbl in labels if lbl.status == "split")
    unknown = sum(1 for lbl in labels if lbl.status == "unknown")
    n_merges = sum(1 for lbl in labels
                   if merge_map.get(lbl.track_id, lbl.track_id) != lbl.track_id)
    lines.append("")
    lines.append("totals:")
    lines.append(f"  tracks inspected:        {len(labels)}")
    lines.append(f"  labeled:                 {labeled}")
    lines.append(f"  split (tracker issue):   {split}")
    lines.append(f"  unknown:                 {unknown}")
    lines.append(f"  fragments merged away:   {n_merges}")
    lines.append(f"  unique merged_ids:       {unique_merged} "
                 f"(was {df['track_id'].nunique()} before merge)")
    summary = "\n".join(lines)
    (out_dir / "identity_summary.txt").write_text(summary + "\n")
    print()
    print(summary)

    # All reads (prior + new) for downstream debugging
    pd.DataFrame(all_reads_rows).to_csv(
        out_dir / "ocr_reads.csv", index=False,
    )
    print(f"\n[identify] wrote {out_parquet}")
    print(f"[identify] wrote {out_dir / 'identity_summary.txt'}")
    print(f"[identify] wrote {out_dir / 'ocr_reads.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
