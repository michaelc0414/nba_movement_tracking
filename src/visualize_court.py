"""Render side-by-side animated video with a half-court diagram on the right.

Court drawing comes from mplbasketball (verified NBA geometry). Player
dots are projected from pixel space to court space via the saved
homography, then plotted on the court.

Coordinate convention (matters for plotting):
    Our homography produces (court_x, court_y) where
        court_x = WIDTH  (0..50 ft, sideline to sideline)
        court_y = LENGTH (0..47 ft, baseline to half-court line)
    mplbasketball's "bottom-left" + "hl" orientation has
        x = LENGTH  (0..47)
        y = WIDTH   (0..50)
    So when we scatter, we plot (court_y, court_x) — a SWAP.
    Without the swap, every point lands rotated 90 degrees.

Usage:
    python src/visualize_court.py \\
        --annotated data/clips/test_clip_transformedNEW1.mp4 \\
        --parquet data/parquet/test_clip_trackingNEW1.parquet \\
        --out data/court_viz/test_clip_combined.mp4
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")  # non-interactive backend (no GUI needed)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from mplbasketball import Court
except ImportError:
    print(
        "mplbasketball is required. Install it with:\n"
        "    pip install mplbasketball",
        file=sys.stderr,
    )
    raise


OUT_HEIGHT = 540        # video + court diagram share this pixel height
COURT_FIG_DPI = 100
COURT_DIAGRAM_W = 600   # pixel width of the court diagram


def project_pixel(px: float, py: float, H: np.ndarray) -> tuple[float, float]:
    """Apply the homography to (pixel_x, pixel_y) → (court_x, court_y).

    Same math as track_transform.py — keep it identical so the visualizer
    can never disagree with the tracker.
    """
    pt = np.array([[[float(px), float(py)]]], dtype=np.float32)
    out = cv2.perspectiveTransform(pt, H)[0][0]
    return float(out[0]), float(out[1])


def color_for_track(track_id: int) -> tuple[float, float, float]:
    """Deterministic distinct RGB-in-[0,1] color for a given track id."""
    rng = np.random.default_rng(int(track_id))
    return tuple(float(c) for c in rng.uniform(0.2, 0.9, size=3))


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--annotated", required=True,
                   help="Annotated mp4 from track_transform.py (left side)")
    p.add_argument("--parquet", required=True,
                   help="Parquet with frame, track_id, pixel_x, pixel_y")
    p.add_argument("--homography", default="models/homography_frame1.npy",
                   help="Saved homography .npy from annotate_keypoints.py")
    p.add_argument("--out", required=True, help="Output mp4 path")
    return p.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    for path in (args.annotated, args.parquet, args.homography):
        if not Path(path).exists():
            print(f"not found: {path}", file=sys.stderr)
            return 2

    print(f"[viz] loading homography: {args.homography}")
    H = np.load(args.homography)

    print(f"[viz] loading parquet: {args.parquet}")
    df = pd.read_parquet(args.parquet)
    print(
        f"[viz] {len(df)} rows  tracks={df['track_id'].nunique()}  "
        f"frames {df['frame'].min()}-{df['frame'].max()}"
    )

    # Diagnostic: project the first frame's foot-pixels and print the
    # resulting court coords. If these numbers don't match where the
    # players actually are on the floor, the *calibration* is wrong and
    # no drawing change will fix the visualization.
    f0 = int(df["frame"].min())
    first_df = df[df["frame"] == f0]
    print(f"\n[viz] frame {f0} projections (homography output, ft):")
    print(f"  {'track':<7}{'pixel (x, y)':<18}"
          f"{'court_x':>9}{'court_y':>9}   {'interpretation'}")
    for _, r in first_df.iterrows():
        cx, cy = project_pixel(r["pixel_x"], r["pixel_y"], H)
        px_str = f"({int(r['pixel_x'])}, {int(r['pixel_y'])})"
        print(f"  {int(r['track_id']):<7}{px_str:<18}"
              f"{cx:>9.1f}{cy:>9.1f}   width={cx:.1f}, length={cy:.1f}")
    print()

    by_frame: dict[int, pd.DataFrame] = {
        int(f): g for f, g in df.groupby("frame")
    }

    cap = cv2.VideoCapture(args.annotated)
    if not cap.isOpened():
        print(f"could not open: {args.annotated}", file=sys.stderr)
        return 2
    fps = cap.get(cv2.CAP_PROP_FPS)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_out_w = int(src_w * OUT_HEIGHT / src_h)

    # Draw the court ONCE; for each frame just update the scatter/labels.
    fig = plt.figure(
        figsize=(COURT_DIAGRAM_W / COURT_FIG_DPI, OUT_HEIGHT / COURT_FIG_DPI),
        dpi=COURT_FIG_DPI,
    )
    ax = fig.add_subplot(111)
    court = Court(court_type="nba", origin="bottom-left", units="ft")
    court.draw(ax=ax, orientation="hl")
    # Generous margin so off-court projections are still visible.
    ax.set_xlim(-10, 57)   # length axis (mplbasketball x = our court_y)
    ax.set_ylim(-8, 58)    # width axis  (mplbasketball y = our court_x)
    ax.set_aspect("equal")
    ax.set_xlabel("length, ft (0 = baseline)")
    ax.set_ylabel("width, ft (0..50 = sideline to sideline)")
    fig.subplots_adjust(left=0.10, right=0.97, top=0.92, bottom=0.10)

    combined_w = video_out_w + COURT_DIAGRAM_W
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps,
                             (combined_w, OUT_HEIGHT))
    if not writer.isOpened():
        print(f"could not open writer: {out_path}", file=sys.stderr)
        return 2

    print(f"[viz] writing {out_path}  "
          f"({combined_w}x{OUT_HEIGHT} @ {fps:.2f}fps, {total} frames)")

    # Per-frame artists we add and then remove next frame.
    dynamic: list = []

    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            video_resized = cv2.resize(frame, (video_out_w, OUT_HEIGHT))

            for art in dynamic:
                try:
                    art.remove()
                except Exception:
                    pass
            dynamic.clear()

            frame_df = by_frame.get(frame_idx)
            n_tracks = len(frame_df) if frame_df is not None else 0
            title = ax.set_title(
                f"frame {frame_idx}   tracks {n_tracks}", fontsize=11,
            )
            dynamic.append(title)

            if frame_df is not None and n_tracks > 0:
                xs, ys, colors, labels = [], [], [], []
                for _, r in frame_df.iterrows():
                    try:
                        px, py = float(r["pixel_x"]), float(r["pixel_y"])
                    except (TypeError, ValueError):
                        continue
                    cx, cy = project_pixel(px, py, H)
                    # SWAP: mpl x = length = our court_y;
                    #       mpl y = width  = our court_x
                    xs.append(cy)
                    ys.append(cx)
                    colors.append(color_for_track(int(r["track_id"])))
                    labels.append(str(int(r["track_id"])))
                sc = ax.scatter(xs, ys, c=colors, s=140,
                                edgecolors="black", linewidths=1.0,
                                zorder=10)
                dynamic.append(sc)
                for x, y, lbl in zip(xs, ys, labels):
                    t = ax.text(x + 0.7, y + 0.5, lbl,
                                fontsize=9, fontweight="bold",
                                color="black", zorder=11)
                    dynamic.append(t)

            fig.canvas.draw()
            mpl_rgba = np.asarray(fig.canvas.buffer_rgba())
            mpl_bgr = cv2.cvtColor(mpl_rgba, cv2.COLOR_RGBA2BGR)
            if (mpl_bgr.shape[0] != OUT_HEIGHT or
                    mpl_bgr.shape[1] != COURT_DIAGRAM_W):
                mpl_bgr = cv2.resize(mpl_bgr, (COURT_DIAGRAM_W, OUT_HEIGHT))

            combined = np.hstack([video_resized, mpl_bgr])
            writer.write(combined)

            frame_idx += 1
            if frame_idx % 30 == 0:
                print(f"[viz]   processed {frame_idx}/{total}")
    finally:
        cap.release()
        writer.release()
        plt.close(fig)

    print(f"[viz] done. wrote {frame_idx} frames to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
