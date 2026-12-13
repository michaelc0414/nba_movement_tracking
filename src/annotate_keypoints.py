"""Interactive homography calibration.

Click each court feature when prompted. The script associates each
click with a known court coordinate (in feet, NBA half-court convention:
court_x in 0-50, court_y in 0-47 from baseline). After all clicks,
fits a homography and saves it.

Keys:
    left-click  log a click for the currently-prompted feature
    s           skip the current feature (not visible in this frame)
    z           undo the last click
    q           finish and compute homography

Usage:
    python src/annotate_keypoints.py --frame data/frames/frame_1_test.png
"""
import argparse
from pathlib import Path
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np


# Court feature catalog: each tuple is ((court_x, court_y), description).
# Convention: x = width (0 = left sideline, 50 = right sideline)
#             y = length (0 = baseline, 47 = half-court line)
# The previous calibration used only the first 6 of these. The corner-3
# and arc-top features that follow are what make the homography
# generalize beyond the lane area.
FEATURES = [
    ((17, 19),  "Top-left paint corner (left lane line meets FT line)"),
    ((33, 19),  "Top-right paint corner (right lane line meets FT line)"),
    ((17, 0),   "Bottom-left paint corner (left lane line meets baseline)"),
    ((33, 0),   "Bottom-right paint corner (right lane line meets baseline)"),
    ((0, 0),    "Left baseline corner (baseline meets left sideline)"),
    ((50, 0),   "Right baseline corner (baseline meets right sideline)"),
    ((3, 0),    "Left corner-3 baseline mark (where corner-3 vertical meets baseline)"),
    ((47, 0),   "Right corner-3 baseline mark"),
    ((3, 14),   "Left corner-3 top (where corner-3 vertical line meets the arc)"),
    ((47, 14),  "Right corner-3 top"),
    ((25, 19),  "Center of free throw line"),
    ((25, 29),  "Top of 3-point arc (the highest point of the arc, on the center line)"),
    # Half-court features — only useful if visible in your reference frame.
    # These are the FARTHEST anchors from the baseline along the sidelines,
    # which is what locks the homography down for the foreground area.
    # Press 's' to skip any that aren't visible.
    ((0, 47),   "Left half-court corner (where half-court line meets left sideline)"),
    ((50, 47),  "Right half-court corner (where half-court line meets right sideline)"),
    ((25, 47),  "Center of half-court line"),
]


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--frame", default="data/frames/frame_1_test.png",
        help="Path to a reference frame image (e.g. a .png saved from the clip)",
    )
    p.add_argument(
        "--out", default="models/homography_frame1.npy",
        help="Where to save the fitted homography",
    )
    return p.parse_args(argv)


def main(argv):
    args = parse_args(argv)
    if not Path(args.frame).exists():
        print(f"frame not found: {args.frame}", file=sys.stderr)
        return 2

    # Use cv2 to load (works without GUI), then convert BGR->RGB for
    # matplotlib display. matplotlib uses tkinter on Windows by default,
    # which works regardless of how opencv was compiled.
    img_bgr = cv2.imread(args.frame)
    if img_bgr is None:
        print(f"could not read image: {args.frame}", file=sys.stderr)
        return 2
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    clicks: list[tuple[int, int] | None] = []
    idx = [0]  # mutable holder so callbacks can read/write it
    marker_artists: list = []  # so we can remove markers on undo

    fig, ax = plt.subplots(figsize=(14, 9))
    ax.imshow(img_rgb)
    ax.set_xticks([])
    ax.set_yticks([])
    # Reserve room at the top so suptitle is always visible
    fig.subplots_adjust(top=0.88)

    last_prompt = [""]  # remember what was last announced to avoid spam

    def update_title():
        if idx[0] < len(FEATURES):
            court, desc = FEATURES[idx[0]]
            prompt = f"[{idx[0]+1}/{len(FEATURES)}] court {court}: {desc}"
            fig.suptitle(
                prompt + "\nleft-click=log    s=skip    z=undo    q=finish",
                fontsize=12, y=0.97,
            )
            if prompt != last_prompt[0]:
                print(f">>> CLICK: {prompt}")
                last_prompt[0] = prompt
        else:
            fig.suptitle(
                "All features done. Press 'q' or close the window to finish.",
                fontsize=12, y=0.97,
            )
            if last_prompt[0] != "done":
                print(">>> All features done. Press 'q' or close the window.")
                last_prompt[0] = "done"
        fig.canvas.draw_idle()

    def on_click(event):
        if event.button != 1 or event.inaxes is not ax:
            return
        if event.xdata is None or event.ydata is None:
            return
        if idx[0] >= len(FEATURES):
            return
        x, y = int(event.xdata), int(event.ydata)
        clicks.append((x, y))
        court, _ = FEATURES[idx[0]]
        print(f"  [{idx[0]+1}] pixel ({x}, {y}) -> court {court}")
        # Draw the marker and keep handles so we can remove on undo
        dot, = ax.plot(x, y, "o", color="red", markersize=8)
        txt = ax.text(
            x + 8, y, f"{idx[0]+1}", color="red",
            fontsize=9, weight="bold",
        )
        marker_artists.append((dot, txt))
        idx[0] += 1
        update_title()

    def on_key(event):
        if event.key == "q":
            plt.close(fig)
        elif event.key == "s" and idx[0] < len(FEATURES):
            court, desc = FEATURES[idx[0]]
            print(f"  [{idx[0]+1}] SKIPPED ({desc})")
            clicks.append(None)
            marker_artists.append(None)  # placeholder for index alignment
            idx[0] += 1
            update_title()
        elif event.key == "z" and clicks:
            removed = clicks.pop()
            artist = marker_artists.pop()
            if artist is not None:
                dot, txt = artist
                dot.remove()
                txt.remove()
            idx[0] -= 1
            print(f"  undone (was {removed})")
            update_title()

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)

    print(f"calibrating against {args.frame}")
    print(f"will prompt for up to {len(FEATURES)} court features in sequence")
    print("a matplotlib window will open; click each feature when prompted")

    update_title()
    plt.show()  # blocks until window closed or 'q' pressed

    # Build the (pixel, court) pairs from non-skipped clicks
    pixel_pts: list[tuple[int, int]] = []
    court_pts: list[tuple[float, float]] = []
    for i, click in enumerate(clicks):
        if click is None:
            continue
        pixel_pts.append(click)
        court_pts.append(FEATURES[i][0])

    print(f"\ncollected {len(pixel_pts)} usable points")
    if len(pixel_pts) < 4:
        print("need at least 4 points to fit a homography", file=sys.stderr)
        return 2

    pixel_arr = np.array(pixel_pts, dtype=np.float32)
    court_arr = np.array(court_pts, dtype=np.float32)

    H, mask = cv2.findHomography(pixel_arr, court_arr, cv2.RANSAC, 5.0)
    n_in = int(mask.sum())
    print(f"homography fit: inliers={n_in}/{len(pixel_pts)}")

    # Verification: project each input pixel back and compare to court
    print("\nverification (pixel -> projected vs expected, error in ft):")
    print(f"  {'idx':<4}{'pixel':<14}{'expected':<14}{'projected':<18}{'err'}")
    print("  " + "-" * 55)
    errors = []
    for i, (px, ct) in enumerate(zip(pixel_pts, court_pts)):
        pt = np.array([[[float(px[0]), float(px[1])]]], dtype=np.float32)
        proj = cv2.perspectiveTransform(pt, H)[0][0]
        err = float(np.hypot(proj[0] - ct[0], proj[1] - ct[1]))
        errors.append(err)
        print(
            f"  {i+1:<4}{str(px):<14}{str(ct):<14}"
            f"({proj[0]:6.2f},{proj[1]:6.2f})    {err:.2f}"
        )
    print(f"\nmean error: {np.mean(errors):.2f} ft   "
          f"max: {np.max(errors):.2f} ft")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, H)
    print(f"\nsaved homography to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))