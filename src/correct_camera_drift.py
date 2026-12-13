"""Correct camera pan/zoom drift so stationary players sit still on the map.

The homography was calibrated on ONE reference frame, but the broadcast
camera pans, tilts, and zooms throughout the clip. The same real-world
spot on the floor lands at different pixel positions in different frames.
Without compensation, a stationary player appears to slide across the
court diagram whenever the camera moves.

This script computes an affine warp between each frame and the reference
frame using ORB feature matching + RANSAC, then applies the warp to
detection pixel positions before re-projecting them to court coordinates
via the saved homography. The result: a stationary player stays put on
the map regardless of camera motion.

Runs on the RAW parquet from track_transform.py (before merging /
interpolation / smoothing). Downstream steps then operate on
drift-corrected positions.

Usage:
    python src/correct_camera_drift.py \\
        --clip data/clips/test_clip.mp4 \\
        --parquet data/parquet/test_clip_trackingNEW1.parquet \\
        --out data/parquet/test_clip_corrected.parquet
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def compute_warp(
    ref_gray: np.ndarray,
    cur_gray: np.ndarray,
    orb: cv2.ORB,
    matcher: cv2.BFMatcher,
    ref_mask: np.ndarray | None = None,
    cur_mask: np.ndarray | None = None,
) -> np.ndarray | None:
    """Return a 3x3 projective homography H such that
    H @ [px_cur, py_cur, 1].T ≈ [px_ref, py_ref, 1].T (after divide).

    Projective (not affine) so it captures perspective changes from
    camera tilt / pan-around-pivot — the main mode of NBA broadcast
    camera motion. Affine can only model translation + rotation +
    uniform scale, which is why drift persisted with the previous
    version.

    ``ref_mask`` and ``cur_mask`` restrict ORB to specific regions.
    They differ per frame because different players occupy different
    areas — we mask each frame's own players.
    """
    kp1, des1 = orb.detectAndCompute(ref_gray, ref_mask)
    kp2, des2 = orb.detectAndCompute(cur_gray, cur_mask)
    if des1 is None or des2 is None or len(des1) < 10 or len(des2) < 10:
        return None

    matches = matcher.match(des1, des2)
    if len(matches) < 20:
        # Homography needs 4 points minimum but is more stable with more.
        return None
    matches = sorted(matches, key=lambda m: m.distance)[:400]

    # src = current-frame keypoints; dst = reference-frame keypoints.
    src_pts = np.float32(
        [kp2[m.trainIdx].pt for m in matches]
    ).reshape(-1, 1, 2)
    dst_pts = np.float32(
        [kp1[m.queryIdx].pt for m in matches]
    ).reshape(-1, 1, 2)

    H_cam, _mask = cv2.findHomography(
        src_pts, dst_pts,
        method=cv2.RANSAC, ransacReprojThreshold=3.0,
    )
    if H_cam is None:
        return None
    return H_cam.astype(np.float32)


def build_feature_mask(shape: tuple[int, int], top_frac: float) -> np.ndarray:
    """Return an 8-bit mask that excludes the top `top_frac` of the
    image. Used to hide the far crowd / scoreboard when computing
    inter-frame camera warps, since those regions move for reasons
    other than camera motion (fans standing, animated ads, etc.).
    """
    h, w = shape
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[int(h * top_frac):, :] = 255
    return mask


def zero_player_bboxes(
    mask: np.ndarray,
    detections: pd.DataFrame,
    half_width: int = 60,
    height: int = 220,
    extra_below: int = 20,
) -> None:
    """Zero out heuristic bboxes around each player's foot position
    (mutates mask in place).

    We don't have exact bboxes in the parquet, only foot positions
    (pixel_x, pixel_y at the bottom-center of each bbox). Approximate
    the player as a rectangle 120 px wide (2 * half_width) and 220 px
    tall (typical for NBA broadcast at 1080p) extending upward from
    the foot, plus 20 px below to catch shadows. This is generous on
    purpose — over-masking players costs a few extra background
    features but under-masking costs bad matches.
    """
    h_img, w_img = mask.shape
    for _, row in detections.iterrows():
        fx = int(row["pixel_x"])
        fy = int(row["pixel_y"])
        x1 = max(0, fx - half_width)
        x2 = min(w_img, fx + half_width)
        y1 = max(0, fy - height)
        y2 = min(h_img, fy + extra_below)
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 0


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--clip", required=True)
    p.add_argument("--parquet", required=True)
    p.add_argument("--homography", default="models/homography_frame1.npy")
    p.add_argument("--out", required=True)
    p.add_argument(
        "--reference-frame", type=int, default=0,
        help="Frame the homography was calibrated on (default 0)",
    )
    p.add_argument(
        "--n-features", type=int, default=2000,
        help="Number of ORB features to detect per frame (default 2000; "
             "higher = more robust warp but slower)",
    )
    p.add_argument(
        "--mask-top-frac", type=float, default=0.25,
        help="Exclude the top this fraction of the frame from feature "
             "detection (removes crowd / scoreboard which move "
             "independently of the camera). Default 0.25 = top quarter.",
    )
    p.add_argument(
        "--no-mask-players", action="store_true",
        help="Disable heuristic player-region masking (default is ON). "
             "Player regions are masked because their motion is not "
             "camera motion and biases the RANSAC estimate.",
    )
    return p.parse_args(argv)


def main(argv):
    args = parse_args(argv)
    for path in (args.clip, args.parquet, args.homography):
        if not Path(path).exists():
            print(f"not found: {path}", file=sys.stderr)
            return 2

    H = np.load(args.homography)
    df = pd.read_parquet(args.parquet)
    print(f"[cmc] {len(df)} rows, {df['track_id'].nunique()} tracks")

    cap = cv2.VideoCapture(args.clip)
    if not cap.isOpened():
        print(f"could not open clip: {args.clip}", file=sys.stderr)
        return 2
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    cap.set(cv2.CAP_PROP_POS_FRAMES, args.reference_frame)
    ret, ref_frame = cap.read()
    if not ret:
        print(f"could not read reference frame {args.reference_frame}",
              file=sys.stderr)
        return 2
    ref_gray = cv2.cvtColor(ref_frame, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(nfeatures=args.n_features)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    # Base mask hides the crowd. Per-frame masks additionally hide
    # detected players (they're not camera motion, so their features
    # bias the warp).
    base_mask = build_feature_mask(ref_gray.shape, args.mask_top_frac)
    mask_players = not args.no_mask_players
    print(f"[cmc] feature mask: hiding top {args.mask_top_frac:.0%} "
          f"of the frame" + (" + player bboxes" if mask_players else ""))

    # Pre-build the reference frame's mask (won't change per iteration).
    ref_mask = base_mask.copy()
    if mask_players:
        ref_dets = df[df["frame"] == args.reference_frame]
        zero_player_bboxes(ref_mask, ref_dets)

    # Group detections by frame once for O(1) per-frame lookup.
    dets_by_frame: dict[int, pd.DataFrame] = {
        int(f): g for f, g in df.groupby("frame")
    }

    print(f"[cmc] computing per-frame projective warps against "
          f"frame {args.reference_frame}")
    warps: dict[int, np.ndarray] = {
        args.reference_frame: np.eye(3, dtype=np.float32),
    }
    n_failed = 0

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx != args.reference_frame:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            cur_mask = base_mask.copy()
            if mask_players:
                cur_dets = dets_by_frame.get(frame_idx)
                if cur_dets is not None and len(cur_dets) > 0:
                    zero_player_bboxes(cur_mask, cur_dets)
            warp = compute_warp(
                ref_gray, gray, orb, matcher, ref_mask, cur_mask,
            )
            if warp is None:
                warp = np.eye(3, dtype=np.float32)
                n_failed += 1
            warps[frame_idx] = warp
        frame_idx += 1
        if frame_idx % 60 == 0:
            print(f"[cmc]   processed {frame_idx}/{total}")
    cap.release()
    print(f"[cmc] finished computing warps. {n_failed} frames "
          f"fell back to identity (no correction for those)")

    # Apply each row's warp to its pixel position, then re-project.
    print(f"[cmc] applying corrections to {len(df)} rows")
    frames = df["frame"].to_numpy(dtype=int)
    pxs = df["pixel_x"].to_numpy(dtype=np.float32)
    pys = df["pixel_y"].to_numpy(dtype=np.float32)

    corrected_px = np.empty_like(pxs)
    corrected_py = np.empty_like(pys)
    court_x = np.empty(len(df), dtype=np.float32)
    court_y = np.empty(len(df), dtype=np.float32)

    identity_3x3 = np.eye(3, dtype=np.float32)
    for i in range(len(df)):
        f = int(frames[i])
        w = warps.get(f, identity_3x3)
        # Apply 3x3 projective: [x', y', s] = H @ [x, y, 1], then divide.
        x, y = float(pxs[i]), float(pys[i])
        pt = np.array([[[x, y]]], dtype=np.float32)
        cp = cv2.perspectiveTransform(pt, w)[0][0]
        cpx, cpy = float(cp[0]), float(cp[1])
        corrected_px[i] = cpx
        corrected_py[i] = cpy
        # Project the corrected pixel to court coords
        cc = cv2.perspectiveTransform(
            np.array([[[cpx, cpy]]], dtype=np.float32), H,
        )[0][0]
        court_x[i] = float(cc[0])
        court_y[i] = float(cc[1])

    df["pixel_x"] = corrected_px
    df["pixel_y"] = corrected_py
    df["court_x"] = court_x
    df["court_y"] = court_y
    df["on_court"] = (
        (df["court_x"] >= 0) & (df["court_x"] <= 50)
        & (df["court_y"] >= 0) & (df["court_y"] <= 47)
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"[cmc] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
