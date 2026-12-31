"""Calibrate a whole stretch of game video: one steady court fit per frame.

The court model's points shake a little from frame to frame, and it sometimes
loses the court for a moment. A real camera moves smoothly, so this fits every
frame of a shot together: stay close to the model's points, but don't let the
camera jerk around. Weak frames get help from the frames on either side.

Cuts are found first and never smoothed across. Frames that are too far from
any good fit are marked not ok instead of guessed.

Writes data/calibration/g<game>_s<segment>.parquet with one row per frame:
    frame, time_s, shot, ok, points, h00..h22
The h columns are the 3x3 matrix from court feet (width, length) to pixels.
points is how many landmarks back up the fit. Skip frames where ok is False.
To see the result drawn on the video, use court_check.py --video.

Usage:
    python scripts/court_track.py --video "<path to Segment 3.mp4>"
    python scripts/court_track.py --video "<path to Segment 3.mp4>" --start 60 --seconds 45
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.linalg import solveh_banded

sys.path.insert(0, str(Path(__file__).resolve().parent))
from court_camera import _apply, _first_aim, homographies  # noqa: E402

# How sharply the camera is expected to speed up or slow down: pan, tilt, roll
# (rad/s^2), log zoom (1/s^2). Tuned against motion measured from the video:
# 3x lower lags behind fast pans, 3x higher lets the shake back in.
ACCEL = np.array([0.15, 0.075, 0.015, 0.15])
OUTLIER_PX = 8.0      # points further off than this quickly stop counting
MAX_GAP_S = 1.0       # longest stretch without a good frame that gets filled in
GOOD_PX = 15.0        # a point this close to the fit supports it


def thumbnail(img: np.ndarray) -> np.ndarray:
    return cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA)


def find_cuts(thumbs: np.ndarray) -> np.ndarray:
    """Shot number for every frame, from small grayscale copies of the frames."""
    if len(thumbs) < 2:
        return np.zeros(len(thumbs), int)
    change = np.abs(np.diff(thumbs.astype(np.float32), axis=0)).mean((1, 2))
    around = np.array([np.median(change[max(i - 8, 0):i + 9]) for i in range(len(change))])
    cut = (change > 12.0) & (change > 4.0 * around)
    return np.concatenate([[0], np.cumsum(cut)])


def _start_poses(cam: np.ndarray, court: np.ndarray, xy: np.ndarray, use: np.ndarray,
                 fps: float, w: int, h: int) -> np.ndarray | None:
    """Rough aim for every frame: search about 6 frames a second, then fill in between."""
    has = np.flatnonzero(use.sum(1) >= 4)[::max(int(fps / 6), 1)]
    if len(has) == 0:
        return None
    aims = np.array([_first_aim(cam, (court[use[i]], xy[i][use[i]]), w, h) for i in has])
    steady = np.array([np.median(aims[max(k - 1, 0):k + 2], axis=0) for k in range(len(aims))])
    return np.stack([np.interp(np.arange(len(xy)), has, steady[:, j]) for j in range(4)], 1)


def _smooth_shot(cam: np.ndarray, court: np.ndarray, xy: np.ndarray, use: np.ndarray, fps: float,
                 w: int, h: int, accel: np.ndarray, iters: int = 25) -> np.ndarray | None:
    pose = _start_poses(cam, court, xy, use, fps, w, h)
    if pose is None:
        return None
    n = len(xy)
    fi, ki = np.nonzero(use)
    target = xy[fi, ki]
    per_point = 30.0 / fps              # 60 fps has twice the frames, not twice the information
    stiff = per_point * OUTLIER_PX ** 2 / (accel / fps ** 2) ** 2 / 4.0
    pts = np.column_stack([court[ki], np.ones(len(ki))])

    def project(q: np.ndarray) -> np.ndarray:
        p = np.einsum("nij,nj->ni", homographies(cam, q, w, h)[fi], pts)
        return p[:, :2] / np.maximum(p[:, 2:], 1.0)

    # second differences, as bands: rows touch frames t, t+1, t+2
    D = np.zeros((max(n - 2, 0), 3))
    D[:] = [1.0, -2.0, 1.0]

    for it in range(iters):
        base = project(pose)
        r = base - target
        scale = max(OUTLIER_PX, 60.0 * 0.6 ** it)       # forgiving at first, strict at the end
        weight = per_point / (1.0 + (r ** 2).sum(1) / scale ** 2)
        J = np.empty((len(fi), 2, 4))
        for j in range(4):
            q = pose.copy()
            q[:, j] += 1e-6
            J[:, :, j] = (project(q) - base) / 1e-6

        A = np.zeros((n, 4, 4))
        g = np.zeros((n, 4))
        np.add.at(A, fi, np.einsum("n,nki,nkj->nij", weight, J, J))
        np.add.at(g, fi, np.einsum("n,nki,nk->ni", weight, J, r))
        A += np.eye(4) * 1e-3

        ab = np.zeros((9, 4 * n))                       # lower banded form, 4 unknowns per frame
        for a in range(4):
            for b in range(a + 1):
                ab[a - b, b::4] += A[:, a, b]
        for a in range(3):
            for b in range(a + 1):
                for j in range(4):
                    cols = 4 * (np.arange(n - 2) + b) + j if n > 2 else np.empty(0, int)
                    ab[4 * (a - b), cols] += stiff[j] * D[:, a] * D[:, b]
        if n > 2:
            jerk = pose[:-2] - 2 * pose[1:-1] + pose[2:]
            for a in range(3):
                g[a:n - 2 + a] += stiff * jerk * D[:, a:a + 1]
        step = -solveh_banded(ab, g.ravel(), lower=True).reshape(n, 4)
        step *= np.minimum(1.0, 0.3 / max(np.abs(step).max(), 1e-12))
        pose += step
        if it > 10 and np.abs(step).max() < 1e-6:
            break
    return pose


def smooth_court(cam: np.ndarray, court: np.ndarray, xy: np.ndarray, conf: np.ndarray, shots: np.ndarray,
                 fps: float, w: int, h: int, kpt_conf: float = 0.5, accel: np.ndarray = ACCEL,
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Steady fits for a run of frames.

    xy is (frames, landmarks, 2) pixels and conf (frames, landmarks). Returns the
    homographies (frames, 3, 3), an ok flag per frame, and which points agree with
    the fit (frames, landmarks).
    """
    inside = (xy[..., 0] >= 0) & (xy[..., 0] < w) & (xy[..., 1] >= 0) & (xy[..., 1] < h)
    use = (conf >= kpt_conf) & inside
    H = np.full((len(xy), 3, 3), np.nan)
    ok = np.zeros(len(xy), bool)
    agree = np.zeros(use.shape, bool)
    for shot in np.unique(shots):
        idx = np.flatnonzero(shots == shot)
        pose = _smooth_shot(cam, court, xy[idx], use[idx], fps, w, h, accel)
        if pose is None:
            continue
        H[idx] = homographies(cam, pose, w, h)
        err = np.linalg.norm(np.stack([_apply(M, court) for M in H[idx]]) - xy[idx], axis=2)
        agree[idx] = use[idx] & (err <= GOOD_PX)
        good = idx[agree[idx].sum(1) >= 4]
        if len(good):
            nearest = np.abs(idx[:, None] - good[None, :]).min(1)
            # no landmarks at all for a while is a closeup, not a gap to fill in
            k = min(max(int(fps * 0.5), 1), len(idx))
            seen = np.convolve(use[idx].sum(1) >= 2, np.ones(k), "same") > 0
            ok[idx] = (nearest <= MAX_GAP_S * fps) & seen
    return H, ok, agree


def calibration_table(track) -> pd.DataFrame:
    """One row per frame from court_check.track_video, the layout described at the top."""
    frames = track.first_frame + np.arange(len(track.ok))
    df = pd.DataFrame({"frame": frames, "time_s": frames / track.fps, "shot": track.shots,
                       "ok": track.ok, "points": track.agree.sum(1)})
    for i in range(9):
        df[f"h{i // 3}{i % 3}"] = track.H[:, i // 3, i % 3]
    return df


def main(argv: list[str]) -> int:
    # court_check imports this file for the smoothing, so load it only when run as a script
    from court_check import DEFAULT_WEIGHTS, game_and_segment, track_video
    from ultralytics import YOLO

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--video", required=True, help="Game segment mp4")
    p.add_argument("--weights", default=DEFAULT_WEIGHTS)
    p.add_argument("--start", type=float, default=0.0, help="Start time in seconds")
    p.add_argument("--seconds", type=float, default=None, help="How many seconds (default: to the end)")
    p.add_argument("--out", type=Path, default=None, help="Output parquet (default data/calibration/...)")
    p.add_argument("--kpt-conf", type=float, default=0.5, help="Ignore landmarks below this confidence")
    p.add_argument("--imgsz", type=int, default=960)
    args = p.parse_args(argv)
    if not Path(args.weights).exists():
        print(f"weights not found: {args.weights}", file=sys.stderr)
        return 2
    track = track_video(YOLO(args.weights), args.video, args.start, args.seconds, args.imgsz, args.kpt_conf)
    if track is None:
        return 2
    df = calibration_table(track)
    n, frames = len(df), df["frame"].to_numpy()
    out = args.out
    if out is None:
        game, seg = game_and_segment(args.video)
        part = "" if args.start == 0 and args.seconds is None else f"_t{args.start:.0f}-{(frames[-1] + 1) / track.fps:.0f}"
        out = Path("data/calibration") / f"g{game}_s{seg}{part}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"{n} frames, {track.shots.max() + 1} shots, court ok on {track.ok.mean():.0%}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
