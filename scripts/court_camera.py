"""Work out where the camera sits in each game, so every frame is easier to calibrate.

The Synergy camera stays in one spot and only pans, tilts and zooms. Once we
know that spot, a frame has 4 unknowns (pan, tilt, roll, zoom) instead of the 8
in a free homography. That keeps the court in the right place even when only
one basket is in view.

The crew sets up in the same spot every game in a gym, so games listed together
in data/labeling/court/gyms.json share one camera position, worked out from the
finished frames of all of them. Games not in that file stand alone.

Run it to check your court labels. It finds each game's camera from the frames
you've marked done, then lists points that don't fit and frames that look like
they're labeled with the wrong basket's names.

Usage:
    python scripts/court_camera.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ncaa_court import KEYPOINT_NAMES, KEYPOINT_XY  # noqa: E402

MIN_CAMERA_FRAMES = 8   # frames needed before a game's camera position is trusted
MIN_POSE_POINTS = 4     # points needed to aim the camera in one frame
LOSS_PX = 4.0           # errors well above this count less, so one bad point can't bend the fit
RECHECK_PX = 15.0

# Starting guesses for (feet along the court, feet from the near sideline, height)
_STARTS = np.array([[47.0, -30.0, 18.0], [47.0, -65.0, 28.0]])

# Coarse search over where a camera could be aimed: pan, tilt, roll, log(focal px)
_AIMS = np.array([(pan, tilt, 0.0, lf)
                  for pan in np.linspace(-1.1, 1.1, 23)
                  for tilt in np.linspace(0.02, 0.8, 14)
                  for lf in np.log(np.geomspace(500, 4000, 10))])

# A frame's points: (court feet, pixels), both (n, 2)
Frame = tuple[np.ndarray, np.ndarray]


def homographies(cam: np.ndarray, poses: np.ndarray, w: int, h: int) -> np.ndarray:
    """Court feet -> pixels for each (pan, tilt, roll, log focal) row. Shape (n, 3, 3)."""
    pan, tilt, roll, lf = np.atleast_2d(poses).T
    cp, sp, ct, st = np.cos(pan), np.sin(pan), np.cos(tilt), np.sin(tilt)
    zero = np.zeros_like(pan)
    # camera axes in the world (x = court length, y = court width, z = up)
    right = np.stack([cp, -sp, zero], 1)
    down = np.stack([-sp * st, -cp * st, -ct], 1)
    ahead = np.stack([sp * ct, cp * ct, -st], 1)

    def row(axis: np.ndarray) -> np.ndarray:   # court points are (width, length)
        return np.stack([axis[:, 1], axis[:, 0], -axis @ cam], 1)

    cr, sr, f = np.cos(roll)[:, None], np.sin(roll)[:, None], np.exp(lf)[:, None]
    u, v, depth = row(right), row(down), row(ahead)
    u, v = u * cr - v * sr, u * sr + v * cr
    return np.stack([f * u + w / 2 * depth, f * v + h / 2 * depth, depth], 1)


def _apply(H: np.ndarray, court: np.ndarray) -> np.ndarray:
    """Project with the depth held positive, so points behind the camera can't look good."""
    p = np.einsum("...ij,...j->...i", H, np.column_stack([court, np.ones(len(court))]))
    return p[..., :2] / np.maximum(p[..., 2:], 1.0)


def _first_aim(cam: np.ndarray, frame: Frame, w: int, h: int) -> np.ndarray:
    court, px = frame
    err = np.linalg.norm(_apply(homographies(cam, _AIMS, w, h)[:, None], court) - px, axis=2)
    return _AIMS[np.minimum(err, 250.0).sum(1).argmin()]


def fit_pose(cam: np.ndarray, court: np.ndarray, px: np.ndarray, w: int, h: int,
             ) -> tuple[np.ndarray, np.ndarray] | None:
    """Aim a camera of known position. Returns the homography and each point's error in pixels."""
    if len(court) < MIN_POSE_POINTS or np.linalg.matrix_rank(court - court.mean(0), tol=3.0) < 2:
        return None

    def residual(pose: np.ndarray) -> np.ndarray:
        return (_apply(homographies(cam, pose, w, h)[0], court) - px).ravel()

    fit = least_squares(residual, _first_aim(cam, (court, px), w, h), loss="soft_l1",
                        f_scale=LOSS_PX, x_scale=[0.1, 0.1, 0.05, 0.1], max_nfev=60)
    err = np.linalg.norm(fit.fun.reshape(-1, 2), axis=1)
    return homographies(cam, fit.x, w, h)[0], err


def _solve(frames: list[Frame], cam: np.ndarray, w: int, h: int) -> tuple[float, np.ndarray, np.ndarray]:
    """Refine the camera position and every frame's aim together."""
    court = np.concatenate([c for c, _ in frames])
    px = np.concatenate([p for _, p in frames])
    owner = np.repeat(np.arange(len(frames)), [len(c) for c, _ in frames])
    x0 = np.concatenate([cam, np.concatenate([_first_aim(cam, f, w, h) for f in frames])])

    def residual(x: np.ndarray) -> np.ndarray:
        H = homographies(x[:3], x[3:].reshape(-1, 4), w, h)[owner]
        return (_apply(H, court) - px).ravel()

    rows = np.arange(2 * len(court))
    frame_of_row = np.repeat(owner, 2)

    def jacobian(x: np.ndarray) -> np.ndarray:
        base, J = residual(x), np.zeros((len(rows), len(x)))
        for i in range(3):
            step = x.copy()
            step[i] += 1e-4
            J[:, i] = (residual(step) - base) / 1e-4
        for i in range(4):   # each frame's aim only moves its own points, so nudge them all at once
            step = x.copy()
            step[3 + i::4] += 1e-6
            J[rows, 3 + i + 4 * frame_of_row] = (residual(step) - base) / 1e-6
        return J

    fit = least_squares(residual, x0, jac=jacobian, loss="soft_l1", f_scale=LOSS_PX,
                        x_scale="jac", max_nfev=100, ftol=1e-4, xtol=1e-5)
    err = np.linalg.norm(fit.fun.reshape(-1, 2), axis=1)
    medians = np.array([np.median(err[owner == i]) for i in range(len(frames))])
    return fit.cost, fit.x[:3], medians


def fit_camera(frames: list[Frame], w: int, h: int) -> np.ndarray | None:
    """Camera position (length ft, width ft, height ft) shared by all frames, or None."""
    frames = [f for f in frames if len(f[0]) >= 6]
    if len(frames) < MIN_CAMERA_FRAMES:
        return None
    few = frames[::max(len(frames) // 12, 1)]   # a dozen frames is enough to pick the better start
    _, cam, _ = min((_solve(few, s, w, h) for s in _STARTS), key=lambda r: r[0])
    _, cam, medians = _solve(frames, cam, w, h)
    good = [f for f, m in zip(frames, medians) if m < RECHECK_PX]
    if len(good) < MIN_CAMERA_FRAMES:
        return None
    if len(good) < len(frames):   # drop frames that are wrong as a whole, then refine
        _, cam, _ = _solve(good, cam, w, h)
    return cam


def is_mirrored(H: np.ndarray, court: np.ndarray) -> bool:
    """True if the court is drawn as a mirror image, which means L and R names are swapped."""
    c = court.mean(0)
    quad = _apply(H, np.array([c, c + [1.0, 0.0], c + [0.0, 1.0]]))
    a, b = quad[1] - quad[0], quad[2] - quad[0]
    return bool(a[0] * b[1] - a[1] * b[0] < 0)


def to_arrays(points: dict[str, tuple[float, float]]) -> Frame:
    names = [n for n in KEYPOINT_NAMES if n in points]
    return (np.array([KEYPOINT_XY[n] for n in names], float).reshape(-1, 2),
            np.array([points[n] for n in names], float).reshape(-1, 2))


def game_of(stem: str) -> str:
    return stem.split("_")[0].removeprefix("g")


def done_labels(label_dir: Path, game: str | None = None, skip: set[str] = frozenset()) -> dict[str, dict]:
    """Points of every frame marked done, by image stem."""
    out = {}
    for p in sorted(label_dir.glob(f"g{game}_*.json" if game else "*.json")):
        data = json.loads(p.read_text())
        if data.get("status") == "done" and p.stem not in skip:
            out[p.stem] = {n: tuple(v) for n, v in data["points"].items() if n in KEYPOINT_XY}
    return out


def same_gym(label_dir: Path, game: str) -> list[str]:
    """Every game filmed from the same camera spot as this one (gyms.json next to the labels)."""
    path = label_dir.parent / "gyms.json"
    if path.exists():
        for games in json.loads(path.read_text()).values():
            if game in map(str, games):
                return [str(g) for g in games]
    return [game]


def camera_from_labels(label_dir: Path, game: str, w: int, h: int,
                       skip: set[str] = frozenset()) -> np.ndarray | None:
    frames = [to_arrays(p) for g in same_gym(label_dir, game)
              for p in done_labels(label_dir, g, skip).values()]
    return fit_camera(frames, w, h)


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", type=Path, default=Path("data/labeling"))
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    args = p.parse_args(argv)
    labels = done_labels(args.root / "court" / "labels")
    for game in sorted({game_of(s) for s in labels}):
        mine = {s: pts for s, pts in labels.items() if game_of(s) == game}
        cam = fit_camera([to_arrays(pts) for pts in mine.values()], args.width, args.height)
        if cam is None:
            print(f"[{game}] {len(mine)} frames done, not enough good ones to place the camera")
            continue
        all_err, recheck = [], []
        for stem, pts in mine.items():
            fit = fit_pose(cam, *to_arrays(pts), args.width, args.height)
            if fit is None:
                continue
            err = fit[1]
            all_err += list(err)
            if np.median(err) > RECHECK_PX:
                recheck.append(f"{stem}: nothing lines up, maybe the wrong basket's names")
                continue
            names = [n for n in KEYPOINT_NAMES if n in pts]
            recheck += [f"{stem}: {n} is {e:.0f} px off" for n, e in zip(names, err) if e > RECHECK_PX]
        side = "behind the near sideline" if cam[1] < 0 else "inside the court?"
        print(f"[{game}] {len(mine)} frames, camera {abs(cam[1]):.0f} ft {side}, {cam[2]:.0f} ft up, "
              f"{cam[0]:.0f} ft from the left baseline. typical point error {np.median(all_err):.1f} px")
        for line in recheck:
            print(f"    recheck {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
