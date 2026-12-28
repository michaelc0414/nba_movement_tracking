"""Check the court keypoint model: score it on the val frames, or draw it over video.

--eval   Runs the model on data/labeling/datasets/court/val and compares it to your
         labels. It fits the court from the predicted points, then reports how
         far (in feet) your labeled landmarks land from where they should be.
         That's the number that matters for player positions. "free" fits each
         frame from scratch, "fixed" uses the game's camera position.
--video  Draws the predicted landmarks and the fitted court lines over a stretch
         of a game segment and writes an mp4 to data/court_check/. Fits are
         smoothed over time (see court_track.py). Green points back up the fit,
         orange ones were ignored.

The camera position comes from your finished labels for that game. A game with
no labels yet gets it from the model's own points instead.

Usage:
    python scripts/court_check.py --eval
    python scripts/court_check.py --video "<path to Segment 3.mp4>" --start 60 --seconds 90
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from court_camera import camera_from_labels, fit_camera, fit_pose, game_of  # noqa: E402
from court_track import find_cuts, smooth_court, thumbnail  # noqa: E402
from ncaa_court import KEYPOINT_NAMES, KEYPOINT_XY, court_lines  # noqa: E402

DEFAULT_WEIGHTS = "runs/pose/wwu/court_v4/weights/best.pt"
VAL_DIR = Path("data/labeling/datasets/court/val")
LABEL_DIR = Path("data/labeling/court/labels")
COURT_XY = np.array([KEYPOINT_XY[n] for n in KEYPOINT_NAMES], dtype=np.float64)


DEVICE: str | None = None
BATCH = 8   # frames per model call when reading video
HALF = torch.cuda.is_available()   # half precision, about a third faster with the same answers


@lru_cache(maxsize=4)
def load_yolo(weights: str) -> YOLO:
    """Load a model once and keep it, so running a whole game doesn't reload it for every clip."""
    return YOLO(weights)


def predict_many(model: YOLO, images: list[np.ndarray], imgsz: int) -> list[tuple[np.ndarray, np.ndarray] | None]:
    """Pixel xy (28, 2) and confidence (28,) of the most confident court in each image, or None."""
    out = []
    for r in model.predict(images, imgsz=imgsz, verbose=False, device=DEVICE, half=HALF and DEVICE != "cpu"):
        if r.keypoints is None or r.boxes is None or len(r.boxes) == 0:
            out.append(None)
            continue
        best = int(r.boxes.conf.argmax())
        xy = r.keypoints.xy[best].cpu().numpy().astype(np.float64)
        conf = r.keypoints.conf[best].cpu().numpy() if r.keypoints.conf is not None else np.ones(len(xy))
        out.append((xy, conf))
    return out


def predict(model: YOLO, img: np.ndarray, imgsz: int) -> tuple[np.ndarray, np.ndarray] | None:
    return predict_many(model, [img], imgsz)[0]


def confident(xy: np.ndarray, conf: np.ndarray, w: int, h: int, kpt_conf: float) -> np.ndarray:
    """Mask of landmarks that are inside the frame and above the confidence cutoff."""
    inside = (xy[..., 0] >= 0) & (xy[..., 0] < w) & (xy[..., 1] >= 0) & (xy[..., 1] < h)
    return (conf >= kpt_conf) & inside


def fit(xy: np.ndarray, conf: np.ndarray, w: int, h: int, kpt_conf: float, ransac_px: float,
        cam: np.ndarray | None = None) -> tuple[np.ndarray | None, np.ndarray, np.ndarray]:
    """Court feet -> pixels from confident in frame points. Returns H, used mask, inlier mask."""
    used = confident(xy, conf, w, h, kpt_conf)
    inliers = np.zeros(len(xy), bool)
    if used.sum() < 4:
        return None, used, inliers
    src, dst = COURT_XY[used], xy[used]
    if cam is not None:
        pose = fit_pose(cam, src, dst, w, h)
        if pose is None:
            return None, used, inliers
        H, err = pose
        good = err <= ransac_px
    else:
        if cv2.contourArea(cv2.convexHull(src.astype(np.float32))) < 30.0:
            return None, used, inliers
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_px)
        if H is None:
            return None, used, inliers
        good = mask.ravel().astype(bool)
    inliers[np.flatnonzero(used)] = good
    if inliers.sum() < 4:
        return None, used, inliers
    return H, used, inliers


def camera_from_model(model: YOLO, images, w: int, h: int, imgsz: int, kpt_conf: float) -> np.ndarray | None:
    """Camera position from the model's own points on a spread of frames from one game."""
    frames = []
    for img in images:
        pred = predict(model, img, imgsz)
        if pred is not None:
            used = confident(*pred, w, h, kpt_conf)
            frames.append((COURT_XY[used], pred[0][used]))
    return fit_camera(frames, w, h)


def draw(img: np.ndarray, H: np.ndarray | None, xy: np.ndarray | None, conf: np.ndarray | None,
         used: np.ndarray | None, inliers: np.ndarray | None, text: str) -> np.ndarray:
    out = img.copy()
    if H is not None:
        for line in court_lines():
            p = cv2.perspectiveTransform(line.reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 2)
            if not np.all(np.isfinite(p)) or np.abs(p).max() > 1e5:
                continue
            cv2.polylines(out, [np.round(p).astype(np.int32)], False, (255, 255, 0), 2, cv2.LINE_AA)
    if xy is not None:
        for i, (x, y) in enumerate(xy):
            if not used[i]:
                continue
            color = (0, 220, 0) if inliers[i] else (0, 140, 255)   # green used, orange rejected
            cv2.circle(out, (int(round(x)), int(round(y))), 6, color, -1, cv2.LINE_AA)
            cv2.circle(out, (int(round(x)), int(round(y))), 6, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(out, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def court_error(H: np.ndarray, label: dict[str, list[float]]) -> list[float]:
    """Feet between each labeled landmark and where its pixel lands on the court."""
    names = list(label)
    px = np.array([label[n] for n in names], dtype=np.float64).reshape(-1, 1, 2)
    court = cv2.perspectiveTransform(px, np.linalg.inv(H)).reshape(-1, 2)
    return list(np.linalg.norm(court - np.array([KEYPOINT_XY[n] for n in names]), axis=1))


def run_eval(model: YOLO, args: argparse.Namespace) -> int:
    images = sorted((VAL_DIR / "images").glob("*.jpg"))
    if not images:
        print(f"no val frames in {VAL_DIR}; run scripts/build_datasets.py first", file=sys.stderr)
        return 2
    out_dir = Path("data/court_check/val")
    out_dir.mkdir(parents=True, exist_ok=True)
    val_stems = {p.stem for p in images}
    h, w = cv2.imread(str(images[0])).shape[:2]
    # val frames stay out of the camera fit, so they don't help score themselves
    cams = {g: camera_from_labels(LABEL_DIR, g, w, h, skip=val_stems) for g in sorted({game_of(s) for s in val_stems})}
    for g, cam in cams.items():
        if cam is None:
            print(f"[{g}] not enough finished train frames to place the camera, using the free fit")

    stats: dict[str, dict] = defaultdict(lambda: {"free": [], "fixed": [], "px": [], "labeled": 0, "nofit": 0, "n": 0})
    print(f"{'frame':26s} {'labeled':>7s} {'found':>5s} {'point px':>8s} {'free ft':>8s} {'fixed ft':>8s}")
    for path in images:
        img = cv2.imread(str(path))
        game = game_of(path.stem)
        label = json.loads((LABEL_DIR / f"{path.stem}.json").read_text())["points"]
        pred = predict(model, img, args.imgsz)
        xy, conf = pred if pred else (np.zeros((len(KEYPOINT_NAMES), 2)), np.zeros(len(KEYPOINT_NAMES)))
        free, used, _ = fit(xy, conf, w, h, args.kpt_conf, args.ransac_px)
        fixed, used, inliers = fit(xy, conf, w, h, args.kpt_conf, args.ransac_px, cams[game])
        px = [float(np.hypot(*(xy[i] - label[n]))) for i, n in enumerate(KEYPOINT_NAMES) if n in label and used[i]]
        ft = {"free": court_error(free, label) if free is not None else [],
              "fixed": court_error(fixed, label) if fixed is not None else []}
        for s in (stats[game], stats["all"]):
            s["px"] += px
            s["free"] += ft["free"]
            s["fixed"] += ft["fixed"]
            s["labeled"] += len(label)
            s["nofit"] += fixed is None
            s["n"] += 1

        def mid(v: list[float], digits: int) -> str:
            return f"{np.median(v):8.{digits}f}" if v else "       -"
        print(f"{path.stem:26s} {len(label):7d} {len(px):5d} {mid(px, 1)} {mid(ft['free'], 2)} {mid(ft['fixed'], 2)}")
        text = f"{path.stem}  court err {np.median(ft['fixed']):.2f} ft" if ft["fixed"] else f"{path.stem}  no fit"
        cv2.imwrite(str(out_dir / f"{path.stem}.jpg"), draw(img, fixed, xy, conf, used, inliers, text))

    def pair(v: list[float]) -> str:
        return f"{np.median(v):5.2f} / {np.percentile(v, 90):5.2f}" if v else "      -      "
    print("\ncourt position error in feet, median / 90th percentile")
    print(f"{'game':10s} {'frames':>6s} {'no fit':>6s} {'found':>6s} {'point px':>8s}   {'free fit':13s}   {'fixed camera':13s}")
    for game in [*sorted(cams), "all"]:
        s = stats[game]
        px = f"{np.median(s['px']):8.1f}" if s["px"] else "       -"
        print(f"{game:10s} {s['n']:6d} {s['nofit']:6d} {len(s['px']) / max(s['labeled'], 1):6.0%} {px}   "
              f"{pair(s['free'])}   {pair(s['fixed'])}")
    print(f"overlay images in {out_dir}")
    return 0


def game_and_segment(video: str) -> tuple[str, str]:
    """Synergy game id and two digit segment number from a Video Express path."""
    path = Path(video)
    game = re.search(r"\((\d+)\)\s*$", path.parent.name)
    seg = re.search(r"Segment (\d+)", path.stem)
    return (game.group(1) if game else re.sub(r"\W+", "", path.parent.name)[:24],
            f"{int(seg.group(1)):02d}" if seg else re.sub(r"\W+", "", path.stem))


@lru_cache(maxsize=16)
def video_camera(model: YOLO, video: str, w: int, h: int, imgsz: int, kpt_conf: float) -> np.ndarray | None:
    cam = camera_from_labels(LABEL_DIR, game_and_segment(video)[0], w, h)
    if cam is not None:
        print("camera position from your labels")
        return cam
    cap = cv2.VideoCapture(video)
    images = []
    for f in np.linspace(0, cap.get(cv2.CAP_PROP_FRAME_COUNT) - 2, 40).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, img = cap.read()
        if ok:
            images.append(img)
    cap.release()
    cam = camera_from_model(model, images, w, h, imgsz, kpt_conf)
    print("camera position from the model's points" if cam is not None
          else "couldn't place the camera, fitting each frame from scratch")
    return cam


@dataclass
class Track:
    """Court fits for a run of frames. Arrays have one entry per frame."""
    first_frame: int
    fps: float
    xy: np.ndarray        # model points, (n, 28, 2)
    used: np.ndarray      # confident points inside the frame, (n, 28)
    agree: np.ndarray     # points that back up the fit, (n, 28)
    H: np.ndarray         # court feet -> pixels, (n, 3, 3)
    ok: np.ndarray
    shots: np.ndarray


def track_video(model: YOLO, video: str, start: float, seconds: float | None, imgsz: int, kpt_conf: float,
                smooth: bool = True, ransac_px: float = 10.0) -> Track | None:
    """Run the model over a stretch of video and fit the court on every frame."""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        print(f"can't open {video}", file=sys.stderr)
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    first = int(round(start * fps))
    left = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - first
    total = left if seconds is None else min(int(round(seconds * fps)), left)
    if total <= 0:
        print(f"nothing to read at {start:.0f}s, the segment is shorter than that", file=sys.stderr)
        return None
    cam = video_camera(model, video, w, h, imgsz, kpt_conf) if smooth else None
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    xy, conf, thumbs = [], [], []
    while len(xy) < total:
        batch = []
        while len(batch) < min(BATCH, total - len(xy)):
            ok, img = cap.read()
            if not ok:
                break
            batch.append(img)
        if not batch:
            break
        for img, pred in zip(batch, predict_many(model, batch, imgsz)):
            xy.append(pred[0] if pred else np.zeros((len(KEYPOINT_NAMES), 2)))
            conf.append(pred[1] if pred else np.zeros(len(KEYPOINT_NAMES)))
            thumbs.append(thumbnail(img))
        if len(xy) % 200 < BATCH:
            print(f"\rreading {len(xy)}/{total} frames", end="", flush=True)
    cap.release()
    print(f"\rread {len(xy)}/{total} frames      ")
    if not xy:
        return None
    xy, conf, shots = np.array(xy), np.array(conf), find_cuts(np.array(thumbs))
    used = confident(xy, conf, w, h, kpt_conf)
    if cam is not None:
        H, ok, agree = smooth_court(cam, COURT_XY, xy, conf, shots, fps, w, h, kpt_conf)
    else:
        fits = [fit(x, c, w, h, kpt_conf, ransac_px) for x, c in zip(xy, conf)]
        ok = np.array([f[0] is not None for f in fits])
        H = np.array([f[0] if f[0] is not None else np.full((3, 3), np.nan) for f in fits])
        agree = np.array([f[2] for f in fits])
    return Track(first, fps, xy, used, agree, H, ok, shots)


def run_video(model: YOLO, args: argparse.Namespace) -> int:
    track = track_video(model, args.video, args.start, args.seconds, args.imgsz, args.kpt_conf,
                        smooth=not args.free, ransac_px=args.ransac_px)
    if track is None:
        return 2
    if args.out:
        out_path = Path(args.out)
    else:
        game, seg = game_and_segment(args.video)
        out_path = Path("data/court_check") / f"g{game}_s{seg}_{int(args.start)}s{'_free' if args.free else ''}.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(args.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, track.first_frame)
    writer = None
    for k in range(len(track.ok)):
        ok, img = cap.read()
        if not ok:
            break
        if writer is None:
            writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), track.fps,
                                     (img.shape[1], img.shape[0]))
        n = int(track.agree[k].sum())
        status = "NO FIT" if not track.ok[k] else f"{n} pts" if n >= 4 else f"{n} pts, filled in from nearby frames"
        writer.write(draw(img, track.H[k] if track.ok[k] else None, track.xy[k], None, track.used[k],
                          track.agree[k], f"t={(track.first_frame + k) / track.fps:7.2f}s  {status}"))
    cap.release()
    if writer is not None:
        writer.release()
    print(f"court fit on {track.ok.mean():.0%} of {len(track.ok)} frames, {track.shots.max() + 1} shots")
    print(f"wrote {out_path}")
    return 0


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--weights", default=DEFAULT_WEIGHTS)
    p.add_argument("--eval", action="store_true", help="Score the model on the val frames")
    p.add_argument("--video", default=None, help="Game segment mp4 to draw over")
    p.add_argument("--start", type=float, default=0.0, help="Start time in seconds")
    p.add_argument("--seconds", type=float, default=60.0, help="How many seconds to render")
    p.add_argument("--out", default=None, help="Output mp4 (default data/court_check/...)")
    p.add_argument("--kpt-conf", type=float, default=0.5, help="Ignore landmarks below this confidence")
    p.add_argument("--ransac-px", type=float, default=10.0, help="Reject landmarks this far off the fit")
    p.add_argument("--free", action="store_true", help="Video only: no fixed camera or smoothing, to compare")
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--device", default=None, help="cpu, or 0 for the GPU (default: GPU if there is one)")
    args = p.parse_args(argv)
    global DEVICE
    DEVICE = args.device
    if not args.eval and not args.video:
        p.error("pass --eval or --video")
    if not Path(args.weights).exists():
        print(f"weights not found: {args.weights}", file=sys.stderr)
        return 2
    model = YOLO(args.weights)
    return run_eval(model, args) if args.eval else run_video(model, args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
