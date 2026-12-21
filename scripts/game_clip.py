"""Turn a stretch of game film into player positions on the court, plus a video to check them.

For every frame it finds the court (court_check / court_track), finds players and
refs with the fine tuned detector, follows each one with a tracker ID, and
places the bottom middle of each box (their feet) on the court in feet.

Writes two things:
    data/positions/g<game>_s<segment>_t<start>-<end>.parquet
        one row per person per frame: frame, time_s, shot, track_id, cls,
        conf, x1, y1, x2, y2, court_x, court_y, on_court
        court_x is across the floor (0 near sideline, 50 far), court_y is
        along it (0 left baseline, 94 right). Both are empty when the court
        wasn't found on that frame.
    data/game_clips/<same name>.mp4
        the film with boxes and IDs, and a court diagram next to it.

Tracker IDs are only steady within one shot. They restart after a cut and can
still swap when players cross. There are no teams or names yet.

Usage:
    python scripts/game_clip.py --video "<path to Segment 3.mp4>" --start 60 --seconds 60
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from court_check import DEFAULT_WEIGHTS as COURT_WEIGHTS, game_and_segment, track_video  # noqa: E402
from ncaa_court import COURT_LENGTH, COURT_WIDTH, court_lines  # noqa: E402

PLAYER_WEIGHTS = "runs/detect/wwu/players/weights/best.pt"
OFF_COURT_FT = 4.0    # feet past the lines that still count as on the floor
PX_PER_FT = 10        # court diagram scale
PAD_FT = 6            # room around the diagram for players out of bounds
TRAIL_S = 1.5         # seconds of trail behind each dot on the diagram
PLAYER, REFEREE = 0, 1


def to_court(H: np.ndarray, px: np.ndarray) -> np.ndarray:
    """Pixels -> court feet (court_x, court_y) using the inverse of the court fit."""
    if len(px) == 0:
        return np.zeros((0, 2))
    return cv2.perspectiveTransform(px.reshape(-1, 1, 2).astype(np.float64), np.linalg.inv(H)).reshape(-1, 2)


def on_court(xy: np.ndarray) -> np.ndarray:
    return ((xy[:, 0] > -OFF_COURT_FT) & (xy[:, 0] < COURT_WIDTH + OFF_COURT_FT)
            & (xy[:, 1] > -OFF_COURT_FT) & (xy[:, 1] < COURT_LENGTH + OFF_COURT_FT))


def color(track_id: int) -> tuple[int, int, int]:
    """Steady, easy to tell apart color for each tracker ID."""
    hue = int((track_id * 47) % 180)
    bgr = cv2.cvtColor(np.uint8([[[hue, 200, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def diagram_point(xy: np.ndarray) -> np.ndarray:
    """Court feet -> diagram pixels. Length runs left to right, near sideline at the bottom,
    so the diagram faces the same way as the camera."""
    x = (xy[..., 1] + PAD_FT) * PX_PER_FT
    y = (COURT_WIDTH - xy[..., 0] + PAD_FT) * PX_PER_FT
    return np.stack([x, y], -1)


def blank_diagram() -> np.ndarray:
    w = int((COURT_LENGTH + 2 * PAD_FT) * PX_PER_FT)
    h = int((COURT_WIDTH + 2 * PAD_FT) * PX_PER_FT)
    img = np.full((h, w, 3), (205, 225, 240), np.uint8)
    for line in court_lines():
        cv2.polylines(img, [np.round(diagram_point(line)).astype(np.int32)], False, (60, 60, 60), 2, cv2.LINE_AA)
    return img


def draw_frame(img: np.ndarray, rows: list[dict]) -> np.ndarray:
    out = img.copy()
    for r in rows:
        x1, y1, x2, y2 = (int(round(r[k])) for k in ("x1", "y1", "x2", "y2"))
        if not r["on_court"]:
            cv2.rectangle(out, (x1, y1), (x2, y2), (150, 150, 150), 1, cv2.LINE_AA)
            continue
        c = (40, 40, 40) if r["cls"] == REFEREE else color(r["track_id"])
        cv2.rectangle(out, (x1, y1), (x2, y2), c, 2, cv2.LINE_AA)
        label = "ref" if r["cls"] == REFEREE else str(r["track_id"])
        cv2.putText(out, label, (x1, max(y1 - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2, cv2.LINE_AA)
        cv2.circle(out, ((x1 + x2) // 2, y2), 3, c, -1, cv2.LINE_AA)
    return out


def draw_diagram(base: np.ndarray, rows: list[dict], trails: dict[int, deque], court_ok: bool) -> np.ndarray:
    out = base.copy()
    if not court_ok:
        cv2.putText(out, "court not found", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 200), 2, cv2.LINE_AA)
        return out
    for tid, pts in trails.items():
        if len(pts) > 1:
            cv2.polylines(out, [np.round(diagram_point(np.array(pts))).astype(np.int32)], False,
                          color(tid), 2, cv2.LINE_AA)
    for r in rows:
        if not r["on_court"]:
            continue
        x, y = np.round(diagram_point(np.array([r["court_x"], r["court_y"]]))).astype(int)
        if r["cls"] == REFEREE:
            cv2.circle(out, (x, y), 7, (40, 40, 40), -1, cv2.LINE_AA)
            continue
        cv2.circle(out, (x, y), 10, color(r["track_id"]), -1, cv2.LINE_AA)
        cv2.circle(out, (x, y), 10, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(out, str(r["track_id"]), (x - 8, y - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--video", required=True, help="Game segment mp4")
    p.add_argument("--start", type=float, default=0.0, help="Start time in seconds")
    p.add_argument("--seconds", type=float, default=60.0, help="How many seconds")
    p.add_argument("--players", default=PLAYER_WEIGHTS, help="Player detector weights")
    p.add_argument("--court", default=COURT_WEIGHTS, help="Court keypoint weights")
    p.add_argument("--conf", type=float, default=0.3, help="Detector confidence cutoff")
    p.add_argument("--no-video", action="store_true", help="Only write the positions file")
    args = p.parse_args(argv)
    for w in (args.players, args.court):
        if not Path(w).exists():
            print(f"weights not found: {w}", file=sys.stderr)
            return 2

    print("finding the court")
    track = track_video(YOLO(args.court), args.video, args.start, args.seconds, 960, 0.5)
    if track is None:
        return 2
    n, fps = len(track.ok), track.fps
    game, seg = game_and_segment(args.video)
    name = f"g{game}_s{seg}_t{args.start:.0f}-{(track.first_frame + n) / fps:.0f}"

    print("finding players")
    detector = YOLO(args.players)
    cap = cv2.VideoCapture(args.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, track.first_frame)
    writer = None
    base = blank_diagram()
    trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=max(int(TRAIL_S * fps), 2)))
    rows_all: list[dict] = []
    for k in range(n):
        ok, img = cap.read()
        if not ok:
            break
        if k > 0 and track.shots[k] != track.shots[k - 1]:
            detector.predictor.trackers[0].reset()   # new shot, old IDs mean nothing
            trails.clear()
        res = detector.track(img, imgsz=1280, conf=args.conf, persist=True, tracker="bytetrack.yaml",
                             verbose=False)[0]
        b = res.boxes
        if b.id is None:
            boxes, cls, conf, ids = np.zeros((0, 4)), np.zeros(0, int), np.zeros(0), np.zeros(0, int)
        else:
            boxes, cls = b.xyxy.cpu().numpy(), b.cls.cpu().numpy().astype(int)
            conf, ids = b.conf.cpu().numpy(), b.id.cpu().numpy().astype(int)
        feet = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
        if track.ok[k]:
            xy = to_court(track.H[k], feet)
            inside = on_court(xy)
        else:
            xy = np.full((len(boxes), 2), np.nan)
            inside = np.ones(len(boxes), bool)   # can't tell, so don't hide anyone
        frame = track.first_frame + k
        rows = [dict(frame=frame, time_s=frame / fps, shot=int(track.shots[k]), track_id=int(ids[i]),
                     cls=int(cls[i]), conf=float(conf[i]), x1=float(boxes[i, 0]), y1=float(boxes[i, 1]),
                     x2=float(boxes[i, 2]), y2=float(boxes[i, 3]), court_x=float(xy[i, 0]),
                     court_y=float(xy[i, 1]), on_court=bool(inside[i] and track.ok[k]))
                for i in range(len(boxes))]
        rows_all += rows
        seen = set()
        for r in rows:
            if r["on_court"] and r["cls"] == PLAYER:
                trails[r["track_id"]].append((r["court_x"], r["court_y"]))
                seen.add(r["track_id"])
        for tid in [t for t in trails if t not in seen]:
            del trails[tid]
        if not args.no_video:
            left = draw_frame(img, rows)
            right = draw_diagram(base, rows, trails, bool(track.ok[k]))
            canvas = np.full((left.shape[0], left.shape[1] + right.shape[1], 3), 255, np.uint8)
            canvas[:, :left.shape[1]] = left
            top = (left.shape[0] - right.shape[0]) // 2
            canvas[top:top + right.shape[0], left.shape[1]:] = right
            players = sum(r["on_court"] and r["cls"] == PLAYER for r in rows)
            cv2.rectangle(canvas, (0, 0), (left.shape[1], 30), (0, 0, 0), -1)
            cv2.putText(canvas, f"t={frame / fps:7.2f}s  players on floor {players}  "
                                f"{'court ok' if track.ok[k] else 'NO COURT'}",
                        (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            if writer is None:
                out_mp4 = Path("data/game_clips") / f"{name}.mp4"
                out_mp4.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                         (canvas.shape[1], canvas.shape[0]))
            writer.write(canvas)
        if k % 200 == 0:
            print(f"\r{k}/{n} frames", end="", flush=True)
    cap.release()
    if writer is not None:
        writer.release()
    print(f"\r{n}/{n} frames      ")

    df = pd.DataFrame(rows_all)
    out_pq = Path("data/positions") / f"{name}.parquet"
    out_pq.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_pq, index=False)
    floor = df[df.on_court & (df.cls == PLAYER)].groupby("frame").size().reindex(
        track.first_frame + np.arange(n), fill_value=0)
    print(f"court found on {track.ok.mean():.0%} of frames, {track.shots.max() + 1} shots")
    print(f"players on the floor per frame: median {floor.median():.0f}, "
          f"10 or more on {(floor >= 10).mean():.0%} of frames")
    print(f"boxes left out as off the floor: {int((~df.on_court).sum())} of {len(df)}")
    print(f"wrote {out_pq}")
    if not args.no_video:
        print(f"wrote data/game_clips/{name}.mp4")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
