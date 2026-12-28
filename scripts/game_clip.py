"""Turn a stretch of game film into player positions on the court, plus a video to check them.

For every frame it finds the court (court_check / court_track), finds players and
refs with the fine tuned detector, places the bottom middle of each box (their
feet) on the court in feet, and reads the jersey (team_model.py). Then
court_tracker.py follows each person across the floor, and player_tracks.py
sorts them into teams, joins broken IDs, and smooths the paths.

Writes three things (name is g<game>_s<segment>_t<start>-<end>):
    data/positions/<name>.parquet
        raw boxes, one row per person per frame: frame, time_s, shot,
        track_id, cls, conf, x1, y1, x2, y2, court_x, court_y, on_court,
        p_color, p_white, p_ref. track_id is -1 for anyone off the floor.
        Empty court_x/court_y means the court wasn't found.
    data/positions/<name>_players.parquet
        clean player paths, see player_tracks.py. This is the one to analyze.
    data/game_clips/<name>.mp4
        the film with boxes colored by team, and a court diagram next to it.

To add the ball, run ball_track.py on the clip, then this again with --reuse.

Court positions are in feet: x across the floor (0 near sideline, 50 far),
y along it (0 left baseline, 94 right).

Player numbers are only steady within one shot (they restart after a cut) and
can still swap when two teammates cross. They aren't jersey numbers.

Usage:
    python scripts/game_clip.py --video "<path to Segment 3.mp4>" --start 60 --seconds 60
    python scripts/game_clip.py --video ... --start 60 --seconds 60 --reuse   (skip the models)
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from court_check import DEFAULT_WEIGHTS as COURT_WEIGHTS, HALF, game_and_segment, load_yolo, track_video  # noqa: E402
from ncaa_court import COURT_LENGTH, COURT_WIDTH, court_lines  # noqa: E402
from court_track import calibration_table  # noqa: E402
from court_tracker import CourtTracker  # noqa: E402
from player_tracks import build, chest_visible, report  # noqa: E402
import team_model  # noqa: E402

PLAYER_WEIGHTS = "runs/detect/wwu/players_v2/weights/last.pt"  # last epoch beat best.pt on held out frames
OFF_COURT_FT = 4.0    # feet past the lines that still count as on the floor
BATCH = 8             # frames sent to the detector at once
PX_PER_FT = 10        # court diagram scale
PAD_FT = 6            # room around the diagram for players out of bounds
TRAIL_S = 1.5         # seconds of trail behind each dot on the diagram
REFEREE = 1
WESTERN_BGR = (200, 110, 20)    # blue
OTHER_BGR = (0, 140, 255)       # orange
REF_BGR = (40, 40, 40)
BALL_BGR = (0, 0, 230)          # red


def to_court(H: np.ndarray, px: np.ndarray) -> np.ndarray:
    """Pixels -> court feet (court_x, court_y) using the inverse of the court fit."""
    if len(px) == 0:
        return np.zeros((0, 2))
    return cv2.perspectiveTransform(px.reshape(-1, 1, 2).astype(np.float64), np.linalg.inv(H)).reshape(-1, 2)


def on_court(xy: np.ndarray) -> np.ndarray:
    return ((xy[:, 0] > -OFF_COURT_FT) & (xy[:, 0] < COURT_WIDTH + OFF_COURT_FT)
            & (xy[:, 1] > -OFF_COURT_FT) & (xy[:, 1] < COURT_LENGTH + OFF_COURT_FT))


def western_jersey(video: str) -> str | None:
    """Guess from the Video Express folder name ("<away> at <home> (id)"): home wears light in college."""
    m = re.search(r"-\s*(.+?)\s+at\s+(.+?)\s*\(\d+\)\s*$", Path(video).parent.name)
    if not m:
        return None
    away, home = m.groups()
    if "western" in home.lower():
        return "light"
    if "western" in away.lower():
        return "dark"
    return None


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


def detect(args: argparse.Namespace, calib_path: Path) -> tuple[pd.DataFrame, float, int, int]:
    """Run both models over the clip. Returns raw positions, fps, first frame, frame count."""
    print("finding the court")
    track = track_video(load_yolo(args.court), args.video, args.start, args.seconds, 960, 0.5)
    if track is None:
        raise SystemExit(2)
    n, fps = len(track.ok), track.fps
    calib_path.parent.mkdir(parents=True, exist_ok=True)
    calibration_table(track).to_parquet(calib_path, index=False)      # ball_track.py needs it
    print("finding players")
    detector, team_net = load_yolo(args.players), team_model.load(args.team)
    tracker = CourtTracker(fps, args.conf)
    cap = cv2.VideoCapture(args.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, track.first_frame)
    rows: list[dict] = []
    k = 0
    while k < n:
        imgs = []
        while len(imgs) < BATCH and k + len(imgs) < n:
            ok, img = cap.read()
            if not ok:
                break
            imgs.append(img)
        if not imgs:
            break
        # unsure boxes (down to 0.1) go to the tracker too: they can continue a player but not start one
        results = detector.predict(imgs, imgsz=1280, conf=0.1, half=HALF, verbose=False)
        for img, res in zip(imgs, results):
            if k > 0 and track.shots[k] != track.shots[k - 1]:
                tracker.reset()                               # camera cut, nobody carries over
            box, conf = res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()
            cls = res.boxes.cls.cpu().numpy().astype(int)
            jersey = team_model.predict(team_net, np.array([team_model.cutout(img, b) for b in box]))
            ids = np.full(len(box), -1)
            if track.ok[k]:
                xy = to_court(track.H[k], np.c_[(box[:, 0] + box[:, 2]) / 2, box[:, 3]])
                inside = on_court(xy)
                on = np.flatnonzero(inside)
                view = pd.DataFrame(box, columns=["x1", "y1", "x2", "y2"]).assign(frame=0)
                clear = np.clip(chest_visible(view) * 2 - 1, 0, 1)
                ids[on] = tracker.update(box[on], conf[on], xy[on], track.H[k], jersey[on], clear[on])
            else:
                xy, inside = np.full((len(box), 2), np.nan), np.zeros(len(box), bool)
                tracker.update(box[:0], conf[:0], xy[:0], np.eye(3), jersey[:0], conf[:0])
            frame = track.first_frame + k
            for i in np.flatnonzero((ids >= 0) | (conf >= args.conf)):
                rows.append(dict(frame=frame, time_s=frame / fps, shot=int(track.shots[k]), track_id=int(ids[i]),
                                 cls=int(cls[i]), conf=float(conf[i]), x1=float(box[i, 0]), y1=float(box[i, 1]),
                                 x2=float(box[i, 2]), y2=float(box[i, 3]), court_x=float(xy[i, 0]),
                                 court_y=float(xy[i, 1]), on_court=bool(inside[i]), p_color=float(jersey[i, 0]),
                                 p_white=float(jersey[i, 1]), p_ref=float(jersey[i, 2])))
            k += 1
        print(f"\r{k}/{n} frames", end="", flush=True)
    cap.release()
    print(f"\r{n}/{n} frames      ")
    print(f"court found on {track.ok.mean():.0%} of frames, {track.shots.max() + 1} shots")
    return pd.DataFrame(rows), fps, track.first_frame, n


def render(video: str, out: Path, positions: pd.DataFrame, boxes: pd.DataFrame, tracks: pd.DataFrame,
           fps: float, first: int, n: int, ball: pd.DataFrame | None = None) -> None:
    base = blank_diagram()
    ball_at = {} if ball is None else {r.frame: r for r in ball.itertuples()}
    trail_n = max(int(TRAIL_S * fps), 2)
    team_of = boxes.set_index(["frame", "track_id"])[["player", "team"]]
    # a ref is anyone on the floor we didn't keep as a player whose looks say ref
    kept = pd.MultiIndex.from_frame(positions[["frame", "track_id"]]).isin(team_of.index)
    looks_ref = (positions["p_ref"] + (positions["cls"] == REFEREE)) / 2
    vote = looks_ref.groupby([positions["shot"], positions["track_id"]]).transform("mean")
    positions = positions.assign(ref=(vote > 0.5) & (positions["track_id"] >= 0) & positions["on_court"] & ~kept)
    by_frame_raw = dict(tuple(positions.groupby("frame")))
    by_frame_trk = dict(tuple(tracks.groupby("frame")))
    paths = {p: t.set_index("frame")[["x", "y"]] for p, t in tracks.groupby("player")}
    western_team = tracks.loc[tracks["western"], "team"].iloc[0] if tracks["western"].any() else None

    def team_bgr(team: int | str) -> tuple[int, int, int]:
        name = team if isinstance(team, str) else ("dark" if team == 0 else "light")
        if western_team is None:
            return (90, 40, 20) if name == "dark" else (230, 230, 230)
        return WESTERN_BGR if name == western_team else OTHER_BGR

    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    writer = None
    for k in range(n):
        ok, img = cap.read()
        if not ok:
            break
        frame = first + k
        raw = by_frame_raw.get(frame, pd.DataFrame(columns=positions.columns))
        court_ok = bool(raw["court_x"].notna().any()) if len(raw) else False
        left = img.copy()
        for _, r in raw.iterrows():
            x1, y1, x2, y2 = (int(round(r[c])) for c in ("x1", "y1", "x2", "y2"))
            key = (frame, r["track_id"])
            if key not in team_of.index:
                if r["ref"]:
                    cv2.rectangle(left, (x1, y1), (x2, y2), REF_BGR, 2, cv2.LINE_AA)
                    continue
                cv2.rectangle(left, (x1, y1), (x2, y2), (150, 150, 150), 1, cv2.LINE_AA)
                continue
            info = team_of.loc[key]
            if isinstance(info, pd.DataFrame):
                info = info.iloc[0]
            c = team_bgr(int(info["team"]))
            cv2.rectangle(left, (x1, y1), (x2, y2), c, 2, cv2.LINE_AA)
            cv2.putText(left, str(int(info["player"])), (x1, max(y1 - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, c, 2, cv2.LINE_AA)
        right = base.copy()
        if not court_ok:
            cv2.putText(right, "court not found", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 200), 2,
                        cv2.LINE_AA)
        else:
            for _, r in raw[raw["ref"]].iterrows():
                x, y = np.round(diagram_point(np.array([r["court_x"], r["court_y"]]))).astype(int)
                cv2.circle(right, (x, y), 7, REF_BGR, -1, cv2.LINE_AA)
            now = by_frame_trk.get(frame)
            if now is not None:
                for _, r in now.iterrows():
                    c = team_bgr(r["team"])
                    path = paths[r["player"]].loc[frame - trail_n:frame].to_numpy()
                    if len(path) > 1:
                        cv2.polylines(right, [np.round(diagram_point(path)).astype(np.int32)], False, c, 2,
                                      cv2.LINE_AA)
                    x, y = np.round(diagram_point(np.array([r["x"], r["y"]]))).astype(int)
                    cv2.circle(right, (x, y), 10, c, -1 if r["seen"] else 2, cv2.LINE_AA)
                    cv2.circle(right, (x, y), 10, (0, 0, 0), 1, cv2.LINE_AA)
                    cv2.putText(right, str(int(r["player"])), (x - 8, y - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                                (0, 0, 0), 1, cv2.LINE_AA)
        b = ball_at.get(frame)
        if b is not None:
            if np.isfinite(b.px):
                cv2.circle(left, (int(round(b.px)), int(round(b.py))), 14, BALL_BGR, 2 if b.seen else 1, cv2.LINE_AA)
            if np.isfinite(b.x):
                x, y = np.round(diagram_point(np.array([b.x, b.y]))).astype(int)
                if b.holder > 0:                                    # ring around whoever has it
                    cv2.circle(right, (x, y), 15, BALL_BGR, 3, cv2.LINE_AA)
                else:
                    cv2.circle(right, (x, y), 6, BALL_BGR, -1, cv2.LINE_AA)
        canvas = np.full((left.shape[0], left.shape[1] + right.shape[1], 3), 255, np.uint8)
        canvas[:, :left.shape[1]] = left
        top = (left.shape[0] - right.shape[0]) // 2
        canvas[top:top + right.shape[0], left.shape[1]:] = right
        cv2.rectangle(canvas, (0, 0), (left.shape[1], 30), (0, 0, 0), -1)
        cv2.putText(canvas, f"t={frame / fps:7.2f}s  {'court ok' if court_ok else 'NO COURT'}", (10, 21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        if western_team is not None:
            x0 = left.shape[1] + 20
            for i, (label, c) in enumerate([("Western", WESTERN_BGR), ("Opponent", OTHER_BGR)]):
                cv2.circle(canvas, (x0 + 160 * i, 30), 9, c, -1, cv2.LINE_AA)
                cv2.putText(canvas, label, (x0 + 160 * i + 15, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1,
                            cv2.LINE_AA)
            cv2.putText(canvas, "hollow = hidden, spot filled in", (x0 + 340, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (60, 60, 60), 1, cv2.LINE_AA)
        if writer is None:
            out.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (canvas.shape[1], canvas.shape[0]))
        writer.write(canvas)
        if k % 200 == 0:
            print(f"\rdrawing {k}/{n} frames", end="", flush=True)
    cap.release()
    if writer is not None:
        writer.release()
    print(f"\rdrew {n} frames        ")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--video", required=True, help="Game segment mp4")
    p.add_argument("--start", type=float, default=0.0, help="Start time in seconds")
    p.add_argument("--seconds", type=float, default=60.0, help="How many seconds")
    p.add_argument("--players", default=PLAYER_WEIGHTS, help="Player detector weights")
    p.add_argument("--court", default=COURT_WEIGHTS, help="Court keypoint weights")
    p.add_argument("--conf", type=float, default=0.4, help="How sure the detector has to be to start a new player")
    p.add_argument("--team", default=team_model.WEIGHTS, help="Jersey network weights")
    p.add_argument("--western", choices=["light", "dark"], default=None,
                   help="Which jersey Western wore (default: light at home, dark away, from the folder name)")
    p.add_argument("--reuse", action="store_true", help="Use the saved positions file instead of running the models")
    p.add_argument("--no-video", action="store_true", help="Only write the data files")
    args = p.parse_args(argv)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"can't open {args.video}", file=sys.stderr)
        return 2
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    first = int(round(args.start * fps))
    n = min(int(round(args.seconds * fps)), total - first)
    if n <= 0:
        print(f"nothing to read at {args.start:.0f}s, the segment is shorter than that", file=sys.stderr)
        return 2
    game, seg = game_and_segment(args.video)
    name = f"g{game}_s{seg}_t{args.start:.0f}-{(first + n) / fps:.0f}"
    pos_path = Path("data/positions") / f"{name}.parquet"

    if args.reuse and pos_path.exists():
        positions = pd.read_parquet(pos_path)
        print(f"using {pos_path}")
    else:
        for w in (args.players, args.court, args.team):
            if not Path(w).exists():
                print(f"weights not found: {w}", file=sys.stderr)
                return 2
        positions, fps, first, n = detect(args, Path("data/calibration") / f"{name}.parquet")
        pos_path.parent.mkdir(parents=True, exist_ok=True)
        positions.to_parquet(pos_path, index=False)
        print(f"wrote {pos_path}")

    western = args.western or western_jersey(args.video)
    print(f"Western in {western} jerseys" if western else "couldn't tell which team is Western, pass --western")
    boxes, tracks = build(positions, fps, western)
    trk_path = pos_path.with_name(f"{name}_players.parquet")
    tracks.to_parquet(trk_path, index=False)
    report(boxes, tracks, fps)
    print(f"wrote {trk_path}")
    if not args.no_video:
        out = Path("data/game_clips") / f"{name}.mp4"
        ball_path = pos_path.with_name(f"{name}_ball.parquet")       # from ball_track.py, only fits this exact run
        ball = pd.read_parquet(ball_path) if args.reuse and ball_path.exists() else None
        render(args.video, out, positions, boxes, tracks, fps, first, n, ball)
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
