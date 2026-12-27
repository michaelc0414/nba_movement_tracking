"""Follow the ball through a clip and work out who has it.

Run game_clip.py on the stretch first. Then:

1. Detect. The ball model gives every spot that might be the ball, even weak ones.
2. Path. A ball can't teleport, so instead of trusting each frame alone this picks
   the one path through the whole clip that scores best (dynamic programming).
   Distances are measured as directions from the camera, so a pan isn't movement.
3. Handler. The camera is turned into a 3D one (camera3d.py). For each player that
   says how high and how far to the side the ball would be if it was at their
   depth. The whole clip is solved together again (Viterbi, a hidden Markov
   model), so the ball has to stay with someone to count as theirs.
   It also remembers which team had it, and needs more proof for a turnover than a pass.
4. Events. Stretches in the air become passes, turnovers and shots. A shot is one
   where the ball gets to the rim, checked by fitting a 3D arc with gravity:
   the ball has to go above the rim and come down to it.

Writes next to the positions file:
    <name>_ball.parquet     one row per frame: frame, time_s, px, py (pixels), conf, seen,
                            holder (player number, 0 = nobody, -1 = a ref), team, x, y (feet on the floor)
    <name>_events.csv       possessions, passes, turnovers and shots with times and spots
The ball's x, y is its holder's feet. In the air it moves in a straight line
from the last holder to the next one, or to the rim on a shot.

Usage:
    python scripts/ball_track.py g3708160_s03_t60-120 --video "<path to Segment 3.mp4>"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from camera3d import RIMS, full_camera, position, rays  # noqa: E402
from player_tracks import build  # noqa: E402

WEIGHTS = "runs/detect/wwu/ball_v1/weights/best.pt"
MIN_CONF = 0.05         # weak spots are kept, the path decides
TYPICAL_FT = 75.0       # turns an angle from the camera into rough feet
BALL_SPEED = 30.0       # ft/s, ordinary speed. Faster costs more
MAX_BALL_SPEED = 75.0   # ft/s, never faster than this
SPOT_FT = 0.6           # wobble in the ball's spot
MAX_HIDDEN_S = 1.5      # longest the path can go without seeing the ball before it starts over
HIDE_COST = 0.6         # per 30 fps frame without a spot
RESTART_COST = 14.0     # giving up on the path and starting somewhere else

AIR_COST = 1.2          # per frame, being near nobody
CHANGE_COST = 6.0       # the ball changing hands, or leaving them
TURNOVER_COST = 10.0    # extra when the other team ends up with it. Free once the ball gets to the rim
HIDDEN_WEIGHT = 0.15    # a filled in ball spot is only a hint about who has it
DEAD_S = 1.0            # a ref has to have it this long, otherwise it just went past them
MIN_HOLD_S = 0.2        # shorter than this isn't a possession, the ball went past them
RIM_FT = 2.0            # how close the ball has to look to the rim to be a shot
SHOT_PEAK_FT = 10.8     # and how high its arc has to go
LONG_FT = 12.0          # past this distance the shot limits loosen in step with the distance
RELEASE_S = 0.4         # the ball can leave the hands this long after the model says it did
CLOSE_FT = 6.0          # this close to the basket, getting it to the rim is enough to call it a shot
LOB_S = 0.3             # a teammate has it this soon after it gets to the rim: a lob, not a rebound
UNSURE_S = 3.0          # losing it and getting it back this fast means the model lost track
AFTER_SHOT_S = 4.0      # a change of team this soon after the ball was at the rim isn't a turnover
GRAVITY = 32.2          # ft/s^2
OUT_FT = 0.5            # a holder this far past a line is throwing it in
REF = -1                # holder code for a ref: the ball is dead


def detect(video: str, first: int, n: int, weights: str) -> pd.DataFrame:
    from ultralytics import YOLO
    model, cap = YOLO(weights), cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    rows, k = [], 0
    while k < n:
        imgs = [im for ok, im in (cap.read() for _ in range(min(8, n - k))) if ok]
        if not imgs:
            break
        for r in model.predict(imgs, imgsz=1280, conf=MIN_CONF, verbose=False):
            for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                rows.append((first + k, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1], float(c)))
            k += 1
    cap.release()
    return pd.DataFrame(rows, columns=["frame", "px", "py", "w", "h", "conf"])


def best_path(spots: pd.DataFrame, fps: float) -> pd.DataFrame:
    """The chain of spots (at most one per frame) with the best total score. spots needs
    frame, shot, conf and the ray columns dx, dy, dz."""
    s = spots.sort_values("frame").reset_index(drop=True)
    f, shot = s["frame"].to_numpy(), s["shot"].to_numpy()
    d = s[["dx", "dy", "dz"]].to_numpy()
    reward = np.log(s["conf"].to_numpy() / 0.05)
    hide, reach = HIDE_COST * 30 / fps, int(MAX_HIDDEN_S * fps)
    score, back = reward.copy(), np.full(len(s), -1)
    best_so_far, best_i = 0.0, -1            # best finished path before this frame
    i = 0
    while i < len(s):
        j = i
        while j < len(s) and f[j] == f[i]:
            j += 1
        lo = np.searchsorted(f, f[i] - reach)
        prev = np.arange(lo, i)[shot[lo:i] == shot[i]]
        for k in range(i, j):
            if best_i >= 0 and best_so_far - RESTART_COST > 0:
                score[k], back[k] = reward[k] + best_so_far - RESTART_COST, best_i
            if len(prev) == 0:
                continue
            gap = f[k] - f[prev]
            ft = np.linalg.norm(d[prev] - d[k], axis=1) * TYPICAL_FT
            speed = np.maximum(ft - SPOT_FT, 0) / (gap / fps)
            step = score[prev] - 0.5 * (speed / BALL_SPEED) ** 2 - hide * (gap - 1)
            step[speed > MAX_BALL_SPEED] = -np.inf
            m = int(step.argmax())
            if step[m] + reward[k] > score[k]:
                score[k], back[k] = step[m] + reward[k], prev[m]
        m = i + int(score[i:j].argmax())
        if score[m] > best_so_far:
            best_so_far, best_i = score[m], m
        i = j
    keep, k = [], best_i
    while k >= 0:
        keep.append(k)
        k = back[k]
    return s.iloc[keep[::-1]].reset_index(drop=True)


def fill_path(path: pd.DataFrame, frames: np.ndarray, fps: float) -> pd.DataFrame:
    """One row per frame, short hidden stretches filled in along the direction the ball was going."""
    out = pd.DataFrame({"frame": frames}).merge(path, on="frame", how="left")
    out["seen"] = out["conf"].notna()
    at = np.flatnonzero(out["seen"])
    cols = ["dx", "dy", "dz"]
    v = out[cols].to_numpy()
    shot = out["shot"].to_numpy()
    for a, b in zip(at, at[1:]):
        ft = np.linalg.norm(v[b] - v[a]) * TYPICAL_FT
        if 1 < b - a <= MAX_HIDDEN_S * fps and shot[a] == shot[b] and ft < MAX_BALL_SPEED * (b - a) / fps:
            t = np.arange(1, b - a)[:, None] / (b - a)
            v[a + 1:b] = v[a] * (1 - t) + v[b] * t
    out[cols] = v / np.linalg.norm(v, axis=1, keepdims=True)
    return out


def hold_cost(cam: np.ndarray, ray: np.ndarray, feet: np.ndarray) -> np.ndarray:
    """How badly the ball fits in each player's hands, 0 is perfect. feet is (n, 2) on the floor.

    Puts the ball at each player's distance from the camera, then asks how high and how far to
    the side it is. Overhead is possible but less likely. A dribble gets further out near the floor."""
    away = feet - cam[:2]
    flat = np.linalg.norm(away, axis=1)
    u = away / flat[:, None]
    ahead = u @ ray[:2]
    ball = cam + ray * (flat / np.maximum(ahead, 1e-6))[:, None]
    side = np.abs((ball[:, 0] - feet[:, 0]) * u[:, 1] - (ball[:, 1] - feet[:, 1]) * u[:, 0])
    z = ball[:, 2]
    arm = np.interp(z, [0, 3, 7, 9], [2.2, 2.0, 1.6, 0.8])
    off = np.hypot(np.maximum(side - 0.5, 0) / arm, 0.5 * np.maximum(z - 6.5, 0) + np.maximum(-1.0 - z, 0))
    return np.minimum(off ** 2, 12.0)


def ref_spots(pos: pd.DataFrame, boxes: pd.DataFrame) -> pd.DataFrame:
    """Where the refs stand: people on the floor who weren't kept as players and look like refs."""
    kept = pd.MultiIndex.from_frame(pos[["frame", "track_id"]]).isin(
        pd.MultiIndex.from_frame(boxes[["frame", "track_id"]]))
    looks = (pos["p_ref"] + (pos["cls"] != 0)) / 2
    vote = looks.groupby([pos["shot"], pos["track_id"]]).transform("mean")
    r = pos[~kept & (vote > 0.5) & pos["on_court"] & (pos["track_id"] >= 0)]
    return r[["frame", "court_x", "court_y"]].rename(columns={"court_x": "x", "court_y": "y"})


def find_holder(ball: pd.DataFrame, tracks: pd.DataFrame, refs: pd.DataFrame, cam: np.ndarray, fps: float) -> np.ndarray:
    """Player number holding the ball in each frame, 0 when it's in the air or unknown, REF for a ref.

    There are two "in the air" states, one per team that touched it last. That's how the model
    remembers whose ball it is, so a defender who only steps in front of the handler doesn't get
    credit: that would take two turnovers in a row. Once the ball gets to the rim it's anybody's."""
    ids = np.array(sorted(tracks["player"].unique()))
    names = tracks.groupby("player")["team"].first()
    side = np.array([0 if names[p] == "light" else 1 for p in ids])
    col = {p: i + 3 for i, p in enumerate(ids)}
    n, m = len(ball), len(ids) + 3                            # air (light), air (dark), ref, then players
    cost = np.full((n, m), 12.0)
    cost[:, :2] = AIR_COST
    by, ref_by = dict(tuple(tracks.groupby("frame"))), dict(tuple(refs.groupby("frame")))
    d = ball[["dx", "dy", "dz"]].to_numpy()
    for k, f in enumerate(ball["frame"]):
        g = by.get(f)
        if np.isnan(d[k, 0]):
            cost[k] = 0.0                                     # no idea where the ball is: nothing changes
            continue
        if g is not None:
            cost[k, [col[p] for p in g["player"]]] = hold_cost(cam, d[k], g[["x", "y"]].to_numpy())
        if f in ref_by:
            cost[k, 2] = hold_cost(cam, d[k], ref_by[f][["x", "y"]].to_numpy()).min()
    cost *= np.where(ball["seen"], 1.0, HIDDEN_WEIGHT)[:, None] * 30 / fps

    # move[i, j] is what it costs to go from state i to state j
    half = CHANGE_COST / 2
    other = side[:, None] != side[None]
    move = np.zeros((m, m))
    move[:2, :2] = TURNOVER_COST * (1 - np.eye(2))
    move[:2, 2] = move[2, :2] = half
    move[2, 3:] = move[3:, 2] = CHANGE_COST + 1.0
    for t in (0, 1):
        move[t, 3:] = half + TURNOVER_COST * (side != t)
        move[3:, t] = half + TURNOVER_COST * (side != t)
    move[3:, 3:] = CHANGE_COST + 1.0 + TURNOVER_COST * other
    move[np.arange(m), np.arange(m)] = 0.0
    at_rim = move.copy()
    at_rim[:2, :2] = 0.0
    near = np.nan_to_num(rim_gap(cam, d), nan=99.0).min(1) < RIM_FT
    shot = ball["shot"].ffill().bfill().to_numpy()

    total, back = cost[0].copy(), np.zeros((n, m), int)
    for k in range(1, n):
        step = np.zeros((m, m)) if shot[k] != shot[k - 1] else at_rim if near[k] else move
        through = total[:, None] + step
        back[k] = through.argmin(0)
        total = through.min(0) + cost[k]
    state = np.zeros(n, int)
    state[-1] = int(total.argmin())
    for k in range(n - 1, 0, -1):
        state[k - 1] = back[k, state[k]]
    return np.r_[0, 0, REF, ids][state]


def _runs(v: np.ndarray) -> list[tuple[int, int, int]]:
    edges = np.flatnonzero(np.diff(v)) + 1
    return [(a, b, int(v[a])) for a, b in zip(np.r_[0, edges], np.r_[edges, len(v)])]


def rim_gap(cam: np.ndarray, d: np.ndarray) -> np.ndarray:
    """How close each ray passes to each rim, in feet (n, 2)."""
    to = RIMS - cam
    along = d @ to.T
    return np.sqrt(np.maximum((to ** 2).sum(1)[None] - along ** 2, 0))


def fit_shot(cam: np.ndarray, d: np.ndarray, t: np.ndarray, start: np.ndarray, rim: int, end: float) -> dict:
    """The best shot from this player to this rim, given what the camera saw.

    In the air the ball only feels gravity, so 6 numbers (where it left the hand and how fast)
    explain every frame. Each frame says the ball is somewhere on one ray. One camera can't tell
    how fast it's coming toward it, so the two ends are held loosely: the shooter, about 7 feet up,
    and the rim at time end. If it really was a shot, all of that fits at once."""
    fall = np.array([0, 0, -GRAVITY / 2])
    rows, want = [], []
    for ray, ti in zip(d, t):
        side = np.array([[0, -ray[2], ray[1]], [ray[2], 0, -ray[0]], [-ray[1], ray[0], 0]]) / 0.15   # cross product
        rows.append(np.hstack([side, side * ti]))
        want.append(side @ (cam - fall * ti * ti))
    hand = np.diag([1 / 1.5, 1 / 1.5, 1 / 2.0])
    rows += [np.hstack([hand, np.zeros((3, 3))]), np.hstack([np.eye(3), np.eye(3) * end])]
    want += [hand @ np.r_[start, 7.0], RIMS[rim] - fall * end * end]
    sol = np.linalg.lstsq(np.vstack(rows), np.concatenate(want), rcond=None)[0]
    p, v = sol[:3], sol[3:]
    path = p + v * t[:, None] + np.outer(t ** 2, fall)
    look = path - cam
    look /= np.linalg.norm(look, axis=1, keepdims=True)
    return dict(view=float(np.sqrt(np.mean(np.sum((look - d) ** 2, axis=1))) * TYPICAL_FT),
                rim=float(np.linalg.norm(p + v * end + fall * end * end - RIMS[rim])),
                start=float(np.hypot(*(p[:2] - start))), down=float(GRAVITY * end - v[2]),
                peak=float(p[2] + max(v[2], 0) ** 2 / (2 * GRAVITY)))


def find_shot(cam: np.ndarray, d: np.ndarray, seen: np.ndarray, gap: np.ndarray, start: np.ndarray,
              fps: float) -> tuple[int, int, float] | None:
    """Was this flight a shot? Index 0 is the last frame in the hands. Returns the frame it got to
    the rim, which rim, and how high it went."""
    best = None
    for k in np.flatnonzero(gap.min(1) < RIM_FT):
        rim = int(gap[k].argmin())
        # one camera is worse at judging depth on a long flight, so a three gets more slack than a layup
        slack = max(1.0, np.hypot(*(start - RIMS[rim, :2])) / LONG_FT)
        f = None
        for let_go in range(0, int(RELEASE_S * fps) + 1, max(int(0.1 * fps), 1)):
            # a shooter's hands carry the ball up for a moment before gravity takes over
            use = np.arange(let_go + 1, k + 1)
            use = use[seen[use]]
            if k <= 2.5 * fps and len(use) >= 5:
                f = fit_shot(cam, d[use], (use - let_go) / fps, start, rim, (k - let_go) / fps)
                if f["view"] < 0.15 and f["start"] < 3 * slack and f["rim"] < RIM_FT * slack:
                    break                                     # the earliest release that explains the flight
        if f is None:
            continue
        # it has to come down into the rim, so it has to go above it first. Passes that cross
        # in front of the rim don't
        if (f["view"] < 0.3 and f["rim"] < RIM_FT * slack and f["start"] < 3 * slack
                and f["down"] > 4 and f["peak"] > SHOT_PEAK_FT):
            if best is None or f["rim"] < best[0]:
                best = (f["rim"], k, rim, f["peak"])
    return best[1:] if best else None


def out_of_bounds(x: float, y: float) -> bool:
    return x < -OUT_FT or x > 50 + OUT_FT or y < -OUT_FT or y > 94 + OUT_FT


def find_events(ball: pd.DataFrame, holder: np.ndarray, tracks: pd.DataFrame, cam: np.ndarray, fps: float,
                ) -> tuple[pd.DataFrame, np.ndarray]:
    """Possessions, and what happened between them."""
    holder, seen = holder.copy(), ball["seen"].to_numpy()
    for a, b, p in _runs(holder):
        need = DEAD_S if p == REF else MIN_HOLD_S
        if p and (b - a < need * fps or seen[a:b].sum() < 0.1 * fps):
            holder[a:b] = 0
    team = tracks.groupby("player")["team"].first()
    spot = tracks.set_index(["player", "frame"])[["x", "y"]]
    frames, d = ball["frame"].to_numpy(), ball[["dx", "dy", "dz"]].to_numpy()
    gap = np.nan_to_num(rim_gap(cam, d), nan=99.0)
    # the same player picking it back up is one possession, unless it went to the rim in between
    holds: list[list[int]] = []
    for a, b, p in _runs(holder):
        if not p:
            continue
        if holds and holds[-1][2] == p and a - holds[-1][1] < fps and gap[holds[-1][1]:a + 1].min() > RIM_FT:
            holds[-1][1] = b
        else:
            holds.append([a, b, p])

    # the other team has it for a moment and then it's back: far more likely that the handler was
    # hidden or missing a box than two turnovers in a row
    i = 1
    while i < len(holds) - 1:
        before, p = holds[i - 1][2], holds[i][2]
        j = i
        while j < len(holds) and holds[j][2] > 0 and p > 0 and team[holds[j][2]] == team[p]:
            j += 1
        if (before > 0 and p > 0 and i < j < len(holds) and holds[j][2] > 0 and team[before] != team[p]
                and holds[j][0] - holds[i - 1][1] < UNSURE_S * fps and gap[holds[i - 1][1]:holds[j][0]].min() > RIM_FT):
            for a, b, _ in holds[i:j]:
                holder[a:b] = 0
            del holds[i:j]
        else:
            i += 1

    def where(p: int, k: int) -> tuple[float, float]:
        s = spot.loc[p]
        return tuple(float(v) for v in s.iloc[np.abs(s.index.to_numpy() - frames[k]).argmin()].round(1))

    def shot(p: int, k: int, at: int, rim: int, **more) -> dict:
        x, y = where(p, k)
        return dict(event="shot", start=frames[k] / fps, end=frames[at] / fps, player=p, team=team[p], x=x, y=y,
                    rim="left" if rim == 0 else "right",
                    shot_ft=round(float(np.hypot(x - RIMS[rim, 0], y - RIMS[rim, 1])), 1), **more)

    rows = []
    for i, (a, b, p) in enumerate(holds):
        c, e, q = holds[i + 1] if i + 1 < len(holds) else (len(holder), len(holder), 0)
        if p == REF:
            rows.append(dict(event="dead ball", start=frames[a] / fps, end=frames[b - 1] / fps, player=0))
            continue
        x0, y0 = where(p, a)
        rows.append(dict(event="throw in" if out_of_bounds(x0, y0) else "hold", start=frames[a] / fps,
                         end=frames[b - 1] / fps, player=p, team=team[p], x=x0, y=y0))
        x, y = where(p, b - 1)
        outside = out_of_bounds(x, y)
        near, inside = gap[b - 1:c], gap[a:b].copy()
        if rows and len(rows) > 1 and rows[-2]["event"] in ("shot", "after a shot"):
            # a rebound starts at the rim. It's only a new shot if they bring it back up
            left = np.flatnonzero(inside.min(1) > 2 * RIM_FT)
            inside[:left[0] if len(left) else len(inside)] = 99.0
        # still in their hands at the rim: a dunk, a tip or a layup
        if not outside and inside.min() < RIM_FT:
            k = int(inside.min(1).argmin())
            rim = int(inside[k].argmin())
            if np.hypot(*(np.array(where(p, a + k)) - RIMS[rim, :2])) < CLOSE_FT:
                rows.append(shot(p, a + k, a + k, rim, kind="at the rim"))
                continue
        got = None if outside else find_shot(cam, d[b - 1:c], seen[b - 1:c], near, np.array([x, y]), fps)
        # a lob looks just like a shot until a teammate has it in their hands at the rim
        if got and q > 0 and q != p and team[q] == team[p] and c - (b - 1 + got[0]) < LOB_S * fps:
            if gap[c:e].min() < RIM_FT and np.hypot(*(np.array(where(q, c)) - RIMS[got[1], :2])) < CLOSE_FT:
                got = None
        if got:
            k, rim, high = got
            rows.append(shot(p, b - 1, b - 1 + k, rim, kind="shot", peak_ft=round(high, 1)))
            continue
        # let go right under the basket and up to the rim: too short a flight to fit an arc to
        if not outside and near[:int(0.7 * fps)].min(initial=99.0) < RIM_FT and inside.max() < 99.0:
            k = int(near[:int(0.7 * fps)].min(1).argmin())
            rim = int(near[k].argmin())
            if np.hypot(x - RIMS[rim, 0], y - RIMS[rim, 1]) < CLOSE_FT and not (q > 0 and team[q] == team[p] and c - b < k + 2):
                rows.append(shot(p, b - 1, b - 1 + k, rim, kind="at the rim"))
                continue
        if q > 0 and q != p:
            kind = "pass" if team[p] == team[q] else "turnover"        # a pass can cover an unsure stretch
            if kind == "turnover" and gap[max(c - int(AFTER_SHOT_S * fps), 0):b if outside else c].min(initial=99.0) < RIM_FT:
                kind = "after a shot"                          # a rebound or a made basket, not a turnover
            rows.append(dict(event=kind, start=frames[b - 1] / fps, end=frames[min(c, len(frames) - 1)] / fps,
                             player=p, team=team[p], to_player=q, x=x, y=y))
    return pd.DataFrame(rows), holder


def place_ball(ball: pd.DataFrame, holder: np.ndarray, events: pd.DataFrame, tracks: pd.DataFrame,
               fps: float) -> np.ndarray:
    """Floor spot for every frame: the holder's feet, straight lines in between."""
    spot = tracks.set_index(["player", "frame"])[["x", "y"]]
    frames = ball["frame"].to_numpy()
    xy = np.full((len(ball), 2), np.nan)
    for k, p in enumerate(holder):
        if p > 0 and (p, frames[k]) in spot.index:
            xy[k] = spot.loc[(p, frames[k])].to_numpy()
    if len(events):
        for e in events[events["event"] == "shot"].itertuples():
            k = int(round(e.end * fps)) - frames[0]
            if 0 <= k < len(xy) and np.isnan(xy[k, 0]):
                xy[k] = RIMS[0 if e.rim == "left" else 1][:2]
    at = np.flatnonzero(~np.isnan(xy[:, 0]))
    shot = ball["shot"].ffill().bfill().to_numpy()
    for a, b in zip(at, at[1:]):
        if 1 < b - a <= 4 * fps and shot[a] == shot[b]:
            t = np.arange(1, b - a)[:, None] / (b - a)
            xy[a + 1:b] = xy[a] * (1 - t) + xy[b] * t
    return xy


def follow_ball(spots: pd.DataFrame, calib: pd.DataFrame, tracks: pd.DataFrame, refs: pd.DataFrame, fps: float,
                w: int = 1280, h: int = 720) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Everything after detection. calib is the per frame court fit from court_track.py."""
    calib = calib[calib["ok"]].set_index("frame")
    P = {f: full_camera(r.reshape(3, 3), w, h)
         for f, r in zip(calib.index, calib[[f"h{i // 3}{i % 3}" for i in range(9)]].to_numpy())}
    cam = np.median([position(p) for p in P.values()], axis=0)
    s = spots[spots["frame"].isin(P)].copy()
    d = np.array([rays(P[f], np.array([x, y]))[0] for f, x, y in zip(s["frame"], s["px"], s["py"])]).reshape(-1, 3)
    s["dx"], s["dy"], s["dz"] = d.T
    s["shot"] = calib["shot"].reindex(s["frame"]).to_numpy()
    frames = np.arange(min(P), max(P) + 1)
    ball = fill_path(best_path(s, fps), frames, fps)
    ball["shot"] = calib["shot"].reindex(frames).to_numpy()
    # pixels for the filled in frames too
    for k in np.flatnonzero(~ball["seen"] & ball["dx"].notna()):
        f = ball.at[k, "frame"]
        if f in P:
            q = P[f][:, :3] @ ball.loc[k, ["dx", "dy", "dz"]].to_numpy(float)
            ball.loc[k, ["px", "py"]] = q[:2] / q[2]
    holder = find_holder(ball, tracks, refs, cam, fps)
    events, holder = find_events(ball, holder, tracks, cam, fps)
    ball["time_s"], ball["holder"] = ball["frame"] / fps, holder
    ball["team"] = pd.Series(holder).map(tracks.groupby("player")["team"].first()).to_numpy()
    ball[["x", "y"]] = place_ball(ball, holder, events, tracks, fps)
    return ball, events


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("clip", help="Clip name in data/positions, like g3708160_s03_t60-120")
    p.add_argument("--video", required=True, help="The segment mp4 the clip came from")
    p.add_argument("--weights", default=WEIGHTS, help="Ball detector weights")
    args = p.parse_args(argv)
    folder = Path("data/positions")
    calib_path = Path("data/calibration") / f"{args.clip}.parquet"
    for path in (folder / f"{args.clip}.parquet", calib_path, Path(args.video), Path(args.weights)):
        if not path.exists():
            print(f"not found: {path}" + (", rerun game_clip.py on that stretch" if path == calib_path else ""),
                  file=sys.stderr)
            return 2
    pos, calib = pd.read_parquet(folder / f"{args.clip}.parquet"), pd.read_parquet(calib_path)
    fps = float((pos["frame"] / pos["time_s"].replace(0, np.nan)).median())
    boxes, tracks = build(pos, fps)
    spots = detect(args.video, int(calib["frame"].min()), len(calib), args.weights)
    ball, events = follow_ball(spots, calib, tracks, ref_spots(pos, boxes), fps)
    ball.drop(columns=["dx", "dy", "dz"]).to_parquet(folder / f"{args.clip}_ball.parquet", index=False)
    events.round(2).to_csv(folder / f"{args.clip}_events.csv", index=False)
    print(f"ball seen on {ball['seen'].mean():.0%} of frames, placed on the floor on {ball['x'].notna().mean():.0%}, "
          f"in someone's hands on {(ball['holder'] > 0).mean():.0%}")
    print(events["event"].value_counts().to_string())
    print(f"wrote {folder / args.clip}_ball.parquet and _events.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
