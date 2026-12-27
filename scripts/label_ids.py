"""Tag who's who in a short clip, then score how well the tracker kept them straight.

Run game_clip.py on the stretch first. This opens one frame every half second
with the found boxes drawn. Put the mouse over a player and press their number:

    1 2 3 4 5    the five in white
    6 7 8 9 0    the five in the other color (the other way around is fine too)
    r            not a player (ref, coach, bench): clears the tag

Pick any player for each number the first time, then keep that number on the
same person for the whole clip. Go by jersey number, not by where they stand.
Tags carry over from the frame before, so most frames only need a check. The
carrying is done by the tracker being tested, so look hard after screens and
rebounds: that's where it swaps people.

    drag         draw a box on a player the detector missed, then tag it
    right click  delete a box you drew
    n or right   this frame is right, save and go on
    p or left    go back
    q            save and quit

A substitute coming in would need an eleventh number, so use a stretch with no subs.

Writes data/labeling/ids/<clip name>.json.

Usage:
    python scripts/label_ids.py g3708160_s03_t60-120 --seconds 25 --video "<path to Segment 3.mp4>"
    python scripts/label_ids.py g3708160_s03_t60-120 --score
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

if __name__ == "__main__" and "--score" not in sys.argv:
    matplotlib.use("TkAgg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from player_tracks import build  # noqa: E402

KEYS = "1234567890"
COLORS = ["#1f77ff", "#00d0ff", "#7a5cff", "#00e08a", "#b8f000", "#ff3b30", "#ff9500", "#ffd60a", "#ff2dd4", "#a0522d"]
MIN_PX = 8

for _key in list(matplotlib.rcParams):
    if _key.startswith("keymap."):
        matplotlib.rcParams[_key] = []


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lt, rb = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), 2)
    area = lambda z: np.prod(z[:, 2:] - z[:, :2], 1)
    return inter / np.maximum(area(a)[:, None] + area(b)[None] - inter, 1e-6)


class IdLabeler:
    def __init__(self, video: str, positions: pd.DataFrame, out: Path, seconds: float, step: float) -> None:
        self.out = out
        fps = float((positions["frame"] / positions["time_s"]).median())
        first = int(positions["frame"].min())
        last = min(int(positions["frame"].max()), first + int(seconds * fps))
        self.frames = list(range(first, last + 1, max(int(round(step * fps)), 1)))
        self.truth: dict[str, dict[str, list[float]]] = {}
        if out.exists():
            self.truth = json.loads(out.read_text())["frames"]
        by = dict(tuple(positions.groupby("frame")))
        cap = cv2.VideoCapture(video)
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        self.imgs, self.dets = [], []
        want = set(self.frames)
        for f in range(first, last + 1):
            if not cap.grab():
                break
            if f in want:
                self.imgs.append(cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2RGB))
                g = by.get(f, positions.iloc[:0])
                self.dets.append([(int(r.track_id), [r.x1, r.y1, r.x2, r.y2]) for r in g.itertuples()])
        cap.release()
        self.frames = self.frames[:len(self.imgs)]
        self.start = self.temp = None
        self.mouse = (0.0, 0.0)
        self.fig = plt.figure(figsize=(14, 8.4))
        self.ax = self.fig.add_axes((0, 0.04, 1, 0.91))
        self.fig.text(0.005, 0.008, "mouse over a player, then:  1-5 white team   6-0 other team   r not a player   "
                      "|   drag: add a missed player   right click: delete one you drew   n: next   p: back   q: quit",
                      fontsize=9, color="#444")
        self.idx = next((i for i, f in enumerate(self.frames) if str(f) not in self.truth), len(self.frames) - 1)
        self._load()
        c = self.fig.canvas
        c.mpl_connect("button_press_event", self._press)
        c.mpl_connect("motion_notify_event", self._motion)
        c.mpl_connect("button_release_event", self._release)
        c.mpl_connect("key_press_event", self._key)

    def _load(self) -> None:
        """Boxes for this frame as [box, tracker ID, tag]. Saved tags win, otherwise carry from the frame before."""
        self.boxes = [[list(b), t, None] for t, b in self.dets[self.idx]]
        saved = self.truth.get(str(self.frames[self.idx]))
        if saved is not None:
            self._attach(saved)
        elif self.idx > 0 and str(self.frames[self.idx - 1]) in self.truth:
            prev = self.truth[str(self.frames[self.idx - 1])]
            tid = {}
            if prev and self.dets[self.idx - 1]:
                have = np.array([b for _, b in self.dets[self.idx - 1]])
                for tag, box in prev.items():
                    m = iou(np.array([box]), have)[0]
                    if m.max() > 0.9 and self.dets[self.idx - 1][int(m.argmax())][0] >= 0:
                        tid[self.dets[self.idx - 1][int(m.argmax())][0]] = tag
            for b in self.boxes:
                b[2] = tid.get(b[1])
        self._draw()

    def _attach(self, saved: dict[str, list[float]]) -> None:
        for tag, box in saved.items():
            m = iou(np.array([box]), np.array([b[0] for b in self.boxes]))[0] if self.boxes else np.zeros(0)
            if len(m) and m.max() > 0.98:
                self.boxes[int(m.argmax())][2] = tag
            else:
                self.boxes.append([list(box), -2, tag])       # one the user drew

    def _draw(self) -> None:
        self.ax.clear()
        self.ax.set_axis_off()
        self.ax.imshow(self.imgs[self.idx])
        for box, _, tag in self.boxes:
            c = COLORS[KEYS.index(tag)] if tag else "#bbbbbb"
            self.ax.add_patch(Rectangle(box[:2], box[2] - box[0], box[3] - box[1], fill=False, ec=c, lw=2.4 if tag else 0.8))
            if tag:
                self.ax.text(box[0], box[1] - 4, tag, color="black", fontsize=12, weight="bold",
                             bbox=dict(facecolor=c, pad=1.5, lw=0))
        self.ax.set_xlim(0, self.imgs[0].shape[1])
        self.ax.set_ylim(self.imgs[0].shape[0], 0)
        on = [b[2] for b in self.boxes if b[2]]
        missing = " ".join(k for k in KEYS if k not in on)
        state = "SAVED" if str(self.frames[self.idx]) in self.truth else "not checked"
        self.ax.set_title(f"{self.idx + 1}/{len(self.frames)}  [{state}]   tagged {len(on)} of 10"
                          + (f", not tagged: {missing} (fine if they're off camera)" if missing else ""), fontsize=11)
        self.fig.canvas.draw_idle()

    def _save(self) -> None:
        self.truth[str(self.frames[self.idx])] = {b[2]: [round(float(v), 1) for v in b[0]] for b in self.boxes if b[2]}
        self.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.out.with_suffix(".tmp")
        tmp.write_text(json.dumps({"frames": self.truth}))
        os.replace(tmp, self.out)

    def _under(self, x: float, y: float) -> list | None:
        hit = [b for b in self.boxes if b[0][0] <= x <= b[0][2] and b[0][1] <= y <= b[0][3]]
        # overlapping boxes: the one whose middle is closest to the mouse
        return min(hit, key=lambda b: abs((b[0][0] + b[0][2]) / 2 - x), default=None)

    def _press(self, e) -> None:
        if e.inaxes is not self.ax or getattr(self.fig.canvas.toolbar, "mode", ""):
            return
        if e.button == 3:
            b = self._under(e.xdata, e.ydata)
            if b is not None and b[1] == -2:
                self.boxes.remove(b)
                self._draw()
        elif e.button == 1:
            self.start = (e.xdata, e.ydata)
            self.temp = self.ax.add_patch(Rectangle(self.start, 0, 0, fill=False, ec="white", ls="--"))

    def _motion(self, e) -> None:
        if e.inaxes is not self.ax:
            return
        self.mouse = (e.xdata, e.ydata)
        if self.start:
            x, y = self.start
            self.temp.set_bounds(min(x, e.xdata), min(y, e.ydata), abs(e.xdata - x), abs(e.ydata - y))
            self.fig.canvas.draw_idle()

    def _release(self, e) -> None:
        start, self.start = self.start, None
        if start is None:
            return
        x, y = (e.xdata, e.ydata) if e.inaxes is self.ax else start
        if abs(x - start[0]) >= MIN_PX and abs(y - start[1]) >= MIN_PX:
            self.boxes.append([[min(x, start[0]), min(y, start[1]), max(x, start[0]), max(y, start[1])], -2, None])
        self._draw()

    def _key(self, e) -> None:
        if e.key in tuple(KEYS) or e.key == "r":
            b = self._under(*self.mouse)
            if b is None:
                return
            if e.key != "r":
                for o in self.boxes:                          # a person is only in one place
                    if o[2] == e.key:
                        o[2] = None
            b[2] = None if e.key == "r" else e.key
            self._draw()
        elif e.key in ("n", "right"):
            self._save()
            if self.idx + 1 < len(self.frames):
                self.idx += 1
            else:
                print("that was the last frame, press q")
            self._load()
        elif e.key in ("p", "left"):
            self.idx = max(self.idx - 1, 0)
            self._load()
        elif e.key == "q":
            if str(self.frames[self.idx]) in self.truth:
                self._save()
            plt.close(self.fig)


def score(truth: dict[str, dict[str, list[float]]], boxes: pd.DataFrame) -> dict[str, float]:
    """boxes needs frame, x1..y2, player and team (1 = white). Matches at half overlap or better."""
    pairs, n_true, n_pred, team_ok, switches, last = [], 0, 0, 0, 0, {}
    by = dict(tuple(boxes.groupby("frame")))
    for f in sorted(truth, key=int):
        tags, g = truth[f], by.get(int(f), boxes.iloc[:0])
        n_true, n_pred = n_true + len(tags), n_pred + len(g)
        if not tags or g.empty:
            continue
        m = iou(np.array(list(tags.values())), g[["x1", "y1", "x2", "y2"]].to_numpy())
        for i, j in zip(*linear_sum_assignment(-m)):
            if m[i, j] < 0.5:
                continue
            tag, r = list(tags)[i], g.iloc[j]
            pairs.append((tag, int(r["player"])))
            team_ok += int(r["team"] == int(tag in KEYS[:5]))
            switches += int(tag in last and last[tag] != r["player"])
            last[tag] = r["player"]
    if not pairs:
        return dict(found=0.0, false_boxes=float(n_pred), idf1=0.0, switches=0, team_right=0.0, checked=len(truth))
    # 1-5 may have been used for the colored team instead, what matters is that the two sides match
    team_ok = max(team_ok, len(pairs) - team_ok)
    # best one to one pairing of real people with tracker numbers over the whole clip
    t = pd.crosstab(*map(pd.Series, zip(*pairs))).to_numpy()
    r, c = linear_sum_assignment(-t)
    return dict(found=len(pairs) / n_true, false_boxes=(n_pred - len(pairs)) / len(truth),
                idf1=2 * t[r, c].sum() / (n_true + n_pred), switches=switches, team_right=team_ok / len(pairs),
                checked=len(truth))


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("clip", help="Clip name in data/positions, like g3708160_s03_t60-120")
    p.add_argument("--video", help="The segment mp4 the clip came from")
    p.add_argument("--seconds", type=float, default=25.0)
    p.add_argument("--step", type=float, default=0.5, help="Seconds between frames to tag")
    p.add_argument("--score", action="store_true", help="Score the tracker against your tags")
    args = p.parse_args(argv)
    pos_path, out = Path("data/positions") / f"{args.clip}.parquet", Path("data/labeling/ids") / f"{args.clip}.json"
    if not pos_path.exists():
        print(f"{pos_path} not found, run game_clip.py on that stretch first", file=sys.stderr)
        return 2
    pos = pd.read_parquet(pos_path)
    if args.score:
        if not out.exists():
            print("nothing tagged yet for this clip", file=sys.stderr)
            return 2
        boxes, _ = build(pos, float((pos["frame"] / pos["time_s"]).median()))
        s = score(json.loads(out.read_text())["frames"], boxes)
        print(f"checked frames        {s['checked']}\nplayers found         {s['found']:.1%}\n"
              f"false boxes per frame {s['false_boxes']:.2f}\nright team            {s['team_right']:.1%}\n"
              f"identity switches     {s['switches']}\nIDF1                  {s['idf1']:.3f}   "
              "(1 = every player keeps one number the whole way)")
        return 0
    if not args.video or not Path(args.video).exists():
        print("pass --video with the segment this clip came from", file=sys.stderr)
        return 2
    labeler = IdLabeler(args.video, pos, out, args.seconds, args.step)  # noqa: F841  matplotlib only holds it weakly, without a name the keys go dead
    plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
