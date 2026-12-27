"""Mark the ball on the frames whose players you already reviewed.

One drag per frame: draw a box around the ball and it saves and jumps to the
next frame. If you can't see the ball, press x. A top corner of the window
shows a zoomed view around your mouse, since the ball is only 10 to 25 pixels wide.

Labeling rules:
    box it     the game ball, held, dribbled, passed or shot. Fit the box snug.
    blurry     box the whole streak.
    half hidden behind a hand or body    box the part you can see.
    press x    you can't see it, or you'd only be guessing where it is.
    ignore     spare balls on racks, with ball kids, or on the sideline.

Frames come in an order that mixes the games, so if you stop partway every gym
is still covered.

Keys:
    x            no ball visible, next frame
    n or right   next frame (keeps what's there)
    p or left    previous frame
    d            remove this frame's answer
    j            jump to the first frame without an answer
    q            quit (everything is already saved)

Writes data/labeling/ball/labels.json: frame name -> [x1, y1, x2, y2] in
pixels, or null when the ball isn't visible. Player labels are never touched.

Usage:
    python scripts/label_ball.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import zlib
from pathlib import Path

import matplotlib

if __name__ == "__main__":
    matplotlib.use("TkAgg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

BALL_COLOR = "#39ff14"
MIN_PX = 4
ZOOM_HALF = 45      # the zoomed view shows this many pixels each way

for _key in list(matplotlib.rcParams):
    if _key.startswith("keymap."):
        matplotlib.rcParams[_key] = []


def mixed_order(stems: list[str]) -> list[str]:
    """Take one frame from each game in turn, so every stretch of the list covers every gym."""
    games: dict[str, list[str]] = {}
    for s in sorted(stems, key=lambda s: zlib.crc32(s.encode())):
        games.setdefault(s.split("_")[0], []).append(s)
    ranked = [(i / len(v), g, s) for g, v in games.items() for i, s in enumerate(v)]
    return [s for _, _, s in sorted(ranked)]


class BallLabeler:
    def __init__(self, root: Path) -> None:
        self.root = root
        reviewed = set((root / "players" / "reviewed.txt").read_text().split())
        skipped = root / "players" / "skipped.txt"
        if skipped.exists():
            reviewed -= set(skipped.read_text().split())
        self.stems = mixed_order([s for s in reviewed if (root / "images" / f"{s}.jpg").exists()])
        self.path = root / "ball" / "labels.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.labels: dict[str, list[float] | None] = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.start: tuple[float, float] | None = None
        self.rect: Rectangle | None = None

        self.fig = plt.figure(figsize=(14, 8.4))
        self.ax = self.fig.add_axes((0.0, 0.04, 1.0, 0.91))
        self.ax.set_axis_off()
        self.zoom = self.fig.add_axes((0.83, 0.68, 0.16, 0.16 * 14 / 8.4))
        self.zoom.set_xticks([])
        self.zoom.set_yticks([])
        self.fig.text(0.005, 0.008, "drag a box around the ball: saves and goes on   x: no ball visible   "
                      "n: next   p: back   d: clear   j: first undone   q: quit", fontsize=9, color="#444")
        self.idx = self._first_undone()
        self._load()
        c = self.fig.canvas
        c.mpl_connect("button_press_event", self._press)
        c.mpl_connect("motion_notify_event", self._motion)
        c.mpl_connect("button_release_event", self._release)
        c.mpl_connect("key_press_event", self._key)

    def _first_undone(self) -> int:
        return next((i for i, s in enumerate(self.stems) if s not in self.labels), len(self.stems) - 1)

    def _save(self) -> None:
        # write next to it, then swap, so a crash can't leave half a file
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.labels, indent=0, sort_keys=True))
        os.replace(tmp, self.path)

    def _load(self) -> None:
        stem = self.stems[self.idx]
        self.img = plt.imread(self.root / "images" / f"{stem}.jpg")
        self.h, self.w = self.img.shape[:2]
        for ax in (self.ax, self.zoom):
            for a in list(ax.images) + list(ax.patches) + list(ax.lines):
                a.remove()
            ax.imshow(self.img, interpolation="nearest" if ax is self.zoom else None)
        self.rect = None
        self.cross = self.zoom.plot([], [], "+", color=BALL_COLOR, ms=14, mew=1)[0]
        self.ax.set_xlim(0, self.w)
        self.ax.set_ylim(self.h, 0)
        self._zoom_at(self.w / 2, self.h / 2)
        box = self.labels.get(stem)
        if box:
            for ax in (self.ax, self.zoom):
                ax.add_patch(Rectangle(box[:2], box[2] - box[0], box[3] - box[1], fill=False, ec=BALL_COLOR, lw=1.8))
            self._zoom_at((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        state = "NOT DONE" if stem not in self.labels else "ball marked" if box else "no ball visible"
        self.ax.set_title(f"{self.idx + 1}/{len(self.stems)}  {stem}  [{state}]   |   done {len(self.labels)}, "
                          f"ball marked in {sum(v is not None for v in self.labels.values())}", fontsize=10)
        self.fig.canvas.draw_idle()

    def _zoom_at(self, x: float, y: float) -> None:
        self.zoom.set_xlim(x - ZOOM_HALF, x + ZOOM_HALF)
        self.zoom.set_ylim(y + ZOOM_HALF, y - ZOOM_HALF)
        self.cross.set_data([x], [y])

    def _go(self, step: int) -> None:
        if not 0 <= self.idx + step < len(self.stems):
            print(f"[info] end of the list, {len(self.labels)}/{len(self.stems)} done")
            step = 0
        self.idx += step
        self._load()

    def _answer(self, box: list[float] | None) -> None:
        self.labels[self.stems[self.idx]] = box
        self._save()
        self._go(+1)

    def _press(self, e) -> None:
        if e.inaxes is self.ax and e.button == 1 and not getattr(self.fig.canvas.toolbar, "mode", ""):
            self.start = (e.xdata, e.ydata)
            self.rect = self.ax.add_patch(Rectangle(self.start, 0, 0, fill=False, ec=BALL_COLOR, lw=1.5))

    def _motion(self, e) -> None:
        if e.inaxes is not self.ax:
            return
        self._zoom_at(e.xdata, e.ydata)
        # stay out of the way: top corner on the other side from the mouse
        left = 0.01 if e.xdata > 0.55 * self.w else 0.83 if e.xdata < 0.45 * self.w else None
        if left is not None:
            self.zoom.set_position((left, 0.68, 0.16, 0.16 * 14 / 8.4))
        if self.start and self.rect:
            (x, y) = self.start
            self.rect.set_bounds(min(x, e.xdata), min(y, e.ydata), abs(e.xdata - x), abs(e.ydata - y))
        self.fig.canvas.draw_idle()

    def _release(self, e) -> None:
        start, self.start = self.start, None
        if start is None:
            return
        if e.inaxes is self.ax:
            x1, x2 = sorted((start[0], e.xdata))
            y1, y2 = sorted((start[1], e.ydata))
            x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, self.w), min(y2, self.h)
            if x2 - x1 >= MIN_PX and y2 - y1 >= MIN_PX:
                self._answer([round(float(v), 1) for v in (x1, y1, x2, y2)])
                return
        self._load()        # a stray click or a drag off the picture changes nothing

    def _key(self, e) -> None:
        if e.key == "x":
            self._answer(None)
        elif e.key in ("n", "right"):
            self._go(+1)
        elif e.key in ("p", "left"):
            self._go(-1)
        elif e.key == "d":
            if self.labels.pop(self.stems[self.idx], "missing") != "missing":
                self._save()
            self._load()
        elif e.key == "j":
            self.idx = self._first_undone()
            self._load()
        elif e.key == "q":
            plt.close(self.fig)


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", type=Path, default=Path("data/labeling"))
    args = p.parse_args(argv)
    if not (args.root / "players" / "reviewed.txt").exists():
        print("no reviewed player frames yet, run label_players.py first", file=sys.stderr)
        return 2
    labeler = BallLabeler(args.root)  # noqa: F841  matplotlib only holds it weakly, without a name the keys go dead
    plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
