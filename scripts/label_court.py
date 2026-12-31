"""Click court landmarks on sampled frames, for training the court keypoint model.

The right panel is a court diagram with all 28 landmarks. The big red dot is
the one you're placing; click a dot on the diagram to switch to it. "Left",
"right", "near" and "far" are as the camera sees it (near = camera side).

After 4 or more clicks the tool works out the view and draws the whole court
on the frame in cyan. If the cyan lines sit on the real lines, your clicks
are right. Grey crosses are where the other landmarks should be; press f to
accept all of them, then drag any that are a little off.

Once a game has 8 finished frames (or prelabel_court.py has run on it), the
tool knows where its camera sits and uses that, so the court stays accurate even with no midcourt points in view.
The title says "camera known" when that's on. If you've placed 6 or more points
and the saved camera clearly doesn't fit them, the tool drops it for that frame
and says "camera ignored" instead.

Frames from prelabel_court.py open with the model's points already placed and
say CHECK MODEL POINTS. Fix any that are off, then press n.

Mouse:
    left click on the frame     place the current landmark
    left drag a placed point    move it
    right click a placed point  remove it
    left click on the diagram   choose which landmark to place

Keys:
    f            accept every grey cross that is inside the frame
    s or tab     skip to the next landmark
    [ / ]        previous / next landmark
    z            undo
    h            hide or show the court overlay
    x            no usable court in this frame (replay, close up, timeout); mark it and move on
    n or right   save, mark done, next frame
    p or left    save, previous frame
    j            jump to the first frame not done yet
    q            save and quit

Tips: lines hidden under a player's feet can still be clicked where they
would be. Skip landmarks you can't place within a few pixels; a missing
point is better than a wrong one.

Usage:
    python scripts/label_court.py
    python scripts/label_court.py --every 2      # only every other frame
    python scripts/label_court.py --list data/labeling/vanguard.txt
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from court_camera import camera_from_labels, fit_pose, game_of, is_mirrored  # noqa: E402
from ncaa_court import (COURT_LENGTH, COURT_WIDTH, KEYPOINT_DESC,  # noqa: E402
                        KEYPOINT_NAMES, KEYPOINT_XY, court_lines)

GRAB_PX = 9            # screen pixels to grab a placed point
DIAGRAM_PICK_FT = 5.0
# Flag a point whose reprojection error is above this. Good clicks land within
# about 5 px of the fit; a wrong landmark is usually off by 20 px or more.
WARN_ERR_PX = 10.0
# With this many points the clicks alone pin down the court. If the saved camera
# position then fits them clearly worse than a free fit, the camera is the thing
# that's wrong (prelabel_court.py can save a bad one where the model struggles).
FREE_FIT_POINTS = 6
CAMERA_WORSE_PX = 6.0

for _key in list(matplotlib.rcParams):
    if _key.startswith("keymap."):
        matplotlib.rcParams[_key] = []


def fit_homography(points: dict[str, tuple[float, float]]) -> np.ndarray | None:
    """Court feet -> image pixels, or None if the points can't pin down a plane."""
    if len(points) < 4:
        return None
    src = np.array([KEYPOINT_XY[n] for n in points], dtype=np.float64)
    dst = np.array([points[n] for n in points], dtype=np.float64)
    hull = cv2.convexHull(src.astype(np.float32))
    if cv2.contourArea(hull) < 30.0:   # all on one line, or bunched together
        return None
    H, _ = cv2.findHomography(src, dst, 0)
    return H


def project(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 2)


class CourtLabeler:
    """Matplotlib window: frame on the left, court diagram on the right."""

    def __init__(self, root: Path, start: str | None, every: int, only: Path | None = None) -> None:
        self.images = sorted((root / "images").glob("*.jpg"))[::every]
        if only:
            names = set(only.read_text().split())
            self.images = [p for p in self.images if p.stem in names]
        self.json_dir = root / "court" / "labels"
        self.json_dir.mkdir(parents=True, exist_ok=True)
        self.show_overlay = True
        self.drag: str | None = None
        self.lines = court_lines()
        self.cameras: dict[str, np.ndarray | None] = {}

        self.fig = plt.figure(figsize=(16, 7.6))
        self.ax = self.fig.add_axes((0.0, 0.05, 0.76, 0.88))
        self.ax.set_axis_off()
        self.dax = self.fig.add_axes((0.775, 0.30, 0.215, 0.45))
        self.fig.text(0.005, 0.012, "click: place   drag: move   right click: remove   f: accept crosses   "
                      "s: skip   [ ]: prev/next point   z: undo   h: overlay   x: no court   "
                      "n: next   p: back   j: first not done   q: quit", fontsize=8, color="#444")
        self.img_artist = None
        self._draw_diagram_base()

        self.idx = self._start_index(start)
        self._load()
        c = self.fig.canvas
        c.mpl_connect("button_press_event", self._on_press)
        c.mpl_connect("motion_notify_event", self._on_motion)
        c.mpl_connect("button_release_event", lambda _e: self._end_drag())
        c.mpl_connect("key_press_event", self._on_key)
        c.mpl_connect("close_event", lambda _e: self._save())

    # ---------- frame io ----------
    def _json(self, i: int) -> Path:
        return self.json_dir / f"{self.images[i].stem}.json"

    def _status(self, i: int) -> str | None:
        p = self._json(i)
        return json.loads(p.read_text()).get("status") if p.exists() else None

    def _first_open(self) -> int:
        for i in range(len(self.images)):
            if self._status(i) not in ("done", "no_court"):
                return i
        return len(self.images) - 1

    def _start_index(self, start: str | None) -> int:
        if start:
            for i, p in enumerate(self.images):
                if p.stem == start or p.name == start:
                    return i
            print(f"[warn] {start} not found, starting at the first open frame")
        return self._first_open()

    def _load(self) -> None:
        path = self.images[self.idx]
        img = plt.imread(path)
        self.h, self.w = img.shape[:2]
        self.points: dict[str, tuple[float, float]] = {}
        self.status: str | None = None
        self.from_model = False
        self.cam = self._camera()
        jp = self._json(self.idx)
        if jp.exists():
            data = json.loads(jp.read_text())
            self.points = {k: tuple(v) for k, v in data.get("points", {}).items() if k in KEYPOINT_XY}
            self.status = data.get("status")
            self.from_model = bool(data.get("from_model"))
        self.undo: list[dict] = []
        self.current = 0
        if self.img_artist is None:
            self.img_artist = self.ax.imshow(img)
        else:
            self.img_artist.set_data(img)
        self.ax.set_xlim(0, self.w)
        self.ax.set_ylim(self.h, 0)
        if self.fig.canvas.toolbar is not None:
            self.fig.canvas.toolbar.update()
        self._refit()
        self._advance(from_current=True)
        self._redraw()

    def _save(self) -> None:
        if not self.points and self.status is None and not self._json(self.idx).exists():
            return
        data = {"image": self.images[self.idx].name, "status": self.status,
                "points": {n: [round(x, 1), round(y, 1)] for n, (x, y) in self.points.items()}}
        if self.from_model and self.status is None:
            data["from_model"] = True   # untouched model points; prelabel_court.py may replace them
        self._json(self.idx).write_text(json.dumps(data, indent=1))

    def _go(self, step: int, status: str | None = None) -> None:
        if status is not None:
            if status == "done" and len(self.points) < 4:
                print("[warn] fewer than 4 points; this frame won't be used for training")
            self.status = status
        self._save()
        new = self.idx + step
        if new >= len(self.images):
            print("[info] that was the last frame")
            self._redraw()
            return
        self.idx = max(new, 0)
        self._load()

    # ---------- homography ----------
    def _camera(self) -> np.ndarray | None:
        """This game's camera position from your finished frames, else the one prelabel_court.py saved."""
        game = game_of(self.images[self.idx].stem)
        if self.cameras.get(game) is None:
            self.cameras[game] = camera_from_labels(self.json_dir, game, self.w, self.h)
            if self.cameras[game] is not None:
                print(f"[info] found the camera position for game {game}")
        saved = self.json_dir.parent / "model_cameras.json"
        if self.cameras[game] is None and saved.exists():
            cam = json.loads(saved.read_text()).get(game)
            return np.array(cam) if cam else None
        return self.cameras[game]

    def _refit(self) -> None:
        free = fit_homography(self.points)
        self.mirrored = free is not None and is_mirrored(free, np.array([KEYPOINT_XY[n] for n in self.points]))
        self.H = free
        self.cam_ignored = False
        if self.cam is not None and free is not None and not self.mirrored:
            names = list(self.points)
            court = np.array([KEYPOINT_XY[n] for n in names])
            px = np.array([self.points[n] for n in names], float)
            pose = fit_pose(self.cam, court, px, self.w, self.h)
            if pose is not None:
                free_err = np.hypot(*(project(free, court) - px).T).mean()
                if len(names) >= FREE_FIT_POINTS and pose[1].mean() > free_err + CAMERA_WORSE_PX:
                    self.cam_ignored = True
                else:
                    self.H = pose[0]
        self.errors: dict[str, float] = {}
        self.ghosts: dict[str, tuple[float, float]] = {}
        if self.H is None:
            return
        names = list(self.points)
        if len(names) > 4:
            proj = project(self.H, np.array([KEYPOINT_XY[n] for n in names]))
            for n, (px, py) in zip(names, proj):
                self.errors[n] = float(np.hypot(px - self.points[n][0], py - self.points[n][1]))
        unset = [n for n in KEYPOINT_NAMES if n not in self.points]
        if unset:
            proj = project(self.H, np.array([KEYPOINT_XY[n] for n in unset]))
            for n, (px, py) in zip(unset, proj):
                if 4 <= px <= self.w - 4 and 4 <= py <= self.h - 4:
                    self.ghosts[n] = (float(px), float(py))

    def _advance(self, from_current: bool = False) -> None:
        """Move to the next unplaced landmark, preferring ones predicted inside the frame."""
        n = len(KEYPOINT_NAMES)
        start = self.current if from_current else self.current + 1
        order = [(start + k) % n for k in range(n)]
        unset = [i for i in order if KEYPOINT_NAMES[i] not in self.points]
        if not unset:
            return
        if self.ghosts:
            inside = [i for i in unset if KEYPOINT_NAMES[i] in self.ghosts]
            if inside:
                self.current = inside[0]
                return
        self.current = unset[0]

    # ---------- events ----------
    def _tol(self) -> float:
        x0, x1 = self.ax.get_xlim()
        return GRAB_PX * abs(x1 - x0) / max(self.ax.get_window_extent().width, 1)

    def _nearest_placed(self, x: float, y: float) -> str | None:
        best, best_d = None, self._tol()
        for n, (px, py) in self.points.items():
            d = float(np.hypot(px - x, py - y))
            if d <= best_d:
                best, best_d = n, d
        return best

    def _push_undo(self) -> None:
        self.undo.append(copy.deepcopy(self.points))
        self.from_model = False

    def _on_press(self, e) -> None:
        tb = self.fig.canvas.toolbar
        if tb is not None and getattr(tb, "mode", ""):
            return
        if e.inaxes is self.dax and e.button == 1 and e.xdata is not None:
            # diagram axes: x = court length, y = court width
            d = [np.hypot(KEYPOINT_XY[n][1] - e.xdata, KEYPOINT_XY[n][0] - e.ydata) for n in KEYPOINT_NAMES]
            if min(d) <= DIAGRAM_PICK_FT:
                self.current = int(np.argmin(d))
                self._redraw()
            return
        if e.inaxes is not self.ax or e.xdata is None:
            return
        x, y = float(e.xdata), float(e.ydata)
        hit = self._nearest_placed(x, y)
        if e.button == 3:
            if hit is not None:
                self._push_undo()
                del self.points[hit]
                self.current = KEYPOINT_NAMES.index(hit)
                self._refit()
                self._redraw()
            return
        if e.button != 1:
            return
        self._push_undo()
        if hit is not None:
            self.drag = hit
            self.current = KEYPOINT_NAMES.index(hit)
            self._redraw()
            return
        self.points[KEYPOINT_NAMES[self.current]] = (x, y)
        self._refit()
        self._advance()
        self._redraw()

    def _on_motion(self, e) -> None:
        if self.drag is None or e.inaxes is not self.ax or e.xdata is None:
            return
        self.points[self.drag] = (float(e.xdata), float(e.ydata))
        self._refit()
        self._redraw()

    def _end_drag(self) -> None:
        if self.drag is not None:
            self.drag = None
            if self.undo and self.undo[-1] == self.points:
                self.undo.pop()

    def _on_key(self, e) -> None:
        k = e.key
        if k == "f" and self.ghosts:
            self._push_undo()
            self.points.update(self.ghosts)
            self._refit()
            self._advance(from_current=True)
        elif k in ("s", "tab"):
            self._advance()
        elif k == "]":
            self.current = (self.current + 1) % len(KEYPOINT_NAMES)
        elif k == "[":
            self.current = (self.current - 1) % len(KEYPOINT_NAMES)
        elif k == "z" and self.undo:
            self.points = self.undo.pop()
            self._refit()
        elif k == "h":
            self.show_overlay = not self.show_overlay
        elif k == "x":
            self._go(+1, status="no_court")
            return
        elif k in ("n", "right"):
            self._go(+1, status="done")
            return
        elif k in ("p", "left"):
            self._go(-1)
            return
        elif k == "j":
            self._save()
            self.idx = self._first_open()
            self._load()
            return
        elif k == "q":
            self._save()
            plt.close(self.fig)
            return
        else:
            return
        self._redraw()

    # ---------- drawing ----------
    def _draw_diagram_base(self) -> None:
        ax = self.dax
        for line in self.lines:
            ax.plot(line[:, 1], line[:, 0], color="#888", lw=0.8)
        ax.set_xlim(-4, COURT_LENGTH + 4)
        ax.set_ylim(-5, COURT_WIDTH + 5)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(COURT_LENGTH / 2, -4, "near sideline (camera)", ha="center", va="center", fontsize=7)
        ax.text(1, COURT_WIDTH + 3, "left end", fontsize=7)
        ax.text(COURT_LENGTH - 1, COURT_WIDTH + 3, "right end", fontsize=7, ha="right")
        self.diagram_dots = ax.scatter([KEYPOINT_XY[n][1] for n in KEYPOINT_NAMES],
                                       [KEYPOINT_XY[n][0] for n in KEYPOINT_NAMES], s=18, zorder=3)

    def _redraw(self) -> None:
        for artist in list(self.ax.lines) + list(self.ax.texts) + list(self.ax.collections):
            artist.remove()
        cur = KEYPOINT_NAMES[self.current]

        if self.show_overlay and self.H is not None:
            for line in self.lines:
                pts = project(self.H, line)
                ok = np.all(np.abs(pts) < 4 * max(self.w, self.h), axis=1)
                if ok.all():
                    self.ax.plot(pts[:, 0], pts[:, 1], color="#00e5ff", lw=1.0, alpha=0.75)
            if self.ghosts:
                g = np.array(list(self.ghosts.values()))
                self.ax.scatter(g[:, 0], g[:, 1], marker="+", s=60, c="#cccccc", lw=1.2)
            if cur in self.ghosts:
                gx, gy = self.ghosts[cur]
                self.ax.scatter([gx], [gy], marker="+", s=160, c="red", lw=2)

        for n, (x, y) in self.points.items():
            bad = self.errors.get(n, 0.0) > WARN_ERR_PX
            color = "#ff3030" if bad else "#30ff60"
            self.ax.scatter([x], [y], s=70 if n == cur else 28, facecolors="none",
                            edgecolors="yellow" if n == cur else color, lw=1.6)
            self.ax.text(x + 5, y - 5, str(KEYPOINT_NAMES.index(n)), color=color, fontsize=7)

        colors = ["#30c050" if n in self.points else "#bbbbbb" for n in KEYPOINT_NAMES]
        sizes = [18] * len(KEYPOINT_NAMES)
        colors[self.current] = "red"
        sizes[self.current] = 90
        self.diagram_dots.set_color(colors)
        self.diagram_dots.set_sizes(sizes)
        self.dax.set_title(f"{self.current}: {cur}\n{KEYPOINT_DESC[cur]}", fontsize=8)

        err = ""
        if self.errors:
            worst = max(self.errors, key=self.errors.get)
            err = f"   fit error mean {np.mean(list(self.errors.values())):.1f}px"
            if self.errors[worst] > WARN_ERR_PX:
                err += f", check point {KEYPOINT_NAMES.index(worst)} ({worst})"
        if self.mirrored:
            err = "   WRONG BASKET? left and right names look swapped"
        elif self.cam is not None and getattr(self, "cam_ignored", False):
            err += "   camera ignored (doesn't fit your points)"
        elif self.cam is not None:
            err += "   camera known"
        state = {"done": "DONE", "no_court": "NO COURT"}.get(
            self.status or "", "CHECK MODEL POINTS" if self.from_model else "open")
        self.ax.set_title(f"{self.idx + 1}/{len(self.images)}  {self.images[self.idx].stem}  [{state}]   "
                          f"{len(self.points)} points{err}", fontsize=10,
                          color="red" if self.mirrored else "black")
        self.fig.canvas.draw_idle()


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", type=Path, default=Path("data/labeling"))
    p.add_argument("--start", default=None, help="Image name to open first")
    p.add_argument("--every", type=int, default=1, help="Only label every Nth frame")
    p.add_argument("--list", type=Path, default=None, help="Text file of image names, to only label those")
    args = p.parse_args(argv)
    if not list((args.root / "images").glob("*.jpg")):
        print(f"no images in {args.root / 'images'}; run sample_frames.py first", file=sys.stderr)
        return 2
    CourtLabeler(args.root, args.start, max(args.every, 1), args.list)
    plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
