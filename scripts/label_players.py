"""Review and fix player and referee boxes on sampled frames.

Opens each frame with the prelabeled boxes drawn. Fix what's wrong, press n,
and the frame is saved and marked reviewed. Only reviewed frames go into the
training set, so you can stop any time and pick up where you left off.

Labeling rules:
    player   anyone playing in the game on the court, including in bounds passers
    referee  the officials on the floor
    no box   bench, coaches, cheerleaders, fans, camera crew, scorers table
    skip     dead ball frames like timeout huddles, where it's unclear who counts
             as on the court (press s). Skipped frames stay out of training.

Mouse:
    left drag on empty space   draw a new box (uses the current class)
    left drag inside a box     move it
    left drag a box corner     resize it
    right click a box          delete it

Keys:
    1 / 2        current class: player / referee (also changes the selected box)
    c            switch the selected box between player and referee
    d or delete  delete the selected box
    u            undo
    h            hide or show boxes
    n or right   save, mark reviewed, next frame
    s            skip this frame (keep it out of training), next frame
    p or left    save, previous frame
    j            jump to the first frame not reviewed or skipped yet
    q            save and quit

Use the magnifier in the toolbar to zoom in on small players; click it again
to go back to labeling.

Usage:
    python scripts/label_players.py
    python scripts/label_players.py --start g3704581_s03_f004410
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

CLASS_NAMES = ["player", "referee"]
CLASS_COLORS = ["#2f7dff", "#ff9f1a"]
SELECTED_COLOR = "#ffe600"
HANDLE_PX = 9      # how close (screen pixels) a click must be to grab a corner
MIN_BOX_PX = 6

for _key in list(matplotlib.rcParams):
    if _key.startswith("keymap."):
        matplotlib.rcParams[_key] = []


def read_yolo(path: Path, w: int, h: int) -> list[list[float]]:
    """YOLO txt -> [[cls, x1, y1, x2, y2], ...] in pixels."""
    boxes = []
    if path.exists():
        for line in path.read_text().splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            c, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:])
            boxes.append([c, (cx - bw / 2) * w, (cy - bh / 2) * h,
                          (cx + bw / 2) * w, (cy + bh / 2) * h])
    return boxes


def write_yolo(path: Path, boxes: list[list[float]], w: int, h: int) -> None:
    lines = []
    for c, x1, y1, x2, y2 in boxes:
        x1, x2 = sorted((min(max(x1, 0), w), min(max(x2, 0), w)))
        y1, y2 = sorted((min(max(y1, 0), h), min(max(y2, 0), h)))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        lines.append(f"{int(c)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                     f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


class PlayerLabeler:
    """Matplotlib window for fixing boxes one frame at a time."""

    def __init__(self, root: Path, start: str | None) -> None:
        self.images = sorted((root / "images").glob("*.jpg"))
        self.label_dir = root / "players" / "labels"
        self.label_dir.mkdir(parents=True, exist_ok=True)
        self.reviewed_path = root / "players" / "reviewed.txt"
        self.reviewed: set[str] = (set(self.reviewed_path.read_text().split())
                                   if self.reviewed_path.exists() else set())
        self.skipped_path = root / "players" / "skipped.txt"
        self.skipped: set[str] = (set(self.skipped_path.read_text().split())
                                  if self.skipped_path.exists() else set())
        self.cls = 0
        self.show_boxes = True
        self.drag: dict | None = None
        self.temp_rect: Rectangle | None = None

        self.fig = plt.figure(figsize=(14, 8.4))
        self.ax = self.fig.add_axes((0.0, 0.04, 1.0, 0.91))
        self.ax.set_axis_off()
        self.fig.text(0.005, 0.008, "drag: new/move/resize   right click: delete   1/2: player/ref   "
                      "c: switch class   u: undo   h: hide   n: next   s: skip   p: back   j: first unreviewed   q: quit",
                      fontsize=8, color="#444")
        self.img_artist = None

        self.idx = self._start_index(start)
        self._load()
        c = self.fig.canvas
        c.mpl_connect("button_press_event", self._on_press)
        c.mpl_connect("motion_notify_event", self._on_motion)
        c.mpl_connect("button_release_event", self._on_release)
        c.mpl_connect("key_press_event", self._on_key)
        c.mpl_connect("close_event", lambda _e: self._save())

    # ---------- frame io ----------
    def _start_index(self, start: str | None) -> int:
        if start:
            for i, p in enumerate(self.images):
                if p.stem == start or p.name == start:
                    return i
            print(f"[warn] {start} not found, starting at the first unreviewed frame")
        return self._first_unreviewed()

    def _first_unreviewed(self) -> int:
        for i, p in enumerate(self.images):
            if p.stem not in self.reviewed and p.stem not in self.skipped:
                return i
        return len(self.images) - 1

    def _load(self) -> None:
        path = self.images[self.idx]
        img = plt.imread(path)
        self.h, self.w = img.shape[:2]
        self.boxes = read_yolo(self.label_dir / f"{path.stem}.txt", self.w, self.h)
        self.undo: list[list[list[float]]] = []
        self.selected: int | None = None
        if self.img_artist is None:
            self.img_artist = self.ax.imshow(img)
        else:
            self.img_artist.set_data(img)
        self.ax.set_xlim(0, self.w)
        self.ax.set_ylim(self.h, 0)
        toolbar = self.fig.canvas.toolbar
        if toolbar is not None:
            toolbar.update()   # reset the zoom history for the new frame
        self._redraw()

    def _save(self) -> None:
        stem = self.images[self.idx].stem
        write_yolo(self.label_dir / f"{stem}.txt", self.boxes, self.w, self.h)
        self.reviewed_path.write_text("\n".join(sorted(self.reviewed)) + "\n")
        self.skipped_path.write_text("\n".join(sorted(self.skipped)) + "\n")

    def _go(self, step: int, mark: bool, skip: bool = False) -> None:
        stem = self.images[self.idx].stem
        if mark:
            self.reviewed.add(stem)
            self.skipped.discard(stem)
        if skip:
            self.skipped.add(stem)
            self.reviewed.discard(stem)
        self._save()
        new = self.idx + step
        if new >= len(self.images):
            print(f"[info] that was the last frame ({len(self.reviewed)}/{len(self.images)} reviewed)")
            self._redraw()
            return
        self.idx = max(new, 0)
        self._load()

    # ---------- geometry helpers ----------
    def _tol(self) -> float:
        """HANDLE_PX converted to image pixels at the current zoom."""
        x0, x1 = self.ax.get_xlim()
        return HANDLE_PX * abs(x1 - x0) / max(self.ax.get_window_extent().width, 1)

    def _box_at(self, x: float, y: float) -> int | None:
        hits = [(abs((b[3] - b[1]) * (b[4] - b[2])), i) for i, b in enumerate(self.boxes)
                if min(b[1], b[3]) <= x <= max(b[1], b[3]) and min(b[2], b[4]) <= y <= max(b[2], b[4])]
        return min(hits)[1] if hits else None

    def _corner_at(self, x: float, y: float) -> tuple[int, int] | None:
        tol = self._tol()
        order = ([self.selected] if self.selected is not None else []) + list(range(len(self.boxes)))
        for i in order:
            _, x1, y1, x2, y2 = self.boxes[i]
            for k, (cx, cy) in enumerate(((x1, y1), (x2, y1), (x1, y2), (x2, y2))):
                if abs(x - cx) <= tol and abs(y - cy) <= tol:
                    return i, k
        return None

    def _push_undo(self) -> None:
        self.undo.append(copy.deepcopy(self.boxes))

    # ---------- events ----------
    def _toolbar_busy(self) -> bool:
        tb = self.fig.canvas.toolbar
        return tb is not None and bool(getattr(tb, "mode", ""))

    def _on_press(self, e) -> None:
        if e.inaxes is not self.ax or e.xdata is None or self._toolbar_busy() or not self.show_boxes:
            return
        x, y = e.xdata, e.ydata
        if e.button == 3:
            i = self._box_at(x, y)
            if i is not None:
                self._push_undo()
                del self.boxes[i]
                self.selected = None
                self._redraw()
            return
        if e.button != 1:
            return
        self._push_undo()
        corner = self._corner_at(x, y)
        if corner is not None:
            self.selected = corner[0]
            self.drag = {"kind": "resize", "i": corner[0], "corner": corner[1]}
            return
        i = self._box_at(x, y)
        if i is not None:
            self.selected = i
            self.drag = {"kind": "move", "i": i, "start": (x, y), "orig": list(self.boxes[i])}
            self._redraw()
            return
        self.selected = None
        self.drag = {"kind": "new", "start": (x, y)}
        self.temp_rect = Rectangle((x, y), 0, 0, fill=False, lw=1.5, ls="--",
                                   ec=CLASS_COLORS[self.cls])
        self.ax.add_patch(self.temp_rect)
        self._redraw()

    def _on_motion(self, e) -> None:
        if self.drag is None or e.inaxes is not self.ax or e.xdata is None:
            return
        x, y = e.xdata, e.ydata
        d = self.drag
        if d["kind"] == "new" and self.temp_rect is not None:
            sx, sy = d["start"]
            self.temp_rect.set_bounds(min(sx, x), min(sy, y), abs(x - sx), abs(y - sy))
            self.fig.canvas.draw_idle()
            return
        if d["kind"] == "move":
            sx, sy = d["start"]
            c, x1, y1, x2, y2 = d["orig"]
            self.boxes[d["i"]] = [c, x1 + x - sx, y1 + y - sy, x2 + x - sx, y2 + y - sy]
        elif d["kind"] == "resize":
            b = self.boxes[d["i"]]
            k = d["corner"]
            b[1 if k in (0, 2) else 3] = x
            b[2 if k in (0, 1) else 4] = y
        self._redraw()

    def _on_release(self, e) -> None:
        d, self.drag = self.drag, None
        if d is None:
            return
        if d["kind"] == "new":
            if self.temp_rect is not None:
                self.temp_rect.remove()
                self.temp_rect = None
            if e.xdata is not None:
                sx, sy = d["start"]
                if abs(e.xdata - sx) >= MIN_BOX_PX and abs(e.ydata - sy) >= MIN_BOX_PX:
                    self.boxes.append([self.cls, min(sx, e.xdata), min(sy, e.ydata),
                                       max(sx, e.xdata), max(sy, e.ydata)])
                    self.selected = len(self.boxes) - 1
        for b in self.boxes:   # keep x1 < x2 and y1 < y2 after resizing past a corner
            b[1], b[3] = sorted((b[1], b[3]))
            b[2], b[4] = sorted((b[2], b[4]))
        if self.undo and self.undo[-1] == self.boxes:
            self.undo.pop()    # a plain click that changed nothing
        self._redraw()

    def _on_key(self, e) -> None:
        k = e.key
        if k in ("1", "2"):
            self.cls = int(k) - 1
            if self.selected is not None:
                self._push_undo()
                self.boxes[self.selected][0] = self.cls
        elif k == "c" and self.selected is not None:
            self._push_undo()
            self.boxes[self.selected][0] = 1 - int(self.boxes[self.selected][0])
        elif k in ("d", "delete", "backspace") and self.selected is not None:
            self._push_undo()
            del self.boxes[self.selected]
            self.selected = None
        elif k == "u" and self.undo:
            self.boxes = self.undo.pop()
            self.selected = None
        elif k == "h":
            self.show_boxes = not self.show_boxes
        elif k in ("n", "right"):
            self._go(+1, mark=True)
            return
        elif k == "s":
            self._go(+1, mark=False, skip=True)
            return
        elif k in ("p", "left"):
            self._go(-1, mark=False)
            return
        elif k == "j":
            self._save()
            self.idx = self._first_unreviewed()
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
    def _redraw(self) -> None:
        for p in list(self.ax.patches):
            if p is not self.temp_rect:
                p.remove()
        for t in list(self.ax.texts):
            t.remove()
        if self.show_boxes:
            for i, (c, x1, y1, x2, y2) in enumerate(self.boxes):
                sel = i == self.selected
                color = SELECTED_COLOR if sel else CLASS_COLORS[int(c)]
                self.ax.add_patch(Rectangle((min(x1, x2), min(y1, y2)), abs(x2 - x1), abs(y2 - y1),
                                            fill=False, lw=2.2 if sel else 1.4, ec=color))
                if int(c) == 1:
                    self.ax.text(min(x1, x2), min(y1, y2) - 2, "ref", color=color, fontsize=7)
        stem = self.images[self.idx].stem
        n_ref = sum(1 for b in self.boxes if int(b[0]) == 1)
        done = ("REVIEWED" if stem in self.reviewed
                else "SKIPPED" if stem in self.skipped else "not reviewed")
        self.ax.set_title(
            f"{self.idx + 1}/{len(self.images)}  {stem}  [{done}]   "
            f"players {len(self.boxes) - n_ref}, refs {n_ref}   |   new boxes: {CLASS_NAMES[self.cls]}   "
            f"|   reviewed {len(self.reviewed)}, skipped {len(self.skipped)} of {len(self.images)}",
            fontsize=10)
        self.fig.canvas.draw_idle()


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", type=Path, default=Path("data/labeling"))
    p.add_argument("--start", default=None, help="Image name to open first")
    args = p.parse_args(argv)
    if not list((args.root / "images").glob("*.jpg")):
        print(f"no images in {args.root / 'images'}; run sample_frames.py first", file=sys.stderr)
        return 2
    PlayerLabeler(args.root, args.start)
    plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
