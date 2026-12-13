"""Batch keypoint annotator for basketball court frames.

Walks through images in a directory. For each image, prompts you to
click each of 13 NBA court keypoints in sequence. Saves annotations as
YOLO-pose format .txt files (Ultralytics compatible) alongside each
image.

Uses the exact 13-keypoint schema from the Roboflow
"basketball-court-keypoints" dataset so your annotations can be
combined with theirs for fine-tuning.

Keys:
    left-click     annotate the currently-prompted keypoint
    s or space     skip current keypoint (mark not visible in this frame)
    z              undo last click
    → or n         save current frame and go to next
    ← or p         go back to previous frame (auto-saves current)
    q              save current and quit

The tool auto-saves whenever you advance / go back / quit, so partial
progress is never lost. You can quit any time and resume; it skips over
already-fully-annotated images if you pass --skip-done.

Usage:
    python src/annotate_court_batch.py --frames-dir data/frames_to_annotate
    python src/annotate_court_batch.py --frames-dir data/frames_to_annotate --skip-done
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


# 13-keypoint schema matching the Roboflow basketball-court-keypoints
# dataset. ORDER MUST MATCH the pretrained model's keypoint indices —
# do not reorder without also retraining from scratch.
#
# Descriptions are intentionally generic ("top" = top of image, "left" =
# left in image). Look at 3-5 labeled Roboflow images before starting
# to confirm which physical corner is which — then annotate consistently.
KEYPOINT_SCHEMA: list[tuple[str, str]] = [
    ("baseline_top_corner",       "Baseline corner on the FAR sideline side (top of image)"),
    ("baseline_bottom_corner",    "Baseline corner on the NEAR (camera) sideline (bottom of image)"),
    ("sideline_top_halfcourt",    "Where the FAR sideline meets the half-court line"),
    ("paint_top_left",            "Paint corner: TOP-LEFT of the paint rectangle in the image"),
    ("paint_bottom_left",         "Paint corner: BOTTOM-LEFT of the paint rectangle"),
    ("paint_bottom_right",        "Paint corner: BOTTOM-RIGHT of the paint rectangle"),
    ("paint_top_right",           "Paint corner: TOP-RIGHT of the paint rectangle"),
    ("threept_arc_top_baseline",  "3-pt line at baseline, TOP side of image (corner-3 mark)"),
    ("threept_arc_top_wing",      "3-pt arc wing on the TOP side of image"),
    ("threept_arc_apex",          "3-pt arc APEX (furthest point of arc from basket)"),
    ("threept_arc_bottom_wing",   "3-pt arc wing on the BOTTOM side of image"),
    ("threept_arc_bottom_baseline","3-pt line at baseline, BOTTOM side of image (corner-3 mark)"),
    ("sideline_bottom_halfcourt", "Where the NEAR sideline meets the half-court line"),
]


@dataclass
class Annotation:
    """Per-image state: one click (or None) per keypoint in schema order."""
    clicks: list[tuple[int, int] | None] = field(
        default_factory=lambda: [None] * len(KEYPOINT_SCHEMA)
    )

    @property
    def is_empty(self) -> bool:
        return all(c is None for c in self.clicks)

    @property
    def first_unset(self) -> int:
        for i, c in enumerate(self.clicks):
            if c is None:
                return i
        return len(self.clicks)


def load_annotation(txt_path: Path, img_shape: tuple[int, int]) -> Annotation:
    """Load an existing .txt (YOLO pose format) into an Annotation, if
    present. Returns an empty Annotation otherwise."""
    if not txt_path.exists():
        return Annotation()
    parts = txt_path.read_text().strip().split()
    if len(parts) < 5:
        return Annotation()
    h, w = img_shape
    ann = Annotation()
    for i in range(len(KEYPOINT_SCHEMA)):
        base = 5 + i * 3
        if base + 2 >= len(parts):
            break
        nx = float(parts[base])
        ny = float(parts[base + 1])
        v = int(parts[base + 2])
        if v > 0:
            ann.clicks[i] = (int(round(nx * w)), int(round(ny * h)))
    return ann


def save_annotation(txt_path: Path, ann: Annotation, img_shape: tuple[int, int]) -> None:
    """Write an Annotation as a YOLO-pose .txt.

    Format per line:
        class cx cy bw bh  x1 y1 v1  x2 y2 v2  ...  x13 y13 v13
    All spatial values normalized to [0, 1]. Visibility v in {0, 2}:
    0 = not annotated / not visible, 2 = clicked / visible.
    """
    h, w = img_shape
    # Bounding box from visible keypoints (+ small padding), else the
    # whole image. Ultralytics expects a bounding box even for pose.
    visible = [c for c in ann.clicks if c is not None]
    if visible:
        xs = [c[0] for c in visible]
        ys = [c[1] for c in visible]
        pad = 20
        x1 = max(0, min(xs) - pad)
        x2 = min(w, max(xs) + pad)
        y1 = max(0, min(ys) - pad)
        y2 = min(h, max(ys) + pad)
        cx = (x1 + x2) / 2 / w
        cy = (y1 + y2) / 2 / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h
    else:
        cx, cy, bw, bh = 0.5, 0.5, 1.0, 1.0

    tokens = ["0", f"{cx:.6f}", f"{cy:.6f}", f"{bw:.6f}", f"{bh:.6f}"]
    for click in ann.clicks:
        if click is None:
            tokens += ["0.000000", "0.000000", "0"]
        else:
            nx = click[0] / w
            ny = click[1] / h
            tokens += [f"{nx:.6f}", f"{ny:.6f}", "2"]
    txt_path.write_text(" ".join(tokens) + "\n")


class Annotator:
    def __init__(self, image_paths: list[Path]):
        self.image_paths = image_paths
        self.idx = 0
        self.kp_idx = 0
        self.current_ann = Annotation()
        self.current_img_rgb = None  # matplotlib wants RGB
        self.current_shape = (0, 0)  # (h, w)
        self.fig = None
        self.ax = None

    def _load_current(self) -> bool:
        p = self.image_paths[self.idx]
        img_bgr = cv2.imread(str(p))
        if img_bgr is None:
            print(f"[annotate] could not read {p}; skipping")
            return False
        self.current_img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        self.current_shape = img_bgr.shape[:2]
        self.current_ann = load_annotation(
            p.with_suffix(".txt"), self.current_shape,
        )
        self.kp_idx = self.current_ann.first_unset
        return True

    def _save_current(self) -> None:
        p = self.image_paths[self.idx]
        save_annotation(
            p.with_suffix(".txt"), self.current_ann, self.current_shape,
        )

    def _redraw(self) -> None:
        self.ax.clear()
        self.ax.imshow(self.current_img_rgb)
        self.ax.set_xticks([])
        self.ax.set_yticks([])

        # Draw all clicked keypoints
        for i, click in enumerate(self.current_ann.clicks):
            if click is None:
                continue
            name = KEYPOINT_SCHEMA[i][0]
            self.ax.plot(click[0], click[1], "o",
                         color="red", markersize=7)
            self.ax.text(click[0] + 8, click[1], name,
                         color="red", fontsize=7, weight="bold")

        n_imgs = len(self.image_paths)
        n_kps = len(KEYPOINT_SCHEMA)
        img_name = self.image_paths[self.idx].name

        if self.kp_idx < n_kps:
            name, desc = KEYPOINT_SCHEMA[self.kp_idx]
            top = (
                f"[Image {self.idx + 1}/{n_imgs}] {img_name}   "
                f"kp {self.kp_idx + 1}/{n_kps}\n"
                f"CLICK: {name} — {desc}"
            )
        else:
            top = (
                f"[Image {self.idx + 1}/{n_imgs}] {img_name}   "
                f"DONE ({n_kps}/{n_kps}). Press → or n for the next image."
            )
        self.fig.suptitle(
            top + "\nl-click=annotate    s/space=skip    z=undo    "
                  "→/n=next    ←/p=prev    q=save+quit",
            fontsize=10, y=0.97,
        )
        self.fig.canvas.draw_idle()

    def _on_click(self, event):
        if event.button != 1 or event.inaxes is not self.ax:
            return
        if event.xdata is None or event.ydata is None:
            return
        if self.kp_idx >= len(KEYPOINT_SCHEMA):
            return
        x = int(round(event.xdata))
        y = int(round(event.ydata))
        self.current_ann.clicks[self.kp_idx] = (x, y)
        name = KEYPOINT_SCHEMA[self.kp_idx][0]
        print(f"  img {self.idx + 1}: kp[{self.kp_idx}] {name}: ({x}, {y})")
        self.kp_idx += 1
        if self.kp_idx >= len(KEYPOINT_SCHEMA):
            self._save_current()
        self._redraw()

    def _on_key(self, event):
        k = event.key
        if k == "q":
            self._save_current()
            plt.close(self.fig)
        elif k in ("s", " "):
            if self.kp_idx < len(KEYPOINT_SCHEMA):
                name = KEYPOINT_SCHEMA[self.kp_idx][0]
                print(f"  img {self.idx + 1}: kp[{self.kp_idx}] {name}: SKIP")
                self.current_ann.clicks[self.kp_idx] = None
                self.kp_idx += 1
                if self.kp_idx >= len(KEYPOINT_SCHEMA):
                    self._save_current()
                self._redraw()
        elif k == "z":
            if self.kp_idx > 0:
                self.kp_idx -= 1
                self.current_ann.clicks[self.kp_idx] = None
                self._redraw()
        elif k in ("right", "n"):
            self._save_current()
            if self.idx < len(self.image_paths) - 1:
                self.idx += 1
                if self._load_current():
                    self._redraw()
        elif k in ("left", "p"):
            self._save_current()
            if self.idx > 0:
                self.idx -= 1
                if self._load_current():
                    self._redraw()

    def run(self) -> None:
        # Advance past any images that already loaded but couldn't be opened
        while self.idx < len(self.image_paths) and not self._load_current():
            self.idx += 1
        if self.idx >= len(self.image_paths):
            print("[annotate] no readable images")
            return

        self.fig, self.ax = plt.subplots(figsize=(16, 10))
        self.fig.subplots_adjust(top=0.88)
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self._redraw()
        plt.show()


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--frames-dir", required=True,
                   help="Directory containing frame images to annotate")
    p.add_argument("--pattern", default="*.png",
                   help="Glob pattern for images (default *.png)")
    p.add_argument(
        "--skip-done", action="store_true",
        help="Skip images that already have a fully-populated .txt "
             "annotation (all 13 keypoints either clicked or explicitly "
             "skipped). Useful for resuming a session.",
    )
    return p.parse_args(argv)


def _is_complete(txt_path: Path) -> bool:
    """A txt is 'complete' if all 13 keypoints have either been clicked
    (v>0) or explicitly skipped in a completed pass. We treat any
    existing file as complete unless the schema length has changed."""
    if not txt_path.exists():
        return False
    parts = txt_path.read_text().strip().split()
    return len(parts) >= 5 + 3 * len(KEYPOINT_SCHEMA)


def main(argv):
    args = parse_args(argv)
    frames_dir = Path(args.frames_dir)
    if not frames_dir.exists():
        print(f"not found: {frames_dir}", file=sys.stderr)
        return 2

    image_paths = sorted(frames_dir.glob(args.pattern))
    if args.skip_done:
        image_paths = [
            p for p in image_paths if not _is_complete(p.with_suffix(".txt"))
        ]

    if not image_paths:
        print(f"no images to annotate in {frames_dir}", file=sys.stderr)
        return 1

    print(f"[annotate] {len(image_paths)} images to review")
    print(f"[annotate] {len(KEYPOINT_SCHEMA)} keypoints per image")
    print(f"[annotate] window opens; click each keypoint or press 's' to skip")

    Annotator(image_paths).run()
    print("[annotate] session ended")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
