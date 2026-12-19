"""NCAA court geometry and the full court keypoint schema used for labeling.

One schema covers men's and women's college courts (same lines since the
2021 women's 3 point change).

Coordinates are in feet, written as (court_x, court_y):
    court_x = across the width, 0 = NEAR sideline (camera side), 50 = far
    court_y = along the length, 0 = LEFT baseline as the camera sees it, 94 = right

"Near", "far", "left" and "right" are fixed by where the camera sits, so a
keypoint keeps the same identity for a whole game even while the camera pans.
"""
from __future__ import annotations

import math

import numpy as np

COURT_LENGTH = 94.0
COURT_WIDTH = 50.0
HALF = COURT_LENGTH / 2

BASKET_FROM_BASELINE = 5.25          # center of the rim, 63 in
LANE_WIDTH = 12.0
FT_LINE_FROM_BASELINE = 19.0
CIRCLE_RADIUS = 6.0                  # free throw circle and center circle
THREE_RADIUS = 22.0 + 1.75 / 12      # 22 ft 1.75 in
THREE_CORNER = 21.0 + 7.875 / 12     # 21 ft 7.875 in from the rim, in the corners

_MID = COURT_WIDTH / 2
_LANE_NEAR = _MID - LANE_WIDTH / 2
_LANE_FAR = _MID + LANE_WIDTH / 2
_CORNER_NEAR = _MID - THREE_CORNER
_CORNER_FAR = _MID + THREE_CORNER
# where the straight corner 3 line turns into the arc, measured from the baseline
_ARC_JOIN = BASKET_FROM_BASELINE + math.sqrt(THREE_RADIUS**2 - THREE_CORNER**2)

# (name suffix, court_x, distance from that end's baseline, description)
_END_POINTS: list[tuple[str, float, float, str]] = [
    ("baseline_near", 0.0, 0.0, "baseline meets the near sideline"),
    ("baseline_far", COURT_WIDTH, 0.0, "baseline meets the far sideline"),
    ("corner3_near", _CORNER_NEAR, 0.0, "3 point line meets the baseline, near side"),
    ("corner3_far", _CORNER_FAR, 0.0, "3 point line meets the baseline, far side"),
    ("lane_base_near", _LANE_NEAR, 0.0, "lane line meets the baseline, near side"),
    ("lane_base_far", _LANE_FAR, 0.0, "lane line meets the baseline, far side"),
    ("lane_ft_near", _LANE_NEAR, FT_LINE_FROM_BASELINE, "free throw line corner, near side"),
    ("lane_ft_far", _LANE_FAR, FT_LINE_FROM_BASELINE, "free throw line corner, far side"),
    ("ft_circle_top", _MID, FT_LINE_FROM_BASELINE + CIRCLE_RADIUS, "top of the free throw circle"),
    ("arc_join_near", _CORNER_NEAR, _ARC_JOIN, "straight corner 3 line turns into the arc, near side"),
    ("arc_join_far", _CORNER_FAR, _ARC_JOIN, "straight corner 3 line turns into the arc, far side"),
    ("arc_top", _MID, BASKET_FROM_BASELINE + THREE_RADIUS, "top of the 3 point arc"),
]

_MID_POINTS: list[tuple[str, float, float, str]] = [
    ("mid_near", 0.0, HALF, "half court line meets the near sideline"),
    ("mid_far", COURT_WIDTH, HALF, "half court line meets the far sideline"),
    ("center_circle_near", _MID - CIRCLE_RADIUS, HALF, "center circle crosses half court, near side"),
    ("center_circle_far", _MID + CIRCLE_RADIUS, HALF, "center circle crosses half court, far side"),
]


def _build_schema() -> list[tuple[str, tuple[float, float], str]]:
    schema = []
    for end, label in (("L", "LEFT end"), ("R", "RIGHT end")):
        for suffix, x, d, desc in _END_POINTS:
            y = d if end == "L" else COURT_LENGTH - d
            schema.append((f"{end}_{suffix}", (x, y), f"{label}: {desc}"))
    for name, x, y, desc in _MID_POINTS:
        schema.append((name, (x, y), desc))
    return schema


KEYPOINTS: list[tuple[str, tuple[float, float], str]] = _build_schema()
KEYPOINT_NAMES: list[str] = [k[0] for k in KEYPOINTS]
KEYPOINT_XY: dict[str, tuple[float, float]] = {k[0]: k[1] for k in KEYPOINTS}
KEYPOINT_DESC: dict[str, str] = {k[0]: k[2] for k in KEYPOINTS}


def flip_index() -> list[int]:
    """Index map for a horizontal image flip: left end swaps with right end."""
    idx = []
    for name in KEYPOINT_NAMES:
        if name.startswith("L_"):
            idx.append(KEYPOINT_NAMES.index("R_" + name[2:]))
        elif name.startswith("R_"):
            idx.append(KEYPOINT_NAMES.index("L_" + name[2:]))
        else:
            idx.append(KEYPOINT_NAMES.index(name))
    return idx


def _arc(cx: float, cy: float, r: float, t0: float, t1: float, n: int = 48) -> np.ndarray:
    t = np.linspace(t0, t1, n)
    return np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], axis=1)


def court_lines() -> list[np.ndarray]:
    """Court markings as polylines of (court_x, court_y) points, for drawing."""
    lines: list[np.ndarray] = [
        np.array([[0, 0], [COURT_WIDTH, 0], [COURT_WIDTH, COURT_LENGTH],
                  [0, COURT_LENGTH], [0, 0]], dtype=float),
        np.array([[0, HALF], [COURT_WIDTH, HALF]], dtype=float),
        _arc(_MID, HALF, CIRCLE_RADIUS, 0, 2 * math.pi),
    ]
    join_dy = _ARC_JOIN - BASKET_FROM_BASELINE
    t_far = math.atan2(join_dy, THREE_CORNER)
    t_near = math.atan2(join_dy, -THREE_CORNER)
    for end in ("L", "R"):
        half: list[np.ndarray] = [
            np.array([[_LANE_NEAR, 0], [_LANE_NEAR, FT_LINE_FROM_BASELINE],
                      [_LANE_FAR, FT_LINE_FROM_BASELINE], [_LANE_FAR, 0]], dtype=float),
            _arc(_MID, FT_LINE_FROM_BASELINE, CIRCLE_RADIUS, 0, 2 * math.pi),
            np.vstack([
                [[_CORNER_NEAR, 0]],
                _arc(_MID, BASKET_FROM_BASELINE, THREE_RADIUS, t_near, t_far),
                [[_CORNER_FAR, 0]],
            ]),
        ]
        for line in half:
            if end == "R":
                line = line.copy()
                line[:, 1] = COURT_LENGTH - line[:, 1]
            lines.append(line)
    return lines


if __name__ == "__main__":
    for i, (name, (x, y), desc) in enumerate(KEYPOINTS):
        print(f"{i:2d} {name:22s} x={x:6.2f} y={y:6.2f}  {desc}")
