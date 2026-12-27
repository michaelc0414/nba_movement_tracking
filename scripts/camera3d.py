"""Turn a court fit into a full 3D camera, so things off the floor can be placed too.

A court fit (homography) only knows about the floor. But our fits come from a
camera with a known position, no skew and its center in the middle of the
frame, which leaves exactly one way to extend them upward. That gives a 3x4
matrix from (x, y, z) in feet to pixels, z being height off the floor.

One pixel is still a whole line of possible spots (a ray from the camera). To
turn it into one spot you need something else: how far away it is, or physics.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ncaa_court import BASKET_FROM_BASELINE, COURT_LENGTH, COURT_WIDTH  # noqa: E402

RIM_HEIGHT = 10.0
RIMS = np.array([[COURT_WIDTH / 2, BASKET_FROM_BASELINE, RIM_HEIGHT],
                 [COURT_WIDTH / 2, COURT_LENGTH - BASKET_FROM_BASELINE, RIM_HEIGHT]])


def full_camera(H: np.ndarray, w: int = 1280, h: int = 720) -> np.ndarray:
    """Court fit (3, 3) -> camera (3, 4). H has to come from court_camera, at its original scale."""
    ax, ay = H[2, 0], H[2, 1]
    az = -np.sqrt(max(1.0 - ax * ax - ay * ay, 1e-9))         # the camera looks down
    col = np.zeros(3)
    col[2] = az
    for row, half in ((0, w / 2), (1, h / 2)):
        ux, uy = H[row, :2] - half * H[2, :2]
        col[row] = -(ux * ax + uy * ay) / az + half * az      # image axes are square to the view direction
    return np.column_stack([H[:, 0], H[:, 1], col, H[:, 2]])


def project(P: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    q = np.c_[np.atleast_2d(xyz), np.ones(len(np.atleast_2d(xyz)))] @ P.T
    return q[:, :2] / q[:, 2:]


def position(P: np.ndarray) -> np.ndarray:
    """Where the camera is, in feet."""
    return -np.linalg.solve(P[:, :3], P[:, 3])


def rays(P: np.ndarray, px: np.ndarray) -> np.ndarray:
    """Direction each pixel looks in, unit length (n, 3). Doesn't change when the camera pans."""
    d = np.c_[np.atleast_2d(px), np.ones(len(np.atleast_2d(px)))] @ np.linalg.inv(P[:, :3]).T
    return d / np.linalg.norm(d, axis=1, keepdims=True)
