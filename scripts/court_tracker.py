"""Follow players from frame to frame in court feet instead of screen pixels.

Most trackers (ByteTrack, BoT-SORT) guess where each box will be next on the
screen. When the camera pans, every box slides at once and those guesses go
bad. We know where the court is in every frame, so this one tracks each
person's spot on the floor. A pan doesn't move anyone on the floor.

For each frame:
1. Predict. Every track has a position and a speed (a Kalman filter), so we
   can guess where that person should be now and how unsure the guess is.
2. Score every track and box pair on three clues. Distance on the floor from
   the guess (the foot spot is less certain toward and away from the camera
   than side to side, and the score knows that). How well the box overlaps
   where the last one would be now. And jersey: the team network's answer for
   this box against everything it has said about this track so far.
3. Match everybody at once with the Hungarian algorithm, which finds the
   lowest total cost, instead of letting each track grab its favorite.
4. Boxes the detector was sure about go first. Tracks left over then get a try
   at the unsure ones, which are often players half hidden by someone else.
5. A track nobody matched keeps coasting for a while in case they come back.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

HIGH_CONF = 0.4        # boxes this sure can start a track
LOST_S = 2.0           # how long a hidden player is remembered
ACCEL_FT_S2 = 15.0     # how sharply players speed up, slow down and cut
FOOT_PX = (4.0, 7.0)   # how far off the bottom middle of a box is, across and up/down
GATE = 13.8            # chi square, 2 dof, 99.9%: further than this is never a match
MAX_SPEED = 25.0       # ft/s, nobody covers ground faster than this while hidden
OVERLAP_COST = 6.0     # added when the box doesn't overlap the expected one at all
JERSEY_COST = 3.0      # how much a jersey mismatch counts
JERSEY_NEVER = 0.12    # a clear look agreeing less than this with a known jersey is never a match
SAME_BOX = 0.5         # overlap with the expected box that excuses a foot spot past the gate
SAME_BOX_S = 0.15      # only for players seen this recently
CONFIRM = 3            # boxes needed before a track counts


@dataclass
class _Track:
    id: int
    x: np.ndarray                      # x, y, vx, vy in feet
    P: np.ndarray
    size: np.ndarray                   # last box width and height in pixels
    jersey: np.ndarray = field(default_factory=lambda: np.full(3, 1 / 3))   # chance of colored, white, ref
    looks: float = 0.0                 # clear looks behind that
    lost: int = 0
    hits: list = field(default_factory=list)


@dataclass
class _Boxes:
    box: np.ndarray
    xy: np.ndarray
    R: np.ndarray
    jersey: np.ndarray
    clear: np.ndarray

    def take(self, i: np.ndarray) -> "_Boxes":
        return _Boxes(self.box[i], self.xy[i], self.R[i], self.jersey[i], self.clear[i])


def spot_noise(H: np.ndarray, feet: np.ndarray) -> np.ndarray:
    """How a few pixels of error at the feet turn into feet of error on the floor, per box (n, 2, 2)."""
    Hi = np.linalg.inv(H)
    p = np.c_[feet, np.ones(len(feet))] @ Hi.T
    w = p[:, 2:3]
    xy = p[:, :2] / w
    J = (Hi[None, :2, :2] - xy[:, :, None] * Hi[None, 2:3, :2]) / w[:, :, None]
    return J @ np.diag(np.square(FOOT_PX)) @ J.transpose(0, 2, 1) + 0.15 ** 2 * np.eye(2)


class CourtTracker:
    def __init__(self, fps: float, high_conf: float = HIGH_CONF):
        self.high_conf = high_conf
        self.fps, self.dt = fps, 1.0 / fps
        self.next_id = 1
        self.tracks: list[_Track] = []
        dt = self.dt
        self.F = np.eye(4)
        self.F[0, 2] = self.F[1, 3] = dt
        G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        self.Q = G @ G.T * ACCEL_FT_S2 ** 2

    def reset(self) -> None:
        """Camera cut: nobody carries over."""
        self.tracks = []

    def _cost(self, tracks: list[_Track], d: _Boxes, H: np.ndarray) -> np.ndarray:
        x = np.stack([t.x[:2] for t in tracks])
        P = np.stack([t.P[:2, :2] for t in tracks])
        lost = np.array([t.lost for t in tracks])
        diff = d.xy[None] - x[:, None]
        S = P[:, None] + d.R[None]
        maha = np.einsum("tni,tnij,tnj->tn", diff, np.linalg.inv(S), diff)
        reach = 3.0 + MAX_SPEED * self.dt * (lost + 1)
        far = np.hypot(diff[..., 0], diff[..., 1]) > reach[:, None]
        # where each track's last box would sit now, put back on the screen with this frame's court
        foot = np.c_[x, np.ones(len(x))] @ H.T
        foot = foot[:, :2] / foot[:, 2:3]
        size = np.stack([t.size for t in tracks])
        want = np.c_[foot[:, 0] - size[:, 0] / 2, foot[:, 1] - size[:, 1], foot[:, 0] + size[:, 0] / 2, foot[:, 1]]
        overlap = _iou(want, d.box)
        fade = np.exp(-lost / (0.3 * self.fps))               # an old box says little about where they are now
        # A box that sits right on the expected one is them, even if the feet jumped (the bottom of a box
        # moves a few feet when someone's shoes get covered).
        same_box = (overlap > SAME_BOX) & (lost <= SAME_BOX_S * self.fps)[:, None]
        bad = ((maha > GATE) | far) & ~same_box
        maha = np.minimum(maha, GATE)
        # chance both are the same kind of person: near 1 for a match, near 0 for white against dark
        same = np.stack([t.jersey for t in tracks]) @ d.jersey.T
        c = maha + np.log(np.linalg.det(S)) + OVERLAP_COST * fade[:, None] * (1 - overlap)
        c += JERSEY_COST * d.clear[None] * -np.log(np.clip(same, 0.02, 1))
        known = np.array([t.looks >= 5 for t in tracks])
        wrong = known[:, None] & (d.clear[None] > 0.6) & (same < JERSEY_NEVER)
        c[bad | wrong] = 1e6
        self._same_box = same_box
        return c

    def _match(self, tracks: list[_Track], pick, d: _Boxes, H):
        pick = np.asarray(pick, int)
        if not tracks or len(pick) == 0:
            return [], tracks, list(pick)
        c = self._cost(tracks, d.take(pick), H)
        r, k = linear_sum_assignment(c)
        good = [(a, b) for a, b in zip(r, k) if c[a, b] < 1e5]
        ra, kb = {a for a, _ in good}, {b for _, b in good}
        return ([(tracks[a], pick[b]) for a, b in good], [t for i, t in enumerate(tracks) if i not in ra],
                [i for j, i in enumerate(pick) if j not in kb])

    def update(self, box: np.ndarray, conf: np.ndarray, xy: np.ndarray, H: np.ndarray,
               jersey: np.ndarray, clear: np.ndarray) -> np.ndarray:
        """One frame. Returns a track ID per box, or -1. jersey is the team network's (n, 3) output,
        clear is how unblocked each person is (0 to 1), H is court feet to pixels."""
        ids = np.full(len(box), -1)
        for t in self.tracks:
            t.x = self.F @ t.x
            t.P = self.F @ t.P @ self.F.T + self.Q
        if len(box) == 0:
            R = np.zeros((0, 2, 2))
        else:
            R = spot_noise(H, np.c_[(box[:, 0] + box[:, 2]) / 2, box[:, 3]])
        d = _Boxes(box, xy, R, jersey, clear)
        wh = box[:, 2:] - box[:, :2]
        high, low = np.flatnonzero(conf >= self.high_conf), np.flatnonzero(conf < self.high_conf)
        live = [t for t in self.tracks if t.lost == 0]
        gone = [t for t in self.tracks if t.lost > 0]
        m1, left, free = self._match(live, high, d, H)       # players seen last frame
        m2, left, _ = self._match(left, low, d, H)           # half hidden players
        m3, still, free = self._match(gone, free, d, H)   # players coming back
        for t, i in m1 + m2 + m3:
            off = xy[i] - t.x[:2]
            m = off @ np.linalg.inv(t.P[:2, :2] + R[i]) @ off
            Ri = R[i] * max(m / 4.0, 1.0)                 # the further off the feet look, the less we believe them
            K = t.P[:, :2] @ np.linalg.inv(t.P[:2, :2] + Ri)
            t.x = t.x + K @ off
            t.P = t.P - K @ t.P[:2]
            if clear[i] > 0.5:
                t.looks = min(t.looks + 1, 3 * self.fps)
                t.jersey = t.jersey + (jersey[i] - t.jersey) / t.looks
            t.size = wh[i]
            t.lost = 0
            t.hits.append(i)
            ids[i] = t.id
        for t in left + still:
            t.lost += 1
        taken = np.flatnonzero(ids >= 0)
        # Wrong jersey, but right where someone was a moment ago: either one bad look or somebody stepping
        # in front. Wait a few frames to find out instead of handing out a new number.
        fresh = [t for t in left + still if t.lost <= SAME_BOX_S * self.fps and len(t.hits) >= CONFIRM]
        if fresh and len(free):
            self._cost(fresh, d.take(np.asarray(free, int)), H)
            free = [i for i, wait in zip(free, self._same_box.any(axis=0)) if not wait]
        for i in free:
            if len(taken) and _cover(box[i], box[taken]).max() > 0.7 \
                    and np.hypot(*(xy[taken] - xy[i]).T).min() < 2.0:
                continue                                                   # second box on the same player
            t = _Track(self.next_id, np.r_[xy[i], 0, 0], np.diag([*np.diag(R[i]), 64.0, 64.0]),
                       wh[i])
            if clear[i] > 0.5:
                t.jersey, t.looks = jersey[i].copy(), 1.0
            t.hits.append(i)
            self.next_id += 1
            self.tracks.append(t)
            ids[i] = t.id
        # a track that vanishes right after it starts was probably a false box
        self.tracks = [t for t in self.tracks
                       if t.lost == 0 or (len(t.hits) >= CONFIRM and t.lost <= LOST_S * self.fps)]
        return ids


def _cover(b: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Share of the smaller box covered by the overlap."""
    ix = np.clip(np.minimum(b[2], others[:, 2]) - np.maximum(b[0], others[:, 0]), 0, None)
    iy = np.clip(np.minimum(b[3], others[:, 3]) - np.maximum(b[1], others[:, 1]), 0, None)
    area = lambda z: (z[..., 2] - z[..., 0]) * (z[..., 3] - z[..., 1])
    return ix * iy / np.minimum(area(b), area(others))


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lt, rb = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), 2)
    area = lambda z: np.prod(z[:, 2:] - z[:, :2], 1)
    return inter / np.maximum(area(a)[:, None] + area(b)[None] - inter, 1e-6)
