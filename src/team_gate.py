"""Per-clip jersey-color palette and team-gated tracking.

The palette is built once per clip by sampling detection crops, extracting
the torso region of each crop, reducing it to a single LAB color, and
running k-means with k=4 to discover {team_a, team_b, ref, other} clusters.

At inference time, ``ClipTeamPalette.classify(crop)`` returns a label and a
confidence score; trackers can use the label to refuse cross-team
associations during congestion, which is the dominant ID-switch failure
mode in basketball footage.

This module is detector-agnostic: it expects callers to supply a function
that returns ``Nx6`` detections (``x1, y1, x2, y2, conf, cls``) for a
given frame. ``tracker_bakeoff.py`` provides one.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np
from sklearn.cluster import KMeans


# Cluster label vocabulary. "other" is the abstention bucket — crops that
# are too far from any centroid to classify confidently.
TEAM_A = "team_a"
TEAM_B = "team_b"
REF = "ref"
OTHER = "other"


@dataclass
class PaletteStats:
    """Diagnostics from palette construction. Helpful for debugging when
    the gate over-blocks or under-blocks."""
    n_samples: int
    cluster_sizes: dict[str, int]
    cluster_centers_lab: dict[str, np.ndarray]


def _torso_region(crop: np.ndarray) -> np.ndarray:
    """Return the middle vertical third of a player crop.

    Heads vary by hair/headband color and shorts often differ from the
    jersey, so the torso (jersey body) is the most identity-stable
    region. We also trim the horizontal edges to avoid background bleed
    from the bounding box.
    """
    h, w = crop.shape[:2]
    if h < 6 or w < 6:
        return crop  # too small to subdivide; use what we have
    y0, y1 = h // 3, (2 * h) // 3
    x0, x1 = w // 6, (5 * w) // 6
    return crop[y0:y1, x0:x1]


def _dominant_lab(
    crop: np.ndarray, luminance_weight: float = 1.0
) -> np.ndarray | None:
    """Reduce a crop's torso region to a single weighted LAB color vector.

    Uses the median rather than the mean to be robust to specular
    highlights, sweat reflections, and bits of background.

    The LAB ``L`` channel ranges 0–255 in cv2's encoding while ``a`` and
    ``b`` typically vary in a much narrower band (~110–150) for real
    jersey colors. Euclidean k-means therefore gets dominated by
    luminance — a black jersey and a dark gray ref shirt land in the
    same cluster as bright white jerseys, ranked only by brightness.

    ``luminance_weight`` < 1.0 scales L down so chroma drives the
    clustering. 0.3 is a reasonable default for footage where teams have
    actual colors; pass 1.0 to disable the rescale.

    Returns None if the region is empty or invalid.
    """
    region = _torso_region(crop)
    if region.size == 0:
        return None
    # cv2 reads BGR; convert to LAB for perceptual color distance
    lab = cv2.cvtColor(region, cv2.COLOR_BGR2LAB)
    # Median per channel across all pixels in the torso region
    lab_flat = lab.reshape(-1, 3).astype(np.float32)
    med = np.median(lab_flat, axis=0)
    med[0] *= luminance_weight
    return med


def _sample_crops(
    clip_path: Path,
    detect_fn: Callable[[np.ndarray], np.ndarray],
    sample_every: int,
    min_box_area: int,
) -> list[np.ndarray]:
    """Walk the clip, run detection every Nth frame, return player crops."""
    cap = cv2.VideoCapture(str(clip_path))
    crops: list[np.ndarray] = []
    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % sample_every == 0:
                dets = detect_fn(frame)
                for det in dets:
                    x1, y1, x2, y2 = (int(v) for v in det[:4])
                    if (x2 - x1) * (y2 - y1) < min_box_area:
                        continue
                    crop = frame[max(0, y1):y2, max(0, x1):x2]
                    if crop.size > 0:
                        crops.append(crop)
            frame_idx += 1
    finally:
        cap.release()
    return crops


def _identify_clusters(
    centers_lab: np.ndarray, sizes: np.ndarray
) -> dict[int, str]:
    """Map cluster index → semantic label.

    Works for k in {2, 3, 4+}:
      - The two largest clusters are always the two teams. In NBA
        footage there are 5 players per team on court vs 2-3 refs, so
        size is a reliable team-vs-non-team signal.
      - If k >= 3, the next-largest cluster is labeled REF. We don't
        try to be clever about luminance/chroma here because the team
        gate doesn't actually need accurate ref identification — it
        just needs to distinguish team A from team B.
      - Any further clusters are OTHER (junk: background, partial
        crops, motion-blurred crops, bench, etc).
    """
    n_clusters = len(centers_lab)
    order_by_size = np.argsort(-sizes)  # largest first
    label_map: dict[int, str] = {}

    if n_clusters >= 1:
        label_map[int(order_by_size[0])] = TEAM_A
    if n_clusters >= 2:
        label_map[int(order_by_size[1])] = TEAM_B
    if n_clusters >= 3:
        label_map[int(order_by_size[2])] = REF
    for idx in order_by_size[3:]:
        label_map[int(idx)] = OTHER

    return label_map


class ClipTeamPalette:
    """Per-clip jersey palette built by k-means over torso LAB colors.

    Usage:
        palette = ClipTeamPalette.from_clip(
            clip_path, detect_fn, sample_every=10, k=4
        )
        label, confidence = palette.classify(crop)

    The palette is deterministic for a given (clip, detect_fn, params)
    combination because k-means is seeded.
    """

    def __init__(
        self,
        centers_lab: np.ndarray,
        cluster_labels: dict[int, str],
        stats: PaletteStats,
        luminance_weight: float = 1.0,
    ):
        self.centers_lab = centers_lab  # shape (k, 3), already weighted
        self.cluster_labels = cluster_labels  # cluster_idx -> label name
        self.stats = stats
        # Stored so .classify() applies the same weighting to query crops
        # that was used when the centroids were built.
        self.luminance_weight = luminance_weight

    @classmethod
    def from_clip(
        cls,
        clip_path: Path,
        detect_fn: Callable[[np.ndarray], np.ndarray],
        sample_every: int = 10,
        k: int = 2,
        min_box_area: int = 4000,
        max_samples: int = 2000,
        luminance_weight: float = 1.0,
        random_state: int = 0,
    ) -> "ClipTeamPalette":
        """Build a palette by sampling crops from the clip.

        Args:
            clip_path: video file
            detect_fn: callable(frame) -> Nx6 detections (x1,y1,x2,y2,conf,cls)
            sample_every: detect on every Nth frame
            k: number of k-means clusters. Default 3 (team A, team B,
                ref/other). Use k=2 if you don't care about separating
                refs from the dark team.
            min_box_area: skip detections smaller than this (px^2). Small
                boxes are usually background or partial players and add
                noise to clustering.
            max_samples: cap crops fed to k-means for runtime
            luminance_weight: scale applied to the L channel before
                k-means. Default 0.3 puts chroma in the driver's seat;
                pass 1.0 for raw LAB. See ``_dominant_lab`` for why.
            random_state: k-means seed for reproducibility
        """
        crops = _sample_crops(clip_path, detect_fn, sample_every, min_box_area)
        if len(crops) > max_samples:
            # Take an evenly-spaced subset rather than the first N, so we
            # sample across the whole clip even if it's long
            idx = np.linspace(0, len(crops) - 1, max_samples).astype(int)
            crops = [crops[i] for i in idx]

        # Reduce each crop to a single (weighted) LAB vector
        lab_vectors = []
        for crop in crops:
            v = _dominant_lab(crop, luminance_weight=luminance_weight)
            if v is not None:
                lab_vectors.append(v)

        if len(lab_vectors) < k:
            raise RuntimeError(
                f"Only {len(lab_vectors)} valid crops for k={k} clusters. "
                f"Try a smaller sample_every or check that detect_fn is "
                f"returning detections."
            )

        X = np.stack(lab_vectors).astype(np.float32)
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        assignments = km.fit_predict(X)
        centers = km.cluster_centers_  # (k, 3), in WEIGHTED LAB space

        # Cluster sizes for the "two largest = teams" heuristic
        sizes = np.bincount(assignments, minlength=k)
        cluster_labels = _identify_clusters(centers, sizes)

        stats = PaletteStats(
            n_samples=len(lab_vectors),
            cluster_sizes={
                cluster_labels[i]: int(sizes[i]) for i in range(k)
            },
            cluster_centers_lab={
                cluster_labels[i]: centers[i] for i in range(k)
            },
        )
        return cls(centers, cluster_labels, stats, luminance_weight)

    def classify(self, crop: np.ndarray) -> tuple[str, float]:
        """Classify a crop into a team label with a confidence score.

        Returns (label, confidence) where:
            label is one of {TEAM_A, TEAM_B, REF, OTHER}
            confidence is the ratio (distance to 2nd-nearest centroid) /
                (distance to nearest centroid). Higher = more confident.
                A confidence < ~1.3 means the crop is ambiguous between
                two centroids and callers should abstain.

        Returns (OTHER, 0.0) if the crop is invalid.
        """
        v = _dominant_lab(crop, luminance_weight=self.luminance_weight)
        if v is None:
            return OTHER, 0.0
        # Euclidean distance in LAB space (perceptually uniform enough)
        dists = np.linalg.norm(self.centers_lab - v, axis=1)
        sorted_idx = np.argsort(dists)
        nearest = sorted_idx[0]
        second = sorted_idx[1]
        d_near = float(dists[nearest])
        d_second = float(dists[second])
        # Confidence = ratio; guard against d_near == 0 (exact match)
        confidence = (d_second / d_near) if d_near > 1e-6 else float("inf")
        return self.cluster_labels[int(nearest)], confidence

    def classify_batch(
        self, crops: Iterable[np.ndarray]
    ) -> list[tuple[str, float]]:
        return [self.classify(c) for c in crops]

    def describe(self) -> str:
        """Human-readable summary of the palette for logging."""
        lines = [f"ClipTeamPalette (n_samples={self.stats.n_samples}):"]
        for label, size in sorted(
            self.stats.cluster_sizes.items(), key=lambda kv: -kv[1]
        ):
            center = self.stats.cluster_centers_lab[label]
            lines.append(
                f"  {label:8s}  size={size:4d}  "
                f"LAB=({center[0]:5.1f}, {center[1]:5.1f}, {center[2]:5.1f})"
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Team-gated BotSort
# ---------------------------------------------------------------------------

# Cost penalty applied between confidently-mismatched team pairs. Has to
# exceed BotSort's match_thresh (default 0.8) so linear_assignment rejects
# the pair. 10.0 is comfortably above any real cost value (real costs are
# in [0, 1]).
GATE_PENALTY = 10.0


def _crop_from_box(img: np.ndarray, xyxy: np.ndarray) -> np.ndarray:
    """Safe crop of img by an xyxy box. Returns empty array if out of bounds."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in xyxy[:4])
    x1 = max(0, min(x1, w - 1))
    x2 = max(0, min(x2, w))
    y1 = max(0, min(y1, h - 1))
    y2 = max(0, min(y2, h))
    if x2 <= x1 or y2 <= y1:
        return np.empty((0, 0, 3), dtype=img.dtype)
    return img[y1:y2, x1:x2]


@dataclass
class GateStats:
    """Diagnostics for a single tracker run. Reported by the bakeoff."""
    total_pairs: int = 0       # cost-matrix entries seen
    blocks_issued: int = 0     # entries gated out
    abstentions: int = 0       # at least one side OTHER/low-confidence


def _classify_detections(
    img: np.ndarray,
    detection_xyxys: list[np.ndarray],
    palette: "ClipTeamPalette",
    confidence_threshold: float,
) -> list[tuple[str, float]]:
    """Classify each detection's crop into a team label + confidence.

    Labels weaker than confidence_threshold become OTHER, so downstream
    gating treats them as abstentions.
    """
    out: list[tuple[str, float]] = []
    for xyxy in detection_xyxys:
        crop = _crop_from_box(img, xyxy)
        if crop.size == 0:
            out.append((OTHER, 0.0))
            continue
        label, conf = palette.classify(crop)
        if conf < confidence_threshold:
            out.append((OTHER, conf))
        else:
            out.append((label, conf))
    return out


def _track_label(strack) -> str:
    """Return the cached team label on an STrack, or OTHER if unset."""
    return getattr(strack, "_team_label", OTHER)


def _set_track_label(strack, label: str) -> None:
    """Cache a team label on the STrack instance."""
    strack._team_label = label


def _apply_team_gate(
    dists: np.ndarray,
    track_labels: list[str],
    det_labels: list[str],
    stats: GateStats,
) -> np.ndarray:
    """Set dists[i,j] = GATE_PENALTY where track i and detection j have
    confidently-different team labels. Leaves OTHER abstentions untouched.

    Mutates and returns dists for caller convenience.
    """
    n_tracks, n_dets = dists.shape
    if n_tracks == 0 or n_dets == 0:
        return dists
    for i in range(n_tracks):
        ti = track_labels[i]
        for j in range(n_dets):
            tj = det_labels[j]
            stats.total_pairs += 1
            if ti == OTHER or tj == OTHER:
                stats.abstentions += 1
                continue
            if ti != tj:
                dists[i, j] = GATE_PENALTY
                stats.blocks_issued += 1
    return dists


def _build_team_gated_botsort(palette: "ClipTeamPalette",
                                confidence_threshold: float = 1.3):
    """Subclass BotSort and inject the team gate into its three
    association methods.

    Returns the subclass (not an instance), so the bakeoff can
    instantiate it like a normal tracker class.

    Defined as a factory function (rather than top-level) so importing
    team_gate.py doesn't force boxmot to load — keeps the module light
    for users who only want the palette.
    """
    from boxmot.trackers.botsort.botsort import BotSort
    from boxmot.trackers.botsort.basetrack import TrackState
    from boxmot.trackers.botsort.botsort_track import STrack
    from boxmot.utils.matching import (
        embedding_distance, fuse_score, iou_distance, linear_assignment,
    )

    class TeamGatedBotSort(BotSort):
        """BotSort with a per-clip jersey-color gate on association.

        The cost matrices in _first_association, _second_association,
        and _handle_unconfirmed_tracks are post-processed: entries
        between tracks and detections of confidently-different teams
        are pushed above match_thresh so linear_assignment rejects
        them. Entries involving an OTHER (abstention) label pass
        through unchanged.
        """

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._palette = palette
            self._gate_conf_threshold = confidence_threshold
            self.gate_stats = GateStats()
            # Last frame's image, set inside update() so association
            # helpers can crop detections without us changing their
            # signatures (boxmot's _first_association does take img,
            # but _handle_unconfirmed_tracks doesn't).
            self._current_img: np.ndarray | None = None

        # ------------------------------------------------------------
        # Public override: capture the frame image, then delegate.
        # ------------------------------------------------------------
        def update(self, dets, img, embs=None):
            self._current_img = img
            try:
                return super().update(dets, img, embs)
            finally:
                self._current_img = None

        # ------------------------------------------------------------
        # Helpers
        # ------------------------------------------------------------
        def _classify_detection_objs(
            self, detections: list
        ) -> list[tuple[str, float]]:
            """Classify a list of STrack-like detection objects.

            STrack stores the box as .xyxy (property). We crop the
            current image with that box. The image is captured in
            update() above.
            """
            if self._current_img is None or not detections:
                return [(OTHER, 0.0)] * len(detections)
            xyxys = [d.xyxy for d in detections]
            return _classify_detections(
                self._current_img, xyxys, self._palette,
                self._gate_conf_threshold,
            )

        def _refresh_track_labels(
            self,
            tracks: list,
            label_pairs: list[tuple[str, float]] | None = None,
        ) -> list[str]:
            """Return a list of team labels for the given tracks.

            If label_pairs is provided (e.g. tracks were just matched to
            detections with known labels), update the cached label on
            each track. Otherwise fall back to whatever's cached.

            Tracks with no cached label and no provided update return
            OTHER, which abstains.
            """
            labels = []
            for i, t in enumerate(tracks):
                if label_pairs is not None:
                    new_label, _ = label_pairs[i]
                    if new_label != OTHER:
                        _set_track_label(t, new_label)
                labels.append(_track_label(t))
            return labels

        # ------------------------------------------------------------
        # Overridden association methods. Each copies its parent's body
        # and adds the gate just before linear_assignment.
        # ------------------------------------------------------------
        def _first_association(
            self,
            dets,
            dets_first,
            active_tracks,
            unconfirmed,
            img,
            detections,
            activated_stracks,
            refind_stracks,
            strack_pool,
        ):
            STrack.multi_predict(strack_pool)
            self._apply_camera_motion_compensation(
                dets, img, strack_pool, unconfirmed
            )

            ious_dists = iou_distance(strack_pool, detections, is_obb=self.is_obb)
            ious_dists_mask = ious_dists > self.proximity_thresh
            if self.fuse_first_associate:
                ious_dists = fuse_score(ious_dists, detections)

            if self.with_reid:
                emb_dists = embedding_distance(strack_pool, detections)
                emb_dists[emb_dists > self.appearance_thresh] = 1.0
                emb_dists[ious_dists_mask] = 1.0
                dists = np.minimum(ious_dists, emb_dists)
            else:
                dists = ious_dists

            # === TEAM GATE INJECTION =================================
            det_labels = self._classify_detection_objs(detections)
            track_labels = self._refresh_track_labels(strack_pool)
            dists = _apply_team_gate(
                dists, track_labels, det_labels, self.gate_stats
            )
            # =========================================================

            matches, u_track, u_detection = linear_assignment(
                dists, thresh=self.match_thresh
            )

            for itracked, idet in matches:
                track = strack_pool[itracked]
                det = detections[idet]
                # Update the track's cached team label from the matched
                # detection (only if the detection was confident).
                det_label, det_conf = det_labels[idet]
                if det_label != OTHER:
                    _set_track_label(track, det_label)
                if track.state == TrackState.Tracked:
                    track.update(detections[idet], self.frame_count)
                    activated_stracks.append(track)
                else:
                    track.re_activate(det, self.frame_count, new_id=False)
                    refind_stracks.append(track)

            return matches, u_track, u_detection

        def _second_association(
            self,
            dets_second,
            activated_stracks,
            lost_stracks,
            refind_stracks,
            u_track_first,
            strack_pool,
        ):
            if len(dets_second) > 0:
                detections_second = [
                    STrack(det, max_obs=self.max_obs, is_obb=self.is_obb)
                    for det in dets_second
                ]
            else:
                detections_second = []

            r_tracked_stracks = [
                strack_pool[i]
                for i in u_track_first
                if strack_pool[i].state == TrackState.Tracked
            ]

            dists = iou_distance(
                r_tracked_stracks, detections_second, is_obb=self.is_obb
            )

            # === TEAM GATE INJECTION =================================
            det_labels = self._classify_detection_objs(detections_second)
            track_labels = self._refresh_track_labels(r_tracked_stracks)
            dists = _apply_team_gate(
                dists, track_labels, det_labels, self.gate_stats
            )
            # =========================================================

            matches, u_track, u_detection = linear_assignment(
                dists, thresh=0.5
            )

            for itracked, idet in matches:
                track = r_tracked_stracks[itracked]
                det = detections_second[idet]
                det_label, _ = det_labels[idet]
                if det_label != OTHER:
                    _set_track_label(track, det_label)
                if track.state == TrackState.Tracked:
                    track.update(det, self.frame_count)
                    activated_stracks.append(track)
                else:
                    track.re_activate(det, self.frame_count, new_id=False)
                    refind_stracks.append(track)

            for it in u_track:
                track = r_tracked_stracks[it]
                if not track.state == TrackState.Lost:
                    track.mark_lost()
                    lost_stracks.append(track)

            return matches, u_track, u_detection

        def _handle_unconfirmed_tracks(
            self, u_detection, detections, activated_stracks,
            removed_stracks, unconfirmed,
        ):
            detections = [detections[i] for i in u_detection]

            ious_dists = iou_distance(
                unconfirmed, detections, is_obb=self.is_obb
            )
            ious_dists_mask = ious_dists > self.proximity_thresh
            ious_dists = fuse_score(ious_dists, detections)

            if self.with_reid:
                emb_dists = embedding_distance(unconfirmed, detections) / 2.0
                emb_dists[emb_dists > self.appearance_thresh] = 1.0
                emb_dists[ious_dists_mask] = 1.0
                dists = np.minimum(ious_dists, emb_dists)
            else:
                dists = ious_dists

            # === TEAM GATE INJECTION =================================
            det_labels = self._classify_detection_objs(detections)
            track_labels = self._refresh_track_labels(unconfirmed)
            dists = _apply_team_gate(
                dists, track_labels, det_labels, self.gate_stats
            )
            # =========================================================

            matches, u_unconfirmed, u_detection = linear_assignment(
                dists, thresh=0.7
            )

            for itracked, idet in matches:
                det_label, _ = det_labels[idet]
                if det_label != OTHER:
                    _set_track_label(unconfirmed[itracked], det_label)
                unconfirmed[itracked].update(
                    detections[idet], self.frame_count
                )
                activated_stracks.append(unconfirmed[itracked])

            for it in u_unconfirmed:
                track = unconfirmed[it]
                track.mark_removed()
                removed_stracks.append(track)

            return matches, u_unconfirmed, u_detection

    return TeamGatedBotSort


def build_team_gated_botsort(
    palette: "ClipTeamPalette",
    confidence_threshold: float = 1.3,
):
    """Public factory. Returns a BotSort subclass with the team gate
    applied. Instantiate with the same constructor args as boxmot's
    BotSort (reid_weights, device, ...).
    """
    return _build_team_gated_botsort(palette, confidence_threshold)
