"""Pick frames for the next labeling round: the ones the models get wrong or aren't sure about.

Scans every game at a steady spacing, runs the player detector and the court
model on each frame, and scores how hard the frame looked:

    players  boxes the detector isn't sure about, two boxes on one person,
             more than 10 players or 3 refs on the floor (bench, fans, coaches
             leaking in), and a player and a ref box on the same person
    court    few landmarks found, or landmarks that don't agree with where the
             game's camera says they should be

Each game gets a share of frames: mostly the hardest for players, mostly the
hardest for the court, and a few at random so the set still looks like normal
film. Games whose gym has no court labels yet get more frames, more of them
random, so the camera position can be worked out. Picked frames stay a few
seconds apart from each other and from frames you already labeled.

Frames go into data/labeling/images and frames.csv like sample_frames.py, and
data/labeling/hard_frames.csv says why each one was picked. Then prelabel them
and fix them with the usual tools (see docs/labeling_workflow.md).

Usage:
    python scripts/pick_hard_frames.py
    python scripts/pick_hard_frames.py --new 20 --old 8 --every 8
"""
from __future__ import annotations

import argparse
import csv
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from court_camera import camera_from_labels, fit_camera, fit_pose  # noqa: E402
from court_check import COURT_XY, DEFAULT_WEIGHTS as COURT_WEIGHTS, LABEL_DIR, confident, predict_many  # noqa: E402
from sample_frames import CSV_FIELDS, DEFAULT_SRC, game_id, segment_paths, video_info  # noqa: E402

PLAYER_WEIGHTS = "runs/detect/wwu/players_v2/weights/last.pt"  # last epoch beat best.pt on held out frames
BATCH = 8
OFF_FT = 4.0


def overlap_pairs(boxes: np.ndarray) -> np.ndarray:
    """Share of the smaller box covered, for every pair (n, n)."""
    if len(boxes) < 2:
        return np.zeros((len(boxes), len(boxes)))
    ix = np.clip(np.minimum(boxes[:, None, 2], boxes[None, :, 2]) - np.maximum(boxes[:, None, 0], boxes[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(boxes[:, None, 3], boxes[None, :, 3]) - np.maximum(boxes[:, None, 1], boxes[None, :, 1]), 0, None)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    cover = ix * iy / np.maximum(np.minimum(area[:, None], area[None, :]), 1e-6)
    np.fill_diagonal(cover, 0)
    return cover


def player_score(boxes: np.ndarray, cls: np.ndarray, conf: np.ndarray, H: np.ndarray | None) -> tuple[float, str]:
    """How hard the frame looks for the detector, and the main reason."""
    parts = {}
    parts["unsure boxes"] = float(((conf >= 0.25) & (conf < 0.6)).sum())
    sure = conf >= 0.3
    cover = overlap_pairs(boxes[sure])
    c = cls[sure]
    same = (cover > 0.6) & (c[:, None] == c[None, :])
    mixed = (cover > 0.6) & (c[:, None] != c[None, :])
    parts["double boxes"] = 2.0 * np.triu(same, 1).sum()
    parts["player/ref mixup"] = 2.0 * np.triu(mixed, 1).sum()
    if H is not None and sure.any():
        b = boxes[sure]
        feet = np.c_[(b[:, 0] + b[:, 2]) / 2, b[:, 3]].reshape(-1, 1, 2).astype(np.float64)
        xy = cv2.perspectiveTransform(feet, np.linalg.inv(H)).reshape(-1, 2)
        floor = (xy[:, 0] > -OFF_FT) & (xy[:, 0] < 50 + OFF_FT) & (xy[:, 1] > -OFF_FT) & (xy[:, 1] < 94 + OFF_FT)
        parts["too many players"] = 2.0 * max(0, int((floor & (c == 0)).sum()) - 10)
        parts["too many refs"] = 2.0 * max(0, int((floor & (c == 1)).sum()) - 3)
    total = sum(parts.values())
    return total, max(parts, key=parts.get) if total > 0 else ""


def court_score(pred, cam: np.ndarray | None, w: int, h: int) -> tuple[float, str, np.ndarray | None]:
    """How hard the frame looks for the court model, the reason, and the court fit if any."""
    if pred is None:
        return 4.0, "no court found", None
    xy, conf = pred
    used = confident(xy, conf, w, h, 0.5)
    n = int(used.sum())
    if n < 4:
        return 4.0 - 0.5 * n, "few landmarks", None
    if cam is None:
        return (1.0 if n < 6 else 0.0), "few landmarks" if n < 6 else "", None
    fit = fit_pose(cam, COURT_XY[used], xy[used], w, h)
    if fit is None:
        return 3.0, "landmarks don't fit", None
    H, err = fit
    med = float(np.median(err))
    bad = int((err > 15).sum())
    score = med / 5 + bad * 0.5 + (1.0 if n < 6 else 0.0)
    reason = "landmarks don't fit" if med / 5 + bad * 0.5 >= 1 else ("few landmarks" if n < 6 else "")
    return score, reason, H


def scan_game(folder: Path, players: YOLO, court: YOLO, every: float, taken: list[tuple[int, int]],
              min_gap: float) -> list[dict]:
    """Run both models over evenly spaced frames of one game."""
    gid = game_id(folder)
    rng = np.random.default_rng(zlib.crc32(gid.encode()))
    cands = []
    for seg, path in segment_paths(folder):
        n, fps, w, h = video_info(path)
        dur = n / fps
        near = [f / fps for s, f in taken if s == seg]
        t = 1.0 + float(rng.uniform(0, every))
        while t < dur - 1:
            if all(abs(t - q) >= min_gap for q in near):
                cands.append(dict(seg=seg, path=path, frame=int(round(t * fps)), fps=fps, w=w, h=h))
            t += every
    rows = []
    for i in range(0, len(cands), BATCH):
        batch = cands[i:i + BATCH]
        imgs, keep = [], []
        caps: dict[Path, cv2.VideoCapture] = {}
        for c in batch:
            cap = caps.setdefault(c["path"], cv2.VideoCapture(str(c["path"])))
            cap.set(cv2.CAP_PROP_POS_FRAMES, c["frame"])
            ok, img = cap.read()
            if ok and img.mean() >= 15:
                imgs.append(img)
                keep.append(c)
        for cap in caps.values():
            cap.release()
        if not imgs:
            continue
        dets = players.predict(imgs, imgsz=1280, conf=0.1, verbose=False)
        courts = predict_many(court, imgs, 960)
        for c, d, cp in zip(keep, dets, courts):
            rows.append(dict(c, boxes=d.boxes.xyxy.cpu().numpy(), cls=d.boxes.cls.cpu().numpy().astype(int),
                             conf=d.boxes.conf.cpu().numpy(), court=cp))
        print(f"\r  {min(i + BATCH, len(cands))}/{len(cands)} frames", end="", flush=True)
    print()
    return rows


def pick(rows: list[dict], k: int, key: str, picked: list[dict], min_gap: float, reason: str | None = None,
         rng: np.random.Generator | None = None) -> None:
    """Add up to k rows, hardest first (or random with rng), keeping min_gap seconds apart."""
    order = rng.permutation(len(rows)) if rng is not None else np.argsort([-r[key] for r in rows], kind="stable")
    added = 0
    for j in order:
        r = rows[j]
        if added >= k:
            break
        if rng is None and r[key] <= 0:
            break
        if any(p["seg"] == r["seg"] and abs(p["frame"] - r["frame"]) / r["fps"] < min_gap for p in picked):
            continue
        picked.append(dict(r, why=reason or r[key.replace("score", "why")]))
        added += 1


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--src", type=Path, default=DEFAULT_SRC)
    p.add_argument("--out", type=Path, default=Path("data/labeling"))
    p.add_argument("--new", type=int, default=20, help="Frames per game in a gym with no court labels yet")
    p.add_argument("--old", type=int, default=8, help="Frames per game in a gym you've labeled")
    p.add_argument("--every", type=float, default=8.0, help="Seconds between frames that get scanned")
    p.add_argument("--min-gap", type=float, default=6.0, help="Seconds between picked frames")
    p.add_argument("--games", nargs="*", default=None, help="Only folders whose name has one of these")
    p.add_argument("--players", default=PLAYER_WEIGHTS)
    p.add_argument("--court", default=COURT_WEIGHTS)
    args = p.parse_args(argv)
    for w in (args.players, args.court):
        if not Path(w).exists():
            print(f"weights not found: {w}", file=sys.stderr)
            return 2

    csv_path = args.out / "frames.csv"
    existing: dict[str, dict] = {}
    if csv_path.exists():
        with csv_path.open(newline="") as f:
            existing = {r["image"]: r for r in csv.DictReader(f)}
    hard_path = args.out / "hard_frames.csv"
    hard: list[dict] = []
    if hard_path.exists():
        with hard_path.open(newline="") as f:
            hard = list(csv.DictReader(f))

    folders = sorted(f for f in args.src.iterdir() if f.is_dir() and segment_paths(f))
    if args.games:
        folders = [f for f in folders if any(g.lower() in f.name.lower() for g in args.games)]
    players, court = YOLO(args.players), YOLO(args.court)
    img_dir = args.out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for folder in folders:
        gid = game_id(folder)
        taken = [(int(r["segment"]), int(r["frame"])) for r in existing.values() if r["game_id"] == gid]
        _, _, w, h = video_info(segment_paths(folder)[0][1])
        cam = camera_from_labels(LABEL_DIR, gid, w, h)
        labeled_gym = cam is not None
        print(f"{folder.name}: {'court labels' if labeled_gym else 'no court labels yet'}")
        rows = scan_game(folder, players, court, args.every, taken, args.min_gap)
        if not rows:
            continue
        if cam is None:   # camera position from the model's own points on this game
            frames = []
            for r in rows:
                if r["court"] is not None:
                    used = confident(*r["court"], r["w"], r["h"], 0.5)
                    if used.sum() >= 6:
                        frames.append((COURT_XY[used], r["court"][0][used]))
            cam = fit_camera(frames[::max(len(frames) // 60, 1)], w, h) if len(frames) >= 8 else None
        for r in rows:
            r["court_score"], r["court_why"], H = court_score(r["court"], cam, r["w"], r["h"])
            r["player_score"], r["player_why"] = player_score(r["boxes"], r["cls"], r["conf"], H)
        k = args.old if labeled_gym else args.new
        n_rand = max(1, round(k * (0.1 if labeled_gym else 0.3)))
        n_court = (k - n_rand) // 2
        picked: list[dict] = []
        pick(rows, n_court, "court_score", picked, args.min_gap)
        pick(rows, k - n_rand - len(picked), "player_score", picked, args.min_gap)
        rng = np.random.default_rng(zlib.crc32(gid.encode()) + 1)
        pick(rows, k - len(picked), "random", picked, args.min_gap, reason="random", rng=rng)
        for r in picked:
            name = f"g{gid}_s{r['seg']:02d}_f{r['frame']:06d}.jpg"
            cap = cv2.VideoCapture(str(r["path"]))
            cap.set(cv2.CAP_PROP_POS_FRAMES, r["frame"])
            ok, img = cap.read()
            cap.release()
            if not ok:
                continue
            cv2.imwrite(str(img_dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            existing[name] = {"image": name, "game_id": gid, "game": folder.name, "segment": r["seg"],
                              "frame": r["frame"], "time_s": round(r["frame"] / r["fps"], 2),
                              "fps": round(r["fps"], 3), "width": r["w"], "height": r["h"]}
            hard.append({"image": name, "why": r["why"], "player_score": round(r["player_score"], 2),
                         "court_score": round(r["court_score"], 2)})
        whys = [r["why"] for r in picked]
        summary.append((folder.name, len(picked), {w_: whys.count(w_) for w_ in sorted(set(whys))}))
        print(f"  picked {len(picked)}: " + ", ".join(f"{v} {k_}" for k_, v in summary[-1][2].items()))

    with csv_path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        wr.writeheader()
        for name in sorted(existing):
            wr.writerow(existing[name])
    with hard_path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["image", "why", "player_score", "court_score"])
        wr.writeheader()
        wr.writerows(hard)
    print(f"\n{sum(s[1] for s in summary)} new frames in {img_dir}, reasons in {hard_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
