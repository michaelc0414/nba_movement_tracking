"""Read the game clock and shot clock off the panels above the baskets, for a whole game.

1. Find. The panel is red and orange digits on a black box, so it's found by color. No court
   tracking needed.
2. Read. A small network (clock_model.py) reads the top row (game clock) and bottom row (shot clock).
3. Check. A game clock can only stand still or count down one second per second. Out of all the
   readings this keeps the longest set that fits together, so a blurry misread gets thrown out.
4. Learn. Readings that fit have to be right, so with --learn they're used to teach the network this
   gym's clock, and then it reads the game again (self training).

Between readings the clock is filled in. If it dropped exactly as much as the time that went by, it
was running the whole way. If it dropped less, it was stopped somewhere in between and sure is False.

Writes data/clock/<game id>.csv: segment, frame, time_s, half, clock, shot_clock, read, sure

Usage:
    python scripts/read_clock.py "<game folder with the Segment mp4s>" --game 3708160
"""
from __future__ import annotations

import argparse
import pickle
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clock_model import (BLANK, COLON, HEADS, OTHER, POINT, WEIGHTS, ClockNet, fit, many_drawn, predict,  # noqa: E402
                         prepare, trim)

OUT = Path("data/clock")
EVERY_S = 0.5           # how often to look
HALF_S = 1200
SLACK_S = 1.3           # the display only shows whole seconds
RESET_COST = 8.0        # what a jump back up to a full half has to be worth


def find_panels(im: np.ndarray, most: int = 3) -> list[np.ndarray]:
    """Crops of the lit panels in the top of the picture that could be a clock."""
    top = im[:400].astype(int)
    b, g, r = top[..., 0], top[..., 1], top[..., 2]
    lit = ((r > 150) & (r - g > 60) & (r - b > 30)).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(lit, np.ones((7, 5), np.uint8)))
    got = []
    for x, y, w, h, _ in stats[1:]:
        if not (16 <= w <= 45 and 34 <= h <= 75 and 1.1 < h / w < 3.2):
            continue
        red, dark = lit[y:y + h, x:x + w].mean(), (top[y:y + h, x:x + w].max(2) < 80).mean()
        if 0.12 < red < 0.6 and dark > 0.2:
            got.append((dark + red, im[max(y - 2, 0):y + h + 2, max(x - 10, 0):x + w + 5].copy()))
    return [c for _, c in sorted(got, key=lambda t: -t[0])[:most]]


def look(path: str) -> tuple[float, int, list[tuple[int, list[np.ndarray]]]]:
    cv2.setNumThreads(2)
    cap, k, out = cv2.VideoCapture(path), 0, []
    fps = cap.get(cv2.CAP_PROP_FPS)
    step = max(int(round(EVERY_S * fps)), 1)
    while cap.grab():
        if k % step == 0:
            out.append((k, find_panels(cap.retrieve()[1])))
        k += 1
    return fps, k, out


def candidates(prob: list[np.ndarray], most: int = 6) -> list[list[tuple[float, float, tuple]]]:
    """The likeliest game clocks for each panel: (seconds, probability, digits)."""
    out = []
    for i in range(len(prob[0])):
        combos = [((), 1.0)]
        for h in range(5):
            p = prob[h][i]
            best = np.argsort(-p)[:3]
            combos = sorted(((c + (int(k),), q * p[k]) for c, q in combos for k in best if p[k] > 0.01),
                            key=lambda t: -t[1])[:12]
        got = []
        for (a, b, c, d, kind), q in combos:
            if kind == POINT and a == BLANK and c < 10 and d < 10 and (b < 6 or b == BLANK):
                got.append(((b % 10) * 10 + c + d / 10, float(q), (a, b, c, d, kind)))
            elif kind == COLON and a in (BLANK, 0, 1, 2) and b < 10 and c < 6 and d < 10:
                v = (a % 10) * 600 + b * 60 + c * 10 + d
                if v <= HALF_S:
                    got.append((float(v), float(q), (a, b, c, d, kind)))
        out.append(got[:most])
    return out


def best_chain(t: np.ndarray, v: np.ndarray, w: np.ndarray, start_new: np.ndarray) -> list[int]:
    """The readings that fit together best. start_new marks the first reading of each segment."""
    n = len(t)
    score, back = w.copy(), np.full(n, -1)
    for i in range(n):
        lo = max(0, i - 600)
        dt, drop = t[i] - t[lo:i], v[lo:i] - v[i]
        same = start_new[lo:i] == start_new[i]
        ok = (drop >= -0.05) & (dt > 0) & ((drop <= dt + SLACK_S) | ~same)
        # the film is cut between segments, so more time can be missing there, but not for free
        s = score[lo:i] - np.where(same, 0, np.maximum(drop - 20, 0) / 30)
        s = np.where(ok, s, -np.inf)
        reset = (v[i] > HALF_S - 90) & (v[lo:i] < 90) & (dt > 0)
        s = np.where(reset, score[lo:i] - RESET_COST, s)
        if len(s) and s.max() > 0:
            score[i] += s.max()
            back[i] = lo + int(s.argmax())
    chain, k = [], int(score.argmax())
    while k >= 0:
        chain.append(k)
        k = back[k]
    return chain[::-1]


def fake_tenths(keep: pd.DataFrame) -> np.ndarray:
    """Halftime counts down on the same clock, and 1:17 can pass for 1.7 seconds left. Real tenths fly
    by, ten a second. These change by one a second."""
    bad = np.zeros(len(keep), bool)
    tenths = keep["digits"].map(lambda d: d[4] == POINT).to_numpy()
    for _, g in keep[tenths].groupby(["segment", "half"]):
        dt, drop = g["t"].diff(), -g["v"].diff()
        moving = (dt <= 1.1) & (drop > 0.01)
        if moving.sum() >= 4 and (drop / dt)[moving].median() < 0.5:
            bad[keep.index.get_indexer(g.index)] = True
    return bad


def fit_together(where: list[tuple[int, int, float]], prob: list[np.ndarray]) -> pd.DataFrame:
    rows = [(s, f, t, v, q, k, d) for k, ((s, f, t), got) in enumerate(zip(where, candidates(prob))) for v, q, d in got]
    c = pd.DataFrame(rows, columns=["segment", "frame", "t", "v", "w", "panel", "digits"])
    c = c.sort_values(["t", "w"]).reset_index(drop=True)
    keep = c.iloc[best_chain(c["t"].to_numpy(), c["v"].to_numpy(), c["w"].to_numpy(), c["segment"].to_numpy())].copy()
    keep["half"] = 1 + (keep["v"].diff() > 60).cumsum()
    keep = keep.reset_index(drop=True)
    return keep[~fake_tenths(keep)].reset_index(drop=True)


def lessons(x: np.ndarray, prob: list[np.ndarray], keep: pd.DataFrame, where: list) -> tuple[np.ndarray, np.ndarray]:
    """Real panels whose answer we can trust. The game clock comes from the countdown, not from what
    the network thought. The shot clock only counts when the network was already sure of it."""
    y = np.full((len(x), len(HEADS)), -1)
    t, v = keep["t"].to_numpy(), keep["v"].to_numpy()
    # a reading is only trusted if its neighbors back it up within a few seconds
    near = np.array([((np.abs(t - a) < 6) & (np.abs((t - a) + (v - b)) < 6.5)).sum() for a, b in zip(t, v)])
    for k, d, n in zip(keep["panel"], keep["digits"], near):
        if n >= 5:
            y[k, :5] = d
            for h in (5, 6):
                if prob[h][k].max() > 0.9:
                    y[k, h] = prob[h][k].argmax()
    # the other lit panels in the same look can't be the clock too
    looks = {(where[k][0], where[k][1]) for k in keep["panel"][near >= 5]}
    for k, (s, f, _) in enumerate(where):
        if (s, f) in looks and y[k, 4] < 0:
            y[k, 4] = OTHER
    use = y[:, 4] >= 0
    return x[use], y[use]


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("folder")
    p.add_argument("--game", required=True, help="Synergy game id, like 3708160")
    p.add_argument("--jobs", type=int, default=5, help="Segments to look through at the same time")
    p.add_argument("--learn", type=int, default=0,
                   help="Rounds of teaching the reader on this game's own clock first. Use 3 in a new gym")
    args = p.parse_args(argv)
    files = {int(re.search(r"(\d+)\.mp4$", f.name)[1]): str(f) for f in Path(args.folder).glob("Segment *.mp4")}
    if not files:
        print(f"no Segment mp4s in {args.folder}", file=sys.stderr)
        return 2
    segs = sorted(files)
    OUT.mkdir(parents=True, exist_ok=True)
    saved = OUT / f"{args.game}_panels.pkl"
    if saved.exists():
        seen = pickle.loads(saved.read_bytes())
        print(f"using the panels saved in {saved}, delete it to look again")
    else:
        with ProcessPoolExecutor(args.jobs) as pool:
            seen = dict(zip(segs, pool.map(look, [files[s] for s in segs])))
        saved.write_bytes(pickle.dumps(seen))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    where, crops, offset, total = [], [], {}, 0.0
    for s in segs:
        fps, n, looks = seen[s]
        offset[s] = total
        total += n / fps
        for f, found in looks:
            for c in found:
                where.append((s, f, offset[s] + f / fps))
                crops.append(prepare(trim(c)))
    x = np.stack(crops)
    net = ClockNet().to(device)
    net.load_state_dict(torch.load(WEIGHTS, weights_only=True, map_location=device))
    made = many_drawn(10000, 500) if args.learn else None
    for turn in range(args.learn + 1):
        prob = predict(net, x, device)
        keep = fit_together(where, prob)
        print(f"round {turn}: {len(keep)} readings fit together, out of {len({(s, f) for s, f, _ in where})} looks with a panel")
        if turn < args.learn:
            rx, ry = lessons(x, prob, keep, where)
            net = ClockNet().to(device)
            net.load_state_dict(torch.load(WEIGHTS, weights_only=True, map_location=device))
            fit(net, np.concatenate([rx, made[0]]), np.concatenate([ry, made[1]]), 5, 8e-4, device)
    if args.learn:
        torch.save(net.state_dict(), WEIGHTS)
    tens, ones = prob[5][keep["panel"]], prob[6][keep["panel"]]
    a, b = tens.argmax(1), ones.argmax(1)
    v = np.where(a == BLANK, 0, a) * 10 + b
    good = (b < 10) & (v <= 30) & (tens.max(1) * ones.max(1) > 0.6)
    keep["shot_clock"] = np.where(good, v, np.nan)

    rows = []
    for s in segs:
        fps, n, _ = seen[s]
        k = keep[keep["segment"] == s]
        if k.empty:
            print(f"segment {s}: no clock found")
            continue
        fr = np.arange(0, n, max(int(round(EVERY_S * fps)), 1))
        d = pd.DataFrame({"segment": s, "frame": fr, "time_s": (fr / fps).round(2)}).merge(
            k[["frame", "half", "v", "shot_clock"]].rename(columns={"v": "clock"}), on="frame", how="left")
        d["read"] = d["clock"].notna()
        at = np.flatnonzero(d["read"])
        clock, half, sure = d["clock"].to_numpy(copy=True), d["half"].to_numpy(copy=True), d["read"].to_numpy(copy=True)
        for a, b in zip(at, at[1:]):
            if b - a < 2 or half[a] != half[b]:
                continue
            gap, drop = (fr[b] - fr[a]) / fps, clock[a] - clock[b]
            u = (fr[a + 1:b] - fr[a]) / fps
            clock[a + 1:b] = clock[a] - u * drop / gap
            half[a + 1:b] = half[a]
            sure[a + 1:b] = abs(gap - drop) < SLACK_S or drop < 0.05
        d["clock"], d["half"], d["sure"] = clock.round(1), half, sure
        rows.append(d)
        print(f"segment {s}: half {int(k['half'].iloc[0])}  {fmt(k['v'].iloc[0])} to {fmt(k['v'].iloc[-1])}, "
              f"read {d['read'].mean():.0%}, sure {d['sure'].mean():.0%}")
    out = pd.concat(rows)[["segment", "frame", "time_s", "half", "clock", "shot_clock", "read", "sure"]]
    out.to_csv(OUT / f"{args.game}.csv", index=False)
    print(f"wrote {OUT / args.game}.csv")
    return 0


def fmt(v: float) -> str:
    return f"{int(v) // 60}:{int(v) % 60:02d}"


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
